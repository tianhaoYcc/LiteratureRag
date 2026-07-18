from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Any, Protocol

from neo4j import GraphDatabase
from qdrant_client import QdrantClient, models

from .config import Settings
from .models import ExtractionResult, MultimodalChunk


def normalize_entity(value: str) -> str:
    return " ".join(value.casefold().strip().split())


class GraphStore(Protocol):
    def health(self) -> dict[str, Any]: ...

    def ensure_schema(self) -> None: ...

    def upsert_document(
        self, document_id: str, title: str, chunks: list[MultimodalChunk]
    ) -> None: ...

    def merge_extraction(self, chunk: MultimodalChunk, extraction: ExtractionResult) -> None: ...

    def local_context(self, entity_names: list[str], document_ids: list[str]) -> dict[str, Any]: ...

    def global_context(
        self, relation_ids: list[str], document_ids: list[str]
    ) -> dict[str, Any]: ...

    def delete_document(self, document_id: str) -> None: ...

    def graph(self, entity: str | None, document_id: str | None, depth: int) -> dict[str, Any]: ...


class Neo4jStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_username, settings.neo4j_password),
            telemetry_disabled=True,
        )

    def close(self) -> None:
        self.driver.close()

    def health(self) -> dict[str, Any]:
        self.driver.verify_connectivity()
        info = self.driver.get_server_info()
        return {"ok": True, "address": str(info.address), "agent": info.agent}

    def ensure_schema(self) -> None:
        statements = [
            "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (n:Document) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (n:Chunk) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (n:Entity) REQUIRE n.key IS UNIQUE",
            """CREATE CONSTRAINT evidence_id IF NOT EXISTS
            FOR (n:RelationEvidence) REQUIRE n.id IS UNIQUE""",
            "CREATE INDEX chunk_document IF NOT EXISTS FOR (n:Chunk) ON (n.document_id)",
            "CREATE INDEX entity_workspace IF NOT EXISTS FOR (n:Entity) ON (n.workspace_id)",
        ]
        with self.driver.session(database=self.settings.neo4j_database) as session:
            for statement in statements:
                session.run(statement).consume()

    def upsert_document(self, document_id: str, title: str, chunks: list[MultimodalChunk]) -> None:
        rows = [
            {
                "id": c.id,
                "ordinal": c.ordinal,
                "modality": str(c.modality),
                "page": c.page,
                "bbox": json.dumps(c.bbox) if c.bbox else None,
                "asset_path": c.asset_path,
                "section_path": c.section_path,
                "content_hash": c.content_hash,
            }
            for c in chunks
        ]
        query = """
        MERGE (d:Document {id:$document_id})
        SET d.title=$title, d.workspace_id=$workspace_id
        WITH d
        UNWIND $rows AS row
        MERGE (c:Chunk {id:row.id})
        SET c += row, c.document_id=$document_id, c.workspace_id=$workspace_id
        MERGE (c)-[:BELONGS_TO]->(d)
        """
        next_query = """
        UNWIND $pairs AS pair
        MATCH (a:Chunk {id:pair[0]}), (b:Chunk {id:pair[1]})
        MERGE (a)-[:NEXT]->(b)
        """
        pairs = [[chunks[i].id, chunks[i + 1].id] for i in range(len(chunks) - 1)]
        with self.driver.session(database=self.settings.neo4j_database) as session:
            session.run(
                query,
                document_id=document_id,
                title=title,
                workspace_id=self.settings.workspace_id,
                rows=rows,
            ).consume()
            if pairs:
                session.run(next_query, pairs=pairs).consume()

    def merge_extraction(self, chunk: MultimodalChunk, extraction: ExtractionResult) -> None:
        entities: dict[str, dict[str, str]] = {}
        for item in extraction.entities:
            normalized = normalize_entity(item.name)
            if normalized:
                entities[normalized] = {
                    "key": f"{self.settings.workspace_id}:{normalized}",
                    "normalized": normalized,
                    "name": item.name.strip(),
                    "type": item.type,
                    "description": item.description,
                }
        for relation in extraction.relations:
            for name in (relation.source, relation.target):
                normalized = normalize_entity(name)
                if normalized and normalized not in entities:
                    entities[normalized] = {
                        "key": f"{self.settings.workspace_id}:{normalized}",
                        "normalized": normalized,
                        "name": name.strip(),
                        "type": "concept",
                        "description": "",
                    }
        entity_query = """
        MATCH (c:Chunk {id:$chunk_id})
        UNWIND $rows AS row
        MERGE (e:Entity {key:row.key})
        ON CREATE SET e.name=row.name, e.normalized_name=row.normalized,
          e.type=row.type, e.description=row.description, e.workspace_id=$workspace_id
        ON MATCH SET e.type=CASE WHEN e.type='concept' THEN row.type ELSE e.type END,
          e.description=CASE WHEN size(row.description)>size(coalesce(e.description,''))
            THEN row.description ELSE e.description END
        MERGE (e)-[:MENTIONED_IN]->(c)
        """
        relation_rows = []
        for index, relation in enumerate(extraction.relations):
            source = normalize_entity(relation.source)
            target = normalize_entity(relation.target)
            if not source or not target or source == target:
                continue
            relation_rows.append(
                {
                    "id": f"{chunk.id}:r{index}",
                    "source_key": f"{self.settings.workspace_id}:{source}",
                    "target_key": f"{self.settings.workspace_id}:{target}",
                    "description": relation.description,
                    "keywords": relation.keywords,
                    "weight": relation.weight,
                }
            )
        relation_query = """
        MATCH (c:Chunk {id:$chunk_id})
        UNWIND $rows AS row
        MATCH (s:Entity {key:row.source_key}), (t:Entity {key:row.target_key})
        MERGE (r:RelationEvidence {id:row.id})
        SET r.description=row.description, r.keywords=row.keywords, r.weight=row.weight,
          r.document_id=$document_id, r.workspace_id=$workspace_id
        MERGE (s)-[:SOURCE_OF]->(r)
        MERGE (r)-[:TARGETS]->(t)
        MERGE (r)-[:EXTRACTED_FROM]->(c)
        """
        with self.driver.session(database=self.settings.neo4j_database) as session:
            if entities:
                session.run(
                    entity_query,
                    chunk_id=chunk.id,
                    workspace_id=self.settings.workspace_id,
                    rows=list(entities.values()),
                ).consume()
            if relation_rows:
                session.run(
                    relation_query,
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    workspace_id=self.settings.workspace_id,
                    rows=relation_rows,
                ).consume()

    def local_context(self, entity_names: list[str], document_ids: list[str]) -> dict[str, Any]:
        keys = [f"{self.settings.workspace_id}:{normalize_entity(name)}" for name in entity_names]
        query = """
        MATCH (e:Entity) WHERE e.key IN $keys
        OPTIONAL MATCH (e)-[:SOURCE_OF]->(r:RelationEvidence)-[:TARGETS]->(target:Entity)
        OPTIONAL MATCH (r)-[:EXTRACTED_FROM]->(rc:Chunk)
        OPTIONAL MATCH (e)-[:MENTIONED_IN]->(ec:Chunk)
        WITH e,r,target,collect(DISTINCT rc.id)+collect(DISTINCT ec.id) AS chunk_ids
        WHERE size($document_ids)=0 OR r IS NULL OR r.document_id IN $document_ids
        RETURN collect(DISTINCT e{.key,.name,.type,.description}) AS entities,
          collect(DISTINCT CASE WHEN r IS NULL THEN null ELSE
            r{.id,.description,.keywords,.weight,
              source:e.name,target:target.name} END) AS relations,
          reduce(all=[], ids IN collect(chunk_ids) | all + ids) AS chunk_ids
        """
        with self.driver.session(database=self.settings.neo4j_database) as session:
            row = session.run(query, keys=keys, document_ids=document_ids).single()
            if not row:
                return {"entities": [], "relations": [], "chunk_ids": []}
            return {
                "entities": [x for x in row["entities"] if x],
                "relations": [x for x in row["relations"] if x],
                "chunk_ids": list(dict.fromkeys(x for x in row["chunk_ids"] if x)),
            }

    def global_context(self, relation_ids: list[str], document_ids: list[str]) -> dict[str, Any]:
        query = """
        MATCH (s:Entity)-[:SOURCE_OF]->(r:RelationEvidence)-[:TARGETS]->(t:Entity)
        MATCH (r)-[:EXTRACTED_FROM]->(c:Chunk)
        WHERE r.id IN $ids AND (size($document_ids)=0 OR r.document_id IN $document_ids)
        RETURN collect(DISTINCT s{.key,.name,.type,.description})+
          collect(DISTINCT t{.key,.name,.type,.description}) AS entities,
          collect(DISTINCT r{.id,.description,.keywords,.weight,
            source:s.name,target:t.name}) AS relations,
          collect(DISTINCT c.id) AS chunk_ids
        """
        with self.driver.session(database=self.settings.neo4j_database) as session:
            row = session.run(query, ids=relation_ids, document_ids=document_ids).single()
            if not row:
                return {"entities": [], "relations": [], "chunk_ids": []}
            unique_entities = {item["key"]: item for item in row["entities"] if item}
            return {
                "entities": list(unique_entities.values()),
                "relations": [x for x in row["relations"] if x],
                "chunk_ids": row["chunk_ids"],
            }

    def delete_document(self, document_id: str) -> None:
        query = """
        MATCH (d:Document {id:$document_id})
        OPTIONAL MATCH (c:Chunk)-[:BELONGS_TO]->(d)
        OPTIONAL MATCH (r:RelationEvidence)-[:EXTRACTED_FROM]->(c)
        DETACH DELETE r,c,d
        """
        cleanup = """
        MATCH (e:Entity) WHERE e.workspace_id=$workspace_id AND NOT (e)-[:MENTIONED_IN]->()
        DETACH DELETE e
        """
        with self.driver.session(database=self.settings.neo4j_database) as session:
            session.run(query, document_id=document_id).consume()
            session.run(cleanup, workspace_id=self.settings.workspace_id).consume()

    def graph(
        self, entity: str | None = None, document_id: str | None = None, depth: int = 1
    ) -> dict[str, Any]:
        depth = max(1, min(depth, 3))
        params: dict[str, Any]
        if entity:
            key = f"{self.settings.workspace_id}:{normalize_entity(entity)}"
            query = f"""
            MATCH (start:Entity {{key:$key}})
            MATCH p=(start)-[*1..{depth * 2}]-(n)
            RETURN p LIMIT 200
            """
            params = {"key": key}
        else:
            query = """
            MATCH p=(e:Entity)-[:SOURCE_OF]->(r:RelationEvidence)-[:TARGETS]->(t:Entity)
            WHERE $document_id IS NULL OR r.document_id=$document_id
            RETURN p LIMIT 200
            """
            params = {"document_id": document_id}
        nodes: dict[str, dict[str, Any]] = {}
        edges: dict[str, dict[str, Any]] = {}
        with self.driver.session(database=self.settings.neo4j_database) as session:
            for record in session.run(query, **params):
                path = record["p"]
                for node in path.nodes:
                    node_id = str(node.element_id)
                    nodes[node_id] = {"id": node_id, "labels": list(node.labels), **dict(node)}
                for rel in path.relationships:
                    rel_id = str(rel.element_id)
                    edges[rel_id] = {
                        "id": rel_id,
                        "type": rel.type,
                        "source": str(rel.start_node.element_id),
                        "target": str(rel.end_node.element_id),
                        **dict(rel),
                    }
        return {"nodes": list(nodes.values()), "edges": list(edges.values())}


COLLECTIONS = {
    "chunks": "paper_chunks",
    "entities": "paper_entities",
    "relations": "paper_relations",
}


class VectorStore(Protocol):
    def health(self) -> dict[str, Any]: ...

    def ensure_collections(self, dimension: int) -> None: ...

    def upsert(self, kind: str, rows: list[dict[str, Any]], vectors: list[list[float]]) -> None: ...

    def search(
        self, kind: str, vector: list[float], limit: int, document_ids: list[str]
    ) -> list[dict[str, Any]]: ...

    def delete_document(self, document_id: str) -> None: ...


class QdrantStore:
    def __init__(self, settings: Settings):
        api_key = settings.qdrant_api_key
        if settings.app_profile == "local" and api_key == "replace-me":
            api_key = None
        self.client = QdrantClient(
            url=settings.qdrant_url,
            api_key=api_key,
            timeout=30,
            check_compatibility=False,
        )
        self.settings = settings

    def health(self) -> dict[str, Any]:
        collections = self.client.get_collections().collections
        return {"ok": True, "collections": [c.name for c in collections]}

    def ensure_collections(self, dimension: int) -> None:
        existing = {item.name for item in self.client.get_collections().collections}
        for name in COLLECTIONS.values():
            if name not in existing:
                self.client.create_collection(
                    name,
                    vectors_config=models.VectorParams(
                        size=dimension, distance=models.Distance.COSINE, on_disk=False
                    ),
                )
            for field in ("workspace_id", "document_id", "modality", "neo4j_id", "content_hash"):
                try:
                    self.client.create_payload_index(
                        name,
                        field_name=field,
                        field_schema=models.PayloadSchemaType.KEYWORD,
                    )
                except Exception as exc:
                    if "already exists" not in str(exc).lower():
                        raise

    def upsert(self, kind: str, rows: list[dict[str, Any]], vectors: list[list[float]]) -> None:
        if not rows:
            return
        points = [
            models.PointStruct(id=row["point_id"], vector=vector, payload=row["payload"])
            for row, vector in zip(rows, vectors, strict=True)
        ]
        self.client.upsert(COLLECTIONS[kind], points=points, wait=True)

    def search(
        self, kind: str, vector: list[float], limit: int, document_ids: list[str]
    ) -> list[dict[str, Any]]:
        conditions = [
            models.FieldCondition(
                key="workspace_id", match=models.MatchValue(value=self.settings.workspace_id)
            )
        ]
        if document_ids:
            conditions.append(
                models.FieldCondition(key="document_id", match=models.MatchAny(any=document_ids))
            )
        result = self.client.query_points(
            COLLECTIONS[kind],
            query=vector,
            query_filter=models.Filter(must=conditions),
            limit=limit,
            with_payload=True,
        ).points
        return [
            {"id": str(point.id), "score": float(point.score), **(point.payload or {})}
            for point in result
        ]

    def delete_document(self, document_id: str) -> None:
        selector = models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id", match=models.MatchValue(value=document_id)
                    )
                ]
            )
        )
        for collection in COLLECTIONS.values():
            self.client.delete(collection, points_selector=selector, wait=True)


class MemoryVectorStore:
    def __init__(self, workspace_id: str = "default"):
        self.workspace_id = workspace_id
        self.data: dict[str, dict[str, tuple[list[float], dict[str, Any]]]] = defaultdict(dict)

    def health(self) -> dict[str, Any]:
        return {"ok": True, "collections": list(self.data)}

    def ensure_collections(self, dimension: int) -> None:
        self.dimension = dimension

    def upsert(self, kind: str, rows: list[dict[str, Any]], vectors: list[list[float]]) -> None:
        for row, vector in zip(rows, vectors, strict=True):
            self.data[kind][str(row["point_id"])] = (vector, row["payload"])

    def search(
        self, kind: str, vector: list[float], limit: int, document_ids: list[str]
    ) -> list[dict[str, Any]]:
        scored = []
        for point_id, (candidate, payload) in self.data[kind].items():
            if document_ids and payload.get("document_id") not in document_ids:
                continue
            score = sum(a * b for a, b in zip(vector, candidate, strict=True))
            score /= math.sqrt(sum(x * x for x in vector) * sum(x * x for x in candidate)) or 1
            scored.append({"id": point_id, "score": score, **payload})
        return sorted(scored, key=lambda item: item["score"], reverse=True)[:limit]

    def delete_document(self, document_id: str) -> None:
        for kind in self.data:
            self.data[kind] = {
                key: value
                for key, value in self.data[kind].items()
                if value[1].get("document_id") != document_id
            }
