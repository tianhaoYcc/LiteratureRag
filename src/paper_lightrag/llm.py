from __future__ import annotations

import base64
import hashlib
import mimetypes
from pathlib import Path
from typing import Any, Protocol, TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential

from .config import Settings
from .db import SQLiteStore
from .models import EntityFact, ExtractionResult, RelationFact

T = TypeVar("T", bound=BaseModel)


class LLM(Protocol):
    async def structured(self, prompt: str, schema: type[T], role: str = "extract") -> T: ...

    async def complete(
        self, prompt: str, role: str = "query", images: list[str] | None = None
    ) -> str: ...


class OpenAICompatibleLLM:
    def __init__(self, settings: Settings, cache: SQLiteStore):
        self.settings = settings
        self.cache = cache
        self.client = AsyncOpenAI(
            api_key=settings.openai_api_key, base_url=settings.openai_base_url, timeout=120
        )

    def _model(self, role: str) -> str:
        return {
            "extract": self.settings.extract_model,
            "query": self.settings.query_model,
            "vlm": self.settings.vlm_model,
        }[role]

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10), reraise=True)
    async def structured(self, prompt: str, schema: type[T], role: str = "extract") -> T:
        key = hashlib.sha256(
            f"structured:{self._model(role)}:{schema.__name__}:{prompt}".encode()
        ).hexdigest()
        cached = self.cache.cache_get(key)
        if cached:
            return schema.model_validate_json(cached)
        response_format: Any = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "strict": True,
                "schema": schema.model_json_schema(),
            },
        }
        messages: Any = [{"role": "user", "content": prompt}]
        response = await self.client.chat.completions.create(
            model=self._model(role), messages=messages, response_format=response_format
        )
        value = response.choices[0].message.content
        if not value:
            raise ValueError("Model returned no structured result")
        parsed = schema.model_validate_json(self._clean_json(value))
        self.cache.cache_set(key, parsed.model_dump_json())
        return parsed

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10), reraise=True)
    async def complete(
        self, prompt: str, role: str = "query", images: list[str] | None = None
    ) -> str:
        image_signature = ",".join(images or [])
        key = hashlib.sha256(
            f"complete:{self._model(role)}:{prompt}:{image_signature}".encode()
        ).hexdigest()
        cached = self.cache.cache_get(key)
        if cached:
            return cached
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for filename in images or []:
            path = Path(filename)
            mime = mimetypes.guess_type(path.name)[0] or "image/png"
            encoded = base64.b64encode(path.read_bytes()).decode()
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{encoded}"},
                }
            )
        messages: Any = [{"role": "user", "content": content}]
        response = await self.client.chat.completions.create(
            model=self._model(role), messages=messages
        )
        value = (response.choices[0].message.content or "").strip()
        if not value:
            raise ValueError("Model returned an empty response")
        self.cache.cache_set(key, value)
        return value

    @staticmethod
    def _clean_json(value: str) -> str:
        value = value.strip()
        if value.startswith("```"):
            value = value.removeprefix("```json").removeprefix("```")
            value = value.removesuffix("```").strip()
        return value


class FakeLLM:
    """Deterministic offline model used by tests and smoke runs."""

    async def structured(self, prompt: str, schema: type[T], role: str = "extract") -> T:
        if schema is ExtractionResult:
            words = [
                word.strip(".,:;()[]").lower()
                for word in prompt.split()
                if len(word.strip(".,:;()[]")) > 7
            ]
            names = list(dict.fromkeys(words))[:3] or ["document"]
            entities = [EntityFact(name=name, type="concept", description=name) for name in names]
            relations = []
            if len(names) > 1:
                relations.append(
                    RelationFact(
                        source=names[0],
                        target=names[1],
                        description="co-occurs with",
                        keywords=["related"],
                    )
                )
            return schema.model_validate(
                ExtractionResult(entities=entities, relations=relations).model_dump()
            )
        fields = schema.model_fields
        payload: dict[str, Any] = {}
        for name in fields:
            if name in {"low_level", "high_level", "entities", "keywords", "topics"}:
                payload[name] = ["document"]
            elif name == "standalone_question":
                payload[name] = prompt[-500:]
        return schema.model_validate(payload)

    async def complete(
        self, prompt: str, role: str = "query", images: list[str] | None = None
    ) -> str:
        if "describe" in prompt.lower() or role == "vlm":
            return "A visual element extracted from the research paper."
        return "Offline test answer grounded in the retrieved evidence [1]."
