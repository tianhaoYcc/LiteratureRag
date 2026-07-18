# PaperLightRAG API 参考

## 目录

- [运行环境](#运行环境)
- [客户端示例](#客户端示例)
- [接口契约](#接口契约)
- [错误处理](#错误处理)

## 运行环境

- 默认基址：`http://127.0.0.1:8000`
- 可用 `PAPER_LIGHTRAG_URL` 覆盖基址。
- 推荐解释器：`E:\Anconda\envs\paper_lightrag\python.exe`
- 客户端：`scripts/paper_lightrag_client.py`

在项目根目录启动服务：

```powershell
& 'E:\Anconda\envs\paper_lightrag\python.exe' -m uvicorn paper_lightrag.api:app --host 127.0.0.1 --port 8000
```

云端 profile 的凭据不完整时，应用会直接启动失败，不会自动回退到本地数据库。

## 客户端示例

以下示例中的 `$client` 指向技能目录内的脚本：

```powershell
$python = 'E:\Anconda\envs\paper_lightrag\python.exe'
$client = 'E:\rag\.codex\skills\review-paper-with-rag\scripts\paper_lightrag_client.py'

& $python $client health
& $python $client ingest 'E:\papers\target.pdf' --timeout 1800
& $python $client documents
& $python $client query 'What are the main contributions and their evidence?' --document-id '<id>' --mode mix
```

全局参数 `--base-url` 必须放在子命令之前：

```powershell
& $python $client --base-url 'http://127.0.0.1:8000' health
```

## 接口契约

### 健康检查

`GET /health` 返回顶层 `ok`、`profile`，以及 `components.neo4j`、`components.qdrant` 和
`components.models`。`indexing` 字段说明固定范围 `abstract/introduction`、仅文本模态和当前
分块策略。开始上传或查询前检查所有组件；模型状态为 false 时不要继续真实索引。

### 上传与索引

`POST /api/documents` 使用 multipart 字段 `file`，仅接受小于等于 100 MB 且文件头为 `%PDF`
的 PDF。202 响应字段：

```json
{"document_id": "...", "job_id": "...", "duplicate": false}
```

重复文件返回 `duplicate=true`、`job_id=null`，此时检查文档列表中已有 `document_id` 的状态；
只有状态为 `ready` 才能直接查询。上传后仅索引 Abstract 和 Introduction 文本；切换
`CHUNK_STRATEGY` 后必须重启服务并删除、重新上传论文。

`GET /api/jobs/{job_id}` 返回 `status`、`progress`、`error` 等字段。终态为 `ready` 或
`failed`；中间状态包括 `queued`、`parsing`、`enriching`、`extracting`、`merging` 和
`indexing`。失败后可调用 `POST /api/jobs/{job_id}/retry`，但先向用户展示具体错误。

### 文档列表

`GET /api/documents` 返回文档 ID、标题、状态和 Chunk 统计。新索引中的 `figure_count`、
`table_count`、`formula_count` 均应为 0。只查询状态为 ready 的文档。

### RAG 查询

`POST /api/query` 请求：

```json
{
  "question": "独立、具体的问题",
  "document_ids": ["目标文档 ID"],
  "mode": "mix",
  "history": []
}
```

`mode` 支持 `naive`、`local`、`global`、`hybrid`、`mix`。评审默认使用 `mix`。目标论文和
每篇对比论文应分别限定文档 ID，避免证据串文档。

响应包含：

- `answer`：基于证据的回答；证据不足时为固定拒答文本。
- `citations`：标题、页码、text 模态、quote、BBox、chunk ID 和分数。
- `entities` / `relations`：图检索返回的实体与关系。
- `retrieved_chunks`：召回和重排分数，可用于调试，不可直接当作论文质量分。

`GET /api/assets/{chunk_id}` 仅兼容旧索引；新索引不生成图片资源。图谱可通过
`GET /api/graph?entity=...&document_id=...&depth=1` 获取，`depth` 范围为 1–3。

## 错误处理

- 400：文件无效或超过大小限制；修正输入，不要重试同一请求。
- 404：任务或文档不存在；重新检查 ID。
- 422：请求字段或类型错误；检查 JSON/multipart。
- 5xx、连接失败、非 JSON：保留错误正文，检查服务日志和外部依赖后再重试。
- 查询返回空引用或拒答文本：缩小问题并使用论文中的实体、指标、表名重试；仍无结果则标记
  “证据不足”。

当前 API 不负责互联网论文发现、DOI/arXiv 下载、实验章节索引或星级评分。外部相关论文必须
通过学术搜索发现；实验效果从合法全文直接核验，星级由技能量表生成。
