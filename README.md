# PaperLightRAG

PaperLightRAG 是一个从零实现的论文检索增强生成项目，参考了
[LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779)
论文中的双层图检索与向量检索思想。本项目**不依赖、也不复制** `lightrag-hku` 包。

项目目前面向英文科研论文，仅索引每篇论文的 **Abstract** 和 **Introduction** 文本，
并将文本实体、关系及分块索引到 Neo4j 与 Qdrant，生成带页码及可用 BBox 的回答引用。

## 系统架构

```text
PDF -> Docling/PyMuPDF -> Abstract/Introduction 过滤 -> 文本分块
                                                        |-> LLM 实体与关系抽取
                                                        |-> Neo4j 证据图谱
                                                        |-> Qdrant 分块、实体与关系向量

问题 -> 查询规划 -> naive/local/global/hybrid/mix -> 重排 -> LLM 回答 + 引用
```

Neo4j 使用 `RelationEvidence` 节点保存关系来源，因此可以精确删除论文：删除目标论文产生的
证据时，不会误删仍被其他论文支持的共享实体。

## 环境配置

项目使用以下 Python 解释器：

```powershell
E:\Anconda\envs\paper_lightrag\python.exe
```

安装项目及开发依赖：

```powershell
& 'E:\Anconda\envs\paper_lightrag\python.exe' -m pip install -e '.[dev]'
```

常规 Python 软件源可能会安装仅支持 CPU 的 PyTorch。如果使用 RTX 3060，并且 NVIDIA
驱动兼容 CUDA 12.6，可将其替换为锁定版本的 CUDA 构建：

```powershell
& 'E:\Anconda\envs\paper_lightrag\python.exe' -m pip install --force-reinstall -r requirements-gpu.txt
```

将 `.env.example` 复制为 `.env`，然后填写实际配置。不要将 `.env` 提交到 Git。
使用本地 Docker 服务开发时，也可以复制 `.env.local.example`，并补充真实的模型 API 密钥。

### 云端配置

设置 `APP_PROFILE=cloud`，并提供以下服务配置：

- Neo4j Aura 的 `neo4j+s://` 连接地址
- Qdrant Cloud 的 HTTPS 地址和 API Key
- OpenAI 兼容的模型服务地址和 API Key

如果云端凭据缺失或仍为占位值，应用会在启动时明确报错。系统不会自动切换到本地数据库，
以免将数据写入错误的环境。

### 本地配置

启动 Docker Desktop，然后执行：

```powershell
docker compose up -d
Copy-Item .env.example .env
# 编辑 .env：APP_PROFILE=local，NEO4J_URI=neo4j://localhost:7687，
# NEO4J_PASSWORD=local-password，QDRANT_URL=http://localhost:6333，QDRANT_API_KEY=
```

真实论文索引仍需要 LLM API Key；离线测试使用确定性的 Fake LLM，不需要云端模型凭据。

## 文本分块策略

Docling 优先按照论文结构定位 Abstract 和 Introduction；若 Docling 失败，PyMuPDF 降级路径也会
执行相同的章节边界过滤，不会回退为全文索引。图片、表格、公式、Related Work、Methods、
Experiments 等内容不会生成新 Chunk。

通过 `.env` 中的 `CHUNK_STRATEGY` 选择全局分块策略：

- `overlap`：固定重叠分块，默认每块 600 个空白分隔词，重叠 100 个词。
- `semantic`：先按句子切分，再使用 BGE 句向量计算相邻余弦相似度；低于
  `SEMANTIC_SIMILARITY_THRESHOLD` 或超过块大小时创建边界。
- `punctuation`：按照中英文句末标点、分号和换行分段；超长分段再按最大块大小硬切。

`CHUNK_TOKENS` 为兼容旧配置保留了原名称，当前实际表示空白分隔词数，并非模型 tokenizer 的
Token 数。分块策略在服务启动时读取；切换策略后需要重启服务，并删除、重新上传已有论文，
避免旧索引与新分块混合。

## 启动项目

启动 FastAPI：

```powershell
& 'E:\Anconda\envs\paper_lightrag\python.exe' -m uvicorn paper_lightrag.api:app --host 127.0.0.1 --port 8000
```

另开一个终端，启动 Streamlit：

```powershell
& 'E:\Anconda\envs\paper_lightrag\python.exe' -m streamlit run streamlit_app.py
```

- API 文档：<http://127.0.0.1:8000/docs>
- Streamlit 界面：<http://127.0.0.1:8501>
- 本地 Neo4j Browser：<http://127.0.0.1:7474>

## API 接口

- `POST /api/documents`：上传论文并创建索引任务
- `GET /api/jobs/{job_id}`：查询任务进度与错误信息
- `POST /api/jobs/{job_id}/retry`：重试失败任务
- `GET /api/documents`：列出文档及索引统计信息
- `DELETE /api/documents/{document_id}`：删除文档并重新聚合相关图谱数据
- `POST /api/query`：执行 RAG 查询
- `GET /api/graph`：获取实体或文档子图
- `GET /api/assets/{chunk_id}`：兼容旧索引中的裁剪资源；新索引仅包含文本
- `GET /health`：检查应用、Neo4j、Qdrant 和模型服务状态

## 测试与代码检查

运行单元测试和代码检查：

```powershell
& 'E:\Anconda\envs\paper_lightrag\python.exe' -m pytest
& 'E:\Anconda\envs\paper_lightrag\python.exe' -m ruff check .
```

标记为 `integration` 的测试需要本地容器；标记为 `cloud` 的测试需要云端凭据，默认不会运行。

替换示例数据集中的占位文档 ID 和页码后，可以评测人工标注的 JSONL 数据集：

```powershell
& 'E:\Anconda\envs\paper_lightrag\python.exe' evaluate.py evaluation\questions.example.jsonl --mode mix
```

## 当前支持范围

- 英文、文字型学术 PDF 的 Abstract 与 Introduction
- `overlap`、`semantic`、`punctuation` 三种文本分块策略
- 新索引仅包含文本，不索引图片、表格、公式或其他章节
- 单应用工作区
- 单进程持久化任务队列 Worker
- Neo4j 与 Qdrant 云端优先配置
- 本地 Docker 开发与集成测试配置
- `naive`、`local`、`global`、`hybrid` 和 `mix` 五种检索模式

第一版暂不包含生产级身份认证、分布式 Worker、扫描版 PDF 完整支持和数据库备份方案。
