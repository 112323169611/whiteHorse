# 白马Agent（RAG 知识库问答系统）学习指南

> 基于 LangChain Agent + Milvus 混合检索 + 三级分块 Auto-Merging 的智能问答系统


---

## 目录

1. [系统概览](#1-系统概览)
2. [技术架构](#2-技术架构)
3. [目录结构](#3-目录结构)
4. [核心模块详解](#4-核心模块详解)
   - [4.1 后端入口 app.py](#41-后端入口-apppy)
   - [4.2 API 路由 api.py](#42-api-路由-apipy)
   - [4.3 Agent 核心 agent.py](#43-agent-核心-agentpy)
   - [4.4 RAG 流水线 rag_pipeline.py](#44-rag-流水线-rag_pipelinepy)
   - [4.5 检索工具 tools.py](#45-检索工具-toolspy)
   - [4.6 RAG 工具库 rag_utils.py](#46-rag-工具库-rag_utilspy)
   - [4.7 Milvus 客户端 milvus_client.py](#47-milvus-客户端-milvus_clientpy)
   - [4.8 向量化服务 embedding.py](#48-向量化服务-embeddingpy)
   - [4.9 文档加载器 document_loader.py](#49-文档加载器-document_loaderpy)
   - [4.10 父块存储 parent_chunk_store.py](#410-父块存储-parent_chunk_storepy)
   - [4.11 Milvus 写入器 milvus_writer.py](#411-milvus-写入器-milvus_writerpy)
   - [4.12 数据模型 schemas.py](#412-数据模型-schemaspy)
   - [4.13 前端架构](#413-前端架构)
5. [数据流与核心流程](#5-数据流与核心流程)
   - [5.1 聊天流式响应流程](#51-聊天流式响应流程)
   - [5.2 RAG 检索全链路](#52-rag-检索全链路)
   - [5.3 文档上传入库流程](#53-文档上传入库流程)
   - [5.4 会话记忆管理](#54-会话记忆管理)
6. [关键技术点](#6-关键技术点)
   - [6.1 混合检索 (Hybrid Search)](#61-混合检索-hybrid-search)
   - [6.2 RRF 排序融合](#62-rrf-排序融合)
   - [6.3 三级分块 + Auto-Merging](#63-三级分块--auto-merging)
   - [6.4 Jina Rerank 精排](#64-jina-rerank-精排)
   - [6.5 查询重写 (Step-Back / HyDE)](#65-查询重写-step-back--hyde)
   - [6.6 相关性评分门控](#66-相关性评分门控)
   - [6.7 跨线程 RAG 步骤推送](#67-跨线程-rag-步骤推送)
   - [6.8 流式输出 + 打字机效果](#68-流式输出--打字机效果)
   - [6.9 回答终止功能](#69-回答终止功能)
   - [6.10 会话摘要压缩](#610-会话摘要压缩)
7. [环境配置](#7-环境配置)
8. [部署指南](#8-部署指南)
9. [API 接口速查](#9-api-接口速查)
10. [未来迭代方向](#10-未来迭代方向)

---

## 1. 系统概览

白马Agent 是一个基于 RAG（Retrieval-Augmented Generation）的智能问答系统，具备以下核心能力：

- **LangChain Agent**：支持多工具调用，自动判断何时检索知识库
  - **文档向量化**：上传 PDF/Word/Excel，		

- **混合检索**：稠密向量 + BM25 稀疏向量，RRF 融合排序
- **Auto-Merging Retriever**：三级滑动窗口分块（L1/L2/L3），按层级自动合并父块
- **查询重写**：Step-Back 和 HyDE 两种策略扩大召回
- **Jina Rerank 精排**：Hybrid 召回后 API 级精排
- **流式输出**：SSE + ReadableStream，逐 token 打字机效果
- **实时思考可视化**：RAG 各阶段（检索→评分→重写→二次检索）实时展示
- **会话记忆**：基于 JSON 的会话持久化，支持历史回放和摘要压缩

### 技术栈

| 层级 | 技术 |
|------|------|
| 后端框架 | FastAPI + Uvicorn |
| Agent 框架 | LangChain / LangGraph |
| LLM 调用 | OpenAI 兼容接口（支持火山引擎等国内平台） |
| 向量数据库 | Milvus 2.5（HNSW + SPARSE_INVERTED_INDEX） |
| 嵌入模型 | 自定义 API（稠密向量）+ 自实现 BM25（稀疏向量） |
| 精排模型 | Jina Rerank API |
| 前端框架 | Vue 3（CDN 单文件） |
| Markdown 渲染 | marked + highlight.js |
| 文档解析 | PyPDFLoader / Docx2txtLoader / UnstructuredExcelLoader |

---

## 2. 技术架构

```
┌─────────────────────────────────────────────────────────────────┐
│                         用户浏览器                                │
│              (Vue 3 SPA + SSE 流式渲染 + 打字机效果)              │
└───────────────────────────┬─────────────────────────────────────┘
                            │ HTTP / SSE
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                     FastAPI 后端 (Uvicorn)                       │
│  ┌─────────────┐  ┌─────────────┐  ┌──────────────┐            │
│  │  API 路由    │  │  Agent 核心  │  │  流式响应     │            │
│  │  (api.py)   │  │ (agent.py)  │  │  SSE Generator│            │
│  └──────┬──────┘  └──────┬──────┘  └──────────────┘            │
│         │                │                                      │
│         │         ┌──────▼──────┐                               │
│         │         │  Tools 层   │                               │
│         │         │ (tools.py) │                               │
│         │         └──────┬──────┘                               │
│         │                │  同步工具 → ThreadPoolExecutor         │
│         │                ▼                                      │
│         │         ┌─────────────┐                               │
│         │         │ RAG Pipeline │ ←──────────────────────────┐ │
│         │         │(rag_pipeline)│                             │ │
│         │         └──────┬──────┘                              │ │
│         │                │                                      │ │
│         │     ┌──────────┼──────────┐                          │ │
│         │     ▼          ▼          ▼                          │ │
│         │ ┌───────┐  ┌────────┐  ┌─────────────┐              │ │
│         │ │检索节点│  │评分节点 │  │ 重写+二次检索│              │ │
│         │ │(LangGraph)│ │        │  │              │              │ │
│         │ └───┬───┘  └────────┘  └─────────────┘              │ │
│         │     │                                              │ │
│         │     ▼                                              │ │
│         │ ┌───────────────────────────────────────┐          │ │
│         │ │         RAG 工具库 (rag_utils.py)      │          │ │
│         │ │  混合检索 | Rerank | Auto-Merging      │          │ │
│         │ └───────────────────┬───────────────────┘          │ │
│         │                     ▼                              │ │
│         │         ┌─────────────────────┐                    │ │
│         │         │   Milvus Manager    │                    │ │
│         │         │   (milvus_client)  │                    │ │
│         │         └──────────┬──────────┘                    │ │
│         │                    │                                │ │
│         │     ┌──────────────┼──────────────┐                │ │
│         │     ▼              ▼              ▼                │ │
│         │ ┌────────┐  ┌────────────┐  ┌──────────────┐       │ │
│         │ │ Milvus │  │ Embedding  │  │ Parent Chunk │       │ │
│         │ │(向量库)│  │ Service    │  │ Store(JSON)  │       │ │
│         │ └────────┘  └────────────┘  └──────────────┘       │ │
│         │              ┌────────────┐                         │ │
│         │              │ Doc Loader │                         │ │
│         │              │(PDF/Word/  │                         │ │
│         │              │ Excel)     │                         │ │
│         │              └────────────┘                         │ │
└─────────┼─────────────────────────────────────────────────────┘ │
          │                                                      │
          ▼                                                      │
┌──────────────────┐          ┌──────────────────────────────────┐
│   Docker Compose │          │        本地文件系统                │
│  ┌────────────┐  │          │  ┌────────────────────────────┐  │
│  │  Milvus    │  │          │  │ data/                      │  │
│  │  etcd      │  │          │  │   ├── parent_chunks.json   │  │
│  │  MinIO     │  │          │  │   ├── customer_service_    │  │
│  │  Attu      │  │          │  │   │   history.json          │  │
│  └────────────┘  │          │  │   └── documents/           │  │
└──────────────────┘          │  └────────────────────────────┘  │
                             └──────────────────────────────────┘
```

---

## 3. 目录结构

```
SuperMew/
├── backend/
│   ├── app.py                    # FastAPI 入口、CORS、静态文件挂载
│   ├── api.py                    # API 路由（聊天、会话、文档管理）
│   ├── agent.py                  # LangChain Agent 初始化、流式/非流式对话
│   ├── tools.py                  # 工具定义（天气、搜索知识库）
│   ├── rag_pipeline.py           # LangGraph RAG 状态机流水线
│   ├── rag_utils.py              # RAG 工具库（检索/Rerank/Auto-Merging/重写）
│   ├── milvus_client.py          # Milvus 客户端（集合管理、混合检索）
│   ├── milvus_writer.py          # Milvus 写入器（批量写入向量数据）
│   ├── embedding.py              # 向量化服务（稠密向量 API + BM25 稀疏向量）
│   ├── document_loader.py         # 文档加载器（PDF/Word/Excel + 三级分块）
│   ├── parent_chunk_store.py      # 父级分块存储（JSON DocStore）
│   └── schemas.py                 # Pydantic 数据模型
├── frontend/
│   ├── index.html                 # 主页面（Vue 3 单文件）
│   ├── script.js                  # 前端逻辑（聊天、SSE、会话管理）
│   └── style.css                  # 样式（Claymorphism 陶土风格）
├── data/
│   ├── customer_service_history.json  # 会话历史持久化
│   ├── parent_chunks.json            # 父级分块（L1/L2）
│   └── documents/                     # 上传的原始文档
├── volumes/                          # Docker volume（Milvus 数据）
│   ├── milvus/
│   ├── etcd/
│   └── minio/
├── docker-compose.yml                # Milvus 依赖服务编排
├── pyproject.toml                    # 项目依赖
├── .env                              # 环境变量（API Key、模型配置等）
└── README.md                         # 项目说明
```

---

## 4. 核心模块详解

### 4.1 后端入口 app.py

FastAPI 应用工厂，负责全局中间件和路由挂载。

```python
# 关键功能：
# 1. CORS 中间件（允许所有来源）
# 2. no-cache 中间件（对 HTML/JS/CSS 设置缓存头，开发环境禁用缓存）
# 3. API 路由挂载（include_router(api_module.router)）
# 4. 静态文件挂载（app.mount("/", StaticFiles(...))）
```

**重点**：前端页面由 FastAPI 直接托管，通过 `StaticFiles` 以 HTML5 History API 模式（`html=True`）挂载到根路径。

### 4.2 API 路由 api.py

定义了所有 HTTP 接口，分为三类：

#### 会话管理
| 接口 | 方法 | 说明 |
|------|------|------|
| `/sessions/{user_id}` | GET | 列出用户所有会话 |
| `/sessions/{user_id}/{session_id}` | GET | 获取会话消息 |
| `/sessions/{user_id}/{session_id}` | DELETE | 删除会话 |

#### 聊天接口
| 接口 | 方法 | 说明 |
|------|------|------|
| `/chat` | POST | 非流式聊天 |
| `/chat/stream` | POST | **流式聊天（SSE）** |

#### 文档管理
| 接口 | 方法 | 说明 |
|------|------|------|
| `/documents` | GET | 列出已上传文档 |
| `/documents/upload` | POST | 上传并向量化文档 |
| `/documents/{filename}` | DELETE | 删除文档向量数据 |

**关键设计**：`/chat/stream` 返回 `StreamingResponse(media_type="text/event-stream")`，支持 SSE 协议推送流式数据。

### 4.3 Agent 核心 agent.py

#### 4.3.1 Agent 初始化

```python
# 使用 LangChain init_chat_model 创建模型实例
model = init_chat_model(
    model=MODEL,
    model_provider="openai",      # OpenAI 兼容接口
    api_key=API_KEY,
    base_url=BASE_URL,
    temperature=0.3,
    stream_usage=True,
)

# 创建 Agent，注入两个工具
agent = create_agent(
    model=model,
    tools=[get_current_weather, search_knowledge_base],
    system_prompt=("You are a cute cat bot...")  # 指令：最多调用一次知识库工具
)
```

**系统提示关键约束**：
- 每轮最多调用 1 次 `search_knowledge_base`
- 收到检索结果后**必须立即生成最终答案**，不得再次调用工具
- 如果检索结果不足，诚实回答「不知道」

#### 4.3.2 流式对话 `chat_with_agent_stream`

这是系统最核心的架构设计——**统一输出队列 + 后台任务模式**：

```python
async def chat_with_agent_stream(user_text, user_id, session_id):
    # 1. 创建统一输出队列
    output_queue = asyncio.Queue()

    # 2. 设置 RAG 步骤代理（将 emit_rag_step 路由到统一队列）
    class _RagStepProxy:
        def put_nowait(self, step):
            output_queue.put_nowait({"type": "rag_step", "step": step})
    set_rag_step_queue(_RagStepProxy())

    # 3. 启动后台任务运行 Agent
    agent_task = asyncio.create_task(_agent_worker())

    # 4. 主循环：从队列取事件，yield SSE
    try:
        while True:
            event = await output_queue.get()
            if event is None:  # 哨兵：Agent 完成
                break
            yield f"data: {json.dumps(event)}\n\n"
    except GeneratorExit:
        # 客户端断开（AbortController）时取消后台任务
        agent_task.cancel()
    finally:
        set_rag_step_queue(None)
```

**架构优势**：
- RAG 工具在 ThreadPoolExecutor 中运行时，`emit_rag_step` 通过 `call_soon_threadsafe` 将步骤注入主线程队列
- 无需等待 Agent 产出 token，检索步骤可以**独立实时推送**
- 前端收到第一个 token 后才关闭思考动画，实现无缝过渡

#### 4.3.3 会话存储 `ConversationStorage`

基于 JSON 文件的会话管理：
- 按 `user_id/session_id` 二级索引存储
- 支持消息序列化/反序列化（LangChain Message → JSON）
- 超过 50 条消息时自动摘要压缩

### 4.4 RAG 流水线 rag_pipeline.py

使用 **LangGraph StateGraph** 构建的检索流程状态机：

```
┌──────────────────┐
│  retrieve_initial │  初次检索（Hybrid + Rerank + Auto-Merging）
└────────┬─────────┘
         ▼
┌──────────────────┐
│  grade_documents  │  相关性评分（LLM 结构化输出 yes/no）
└────────┬─────────┘
         ▼
    ┌────┴────┐
    │ 路由判断 │
    └────┬────┘
         │
    ┌────┴────────────┐
    │                 │
  "generate"       "rewrite_question"
   直接生成答案      ▼
              ┌──────────────────┐
              │ retrieve_expanded │  扩展检索（Step-Back / HyDE）
              └────────┬─────────┘
                      ▼
                    END
```

**RAGState 状态定义**：

```python
class RAGState(TypedDict):
    question: str              # 原始问题
    query: str                 # 当前查询
    context: str               # 格式化后的上下文
    docs: List[dict]           # 检索到的文档
    route: Optional[str]       # 路由决策
    expansion_type: Optional[str]   # 扩展类型
    expanded_query: Optional[str]   # 扩展后查询
    step_back_question: Optional[str]
    step_back_answer: Optional[str]
    hypothetical_doc: Optional[str]  # HyDE 假设文档
    rag_trace: Optional[dict]       # 追踪信息
```

### 4.5 检索工具 tools.py

定义了 LangChain Agent 可调用的两个工具：

#### `get_current_weather`
- 调用高德天气 API
- 支持基础天气和未来天气预报

#### `search_knowledge_base`
- **关键入口**：触发完整 RAG 流程
- 内置调用次数守卫（每轮最多 1 次）
- 调用 `rag_pipeline.run_rag_graph(query)` 执行检索
- 返回格式化后的文档片段列表

**跨线程事件机制**：
```python
_RAG_STEP_QUEUE = None  # asyncio.Queue
_RAG_STEP_LOOP = None   # 捕获的主线程事件循环

def set_rag_step_queue(queue):
    # 在主线程中捕获当前运行中的 Loop
    _RAG_STEP_LOOP = asyncio.get_running_loop()
    _RAG_STEP_QUEUE = queue

def emit_rag_step(icon, label, detail):
    # 从子线程安全调度回主 Loop
    _RAG_STEP_LOOP.call_soon_threadsafe(
        _RAG_STEP_QUEUE.put_nowait,
        {"icon": icon, "label": label, "detail": detail}
    )
```

### 4.6 RAG 工具库 rag_utils.py

#### Auto-Merging 合并

```python
def _auto_merge_documents(docs, top_k):
    # 两段合并：L3 → L2，再 L2 → L1
    # 条件：同一父块的叶子块数量 >= AUTO_MERGE_THRESHOLD (默认2)
    merged, count1 = _merge_to_parent_level(docs, threshold=2)
    merged, count2 = _merge_to_parent_level(merged, threshold=2)
    return merged[:top_k]
```

合并策略：如果一个 L2 父块有 ≥2 个 L3 叶子块被召回，则用父块替换叶子块，扩大上下文。

#### Rerank 精排

```python
def _rerank_documents(query, docs, top_k):
    # 调用 Jina Rerank API
    payload = {
        "model": RERANK_MODEL,
        "query": query,
        "documents": [doc["text"] for doc in docs],
        "top_n": top_k,
        "return_documents": False,
    }
    # 返回带 rerank_score 的重排结果
```

#### Step-Back 查询扩展

```python
def step_back_expand(query):
    # 1. LLM 生成退步问题（更概括性的高层概念）
    step_back_question = _generate_step_back_question(query)
    # 2. LLM 回答退步问题（通用原理）
    step_back_answer = _answer_step_back_question(step_back_question)
    # 3. 组合扩展
    expanded_query = f"{query}\n\n退步问题：{step_back_question}\n退步问题答案：{step_back_answer}"
```

#### HyDE 查询扩展

```python
def generate_hypothetical_document(query):
    # LLM 根据问题生成一段"假设性文档"
    # 以假乱真的文档片段用于检索，捕获语义相关但措辞不同的内容
```

### 4.7 Milvus 客户端 milvus_client.py

#### 集合 Schema 设计

```python
# 密集向量字段（来自 Embedding API）
schema.add_field("dense_embedding", DataType.FLOAT_VECTOR, dim=2560)

# 稀疏向量字段（来自 BM25）
schema.add_field("sparse_embedding", DataType.SPARSE_FLOAT_VECTOR)

# 元数据字段
schema.add_field("text", DataType.VARCHAR, max_length=2000)
schema.add_field("filename", DataType.VARCHAR, max_length=255)
schema.add_field("file_type", DataType.VARCHAR, max_length=50)
schema.add_field("page_number", DataType.INT64)
schema.add_field("chunk_idx", DataType.INT64)

# Auto-Merging 层级字段
schema.add_field("chunk_id", DataType.VARCHAR, max_length=512)
schema.add_field("parent_chunk_id", DataType.VARCHAR, max_length=512)
schema.add_field("root_chunk_id", DataType.VARCHAR, max_length=512)
schema.add_field("chunk_level", DataType.INT64)
```

#### 索引配置

```python
# 密集向量：HNSW（M=16, efConstruction=256）
index_params.add_index(
    field_name="dense_embedding",
    index_type="HNSW",
    metric_type="IP",  # 内积（适用于归一化向量）
    params={"M": 16, "efConstruction": 256}
)

# 稀疏向量：SPARSE_INVERTED_INDEX（drop_ratio_build=0.2）
index_params.add_index(
    field_name="sparse_embedding",
    index_type="SPARSE_INVERTED_INDEX",
    metric_type="IP",
    params={"drop_ratio_build": 0.2}
)
```

#### 混合检索 `hybrid_retrieve`

```python
# 同时发起稠密和稀疏两路搜索请求
dense_search = AnnSearchRequest(
    data=[dense_embedding],
    anns_field="dense_embedding",
    param={"metric_type": "IP", "params": {"ef": 64}},
    limit=top_k * 2,
)
sparse_search = AnnSearchRequest(
    data=[sparse_embedding],
    anns_field="sparse_embedding",
    param={"metric_type": "IP", "params": {"drop_ratio_search": 0.2}},
    limit=top_k * 2,
)

# RRF 融合（k=60）
reranker = RRFRanker(k=60)
results = client.hybrid_search(
    collection_name=collection_name,
    reqs=[dense_search, sparse_search],
    ranker=reranker,
    limit=top_k,
)
```

### 4.8 向量化服务 embedding.py

#### 稠密向量

```python
def get_embeddings(self, texts):
    # 调用 Embedding API
    response = requests.post(f"{self.base_url}/embeddings", json={
        "model": self.embedder,
        "input": texts,
        "encoding_format": "float"
    })
    return [item["embedding"] for item in response.json()["data"]]
```

#### BM25 稀疏向量

```python
def tokenize(self, text):
    # 中英文混合分词
    # 中文：按字符分割
    # 英文：按单词分割
    ...

def get_sparse_embedding(self, text):
    # 1. 分词
    tokens = self.tokenize(text)
    # 2. 计算词频 TF
    tf = Counter(tokens)
    # 3. 计算 BM25 分数
    # score = IDF * (tf * (k1+1)) / (tf + k1*(1-b+b*doc_len/avg_doc_len))
    ...
    # 4. 返回 {index: score} 格式的稀疏向量
    return sparse_vector

def fit_corpus(self, texts):
    # 批量入库前拟合语料库
    # 统计全局 IDF、词汇表、文档频率
```

### 4.9 文档加载器 document_loader.py

三级滑动窗口分块策略：

```python
# 三层分块大小配置
level_1_size = chunk_size * 2    # ~1000 tokens，大段落
level_2_size = chunk_size        # ~500 tokens，中等段落
level_3_size = chunk_size // 2   # ~250 tokens，小段落

# 层级关系
L1 (root) → 包含多个 → L2 (parent) → 包含多个 → L3 (leaf)
```

**分块元数据**：
```python
{
    "text": "...",
    "chunk_id": "filename.pdf::p1::l1::0",      # 唯一标识
    "parent_chunk_id": "",                        # L1 无父块
    "root_chunk_id": "filename.pdf::p1::l1::0",
    "chunk_level": 1,                            # 1/2/3
    "chunk_idx": 0,                              # 全局序号
    "filename": "filename.pdf",
    "file_type": "PDF",
    "page_number": 1,
}
```

**存储策略**：
- **L3 叶子块** → Milvus（用于向量检索）
- **L1/L2 父块** → JSON DocStore（用于 Auto-Merging 合并时读取）

### 4.10 父块存储 parent_chunk_store.py

基于本地 JSON 的简单 DocStore：

```python
# 数据结构
{
    "filename.pdf::p1::l1::0": {
        "text": "...",
        "chunk_id": "filename.pdf::p1::l1::0",
        "parent_chunk_id": "",
        "root_chunk_id": "filename.pdf::p1::l1::0",
        "chunk_level": 1,
        ...
    },
    ...
}

# 按 chunk_id 批量查询
def get_documents_by_ids(self, chunk_ids):
    store = self._load()
    return [store[item] for item in chunk_ids if item in store]
```

### 4.11 Milvus 写入器 milvus_writer.py

```python
def write_documents(self, documents, batch_size=50):
    # 1. 初始化集合
    milvus_manager.init_collection()

    # 2. 拟合语料库（用于 BM25 IDF）
    self.embedding_service.fit_corpus(all_texts)

    # 3. 批量处理
    for batch in batches:
        # 同时生成稠密向量 + 稀疏向量
        dense_embs, sparse_embs = embedding_service.get_all_embeddings(texts)
        # 构造插入数据
        insert_data = [
            {
                "dense_embedding": dense_emb,
                "sparse_embedding": sparse_emb,
                "text": doc["text"],
                ...metadata...
            }
            for doc, dense_emb, sparse_emb in zip(batch, dense_embs, sparse_embs)
        ]
        milvus_manager.insert(insert_data)
```

### 4.12 数据模型 schemas.py

所有接口的 Pydantic 模型定义，包括：
- `ChatRequest` / `ChatResponse` — 聊天请求/响应
- `RagTrace` — RAG 追踪信息（完整模型，支持 RAG 各阶段参数）
- `SessionInfo` / `SessionListResponse` — 会话列表
- `DocumentInfo` / `DocumentUploadResponse` — 文档信息
- `MessageInfo` — 单条消息（含 `rag_trace` 字段）

### 4.13 前端架构

#### 技术选型
- **Vue 3 CDN**：单文件 SPA，无构建步骤
- **marked**：Markdown → HTML 渲染
- **highlight.js**：代码语法高亮
- **原生 Fetch API**：SSE 流式请求
- **Font Awesome**：图标

#### 核心逻辑 (script.js)

##### 1. SSE 流式消息处理

```javascript
async handleSend() {
    const response = await fetch('/chat/stream', {
        method: 'POST',
        body: JSON.stringify({ message, user_id, session_id }),
        signal: this.abortController.signal,  // 支持 AbortController 终止
    });

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });

        // 按 \n\n 分割 SSE 事件
        while ((eventEndIndex = buffer.indexOf('\n\n')) !== -1) {
            const eventStr = buffer.slice(0, eventEndIndex);
            buffer = buffer.slice(eventEndIndex + 2);

            const data = JSON.parse(eventStr.slice(6));

            if (data.type === 'content') {
                // 收到 token，关闭思考动画，在气泡内追加文本
                if (botMsg.isThinking) botMsg.isThinking = false;
                botMsg.text += data.content;
            } else if (data.type === 'rag_step') {
                // 实时 RAG 步骤，追加到思考链路
                botMsg.ragSteps.push(data.step);
            } else if (data.type === 'trace') {
                // RAG Trace（回答完成后发送）
                botMsg.ragTrace = data.rag_trace;
            }
        }
    }
}
```

##### 2. 思考气泡二合一

- 发送消息后立即创建 `isThinking: true` 的气泡
- 收到 `rag_step` 事件时更新动态步骤
- 收到第一个 `content` token 时 `isThinking = false`，无缝切换到流式文本
- **全程只有一个气泡**，无 UI 抖动

##### 3. 文档上传

- `FormData` 提交到 `/documents/upload`
- 刷新文档列表显示上传结果

---

## 5. 数据流与核心流程

### 5.1 聊天流式响应流程

```
用户发送消息
    │
    ▼
POST /chat/stream
    │
    ▼
FastAPI StreamingResponse 启动
    │
    ├─ 创建 asyncio.Queue（统一输出队列）
    ├─ 设置 _RagStepProxy → emit_rag_step() 路由到队列
    └─ 启动 _agent_worker 后台任务（asyncio.create_task）
         │
         ├─ agent.astream(stream_mode="messages") 逐 token 产出
         │    ├─ AIMessageChunk（文本）→ {"type": "content"} 入队
         │    └─ tool_call_chunks（工具调用）→ 跳过
         │
         └─ 工具在 ThreadPoolExecutor 中执行
              emit_rag_step() → loop.call_soon_threadsafe → 入队
              {"type": "rag_step", "step": {...}}

    ▼
主循环：await output_queue.get() → yield SSE
    │
    ▼
前端 ReadableStream 逐块读取
    │
    ├─ type=rag_step → 更新思考链路
    ├─ type=content  → 打字机效果
    └─ type=trace   → 显示检索过程详情
```

### 5.2 RAG 检索全链路

```
用户问题
    │
    ▼
retrieve_initial（检索节点）
    │
    ├─ Embedding API → 稠密向量
    ├─ BM25 → 稀疏向量
    ├─ Milvus Hybrid Search → 叶子层召回（RRF 融合）
    ├─ Jina Rerank API → 精排
    ├─ Auto-Merging → 叶子块合并为父块
    └─ emit_rag_step("🔍", "正在检索知识库...")
    │
    ▼
grade_documents（评分节点）
    │
    ├─ LLM + Pydantic Structure → 二元评分（yes/no）
    ├─ yes → 直接进入生成
    └─ no → 进入重写阶段
    │
    ▼
rewrite_question（重写节点）
    │
    ├─ 路由选择（step_back / hyde / complex）
    ├─ Step-Back：生成概括性问题 + 通用答案
    ├─ HyDE：生成假设性文档
    └─ emit_rag_step("✏️", "正在重写查询...")
    │
    ▼
retrieve_expanded（扩展检索节点）
    │
    ├─ 对扩展查询再次 Hybrid 检索
    ├─ 合并多路召回结果（去重 + 重排）
    └─ emit_rag_step("🔄", "使用扩展查询重新检索...")
    │
    ▼
Agent 流式生成最终答案
```

### 5.3 文档上传入库流程

```
前端上传文件（PDF/Word/Excel）
    │
    ▼
POST /documents/upload
    │
    ├─ 删除旧向量（同名文件重新上传时）
    ├─ 保存原文件到 data/documents/
    │
    ▼
DocumentLoader 加载文档
    │
    ├─ PyPDFLoader / Docx2txtLoader / UnstructuredExcelLoader
    ├─ 三级滑动窗口分块（L1/L2/L3）
    └─ 生成 chunk_id / parent_chunk_id / root_chunk_id 元数据
    │
    ├─ L1/L2 父块 → ParentChunkStore.upsert_documents()
    │                 → 写入 data/parent_chunks.json
    │
    └─ L3 叶子块 → MilvusWriter.write_documents()
                       ├─ fit_corpus()（BM25 IDF 统计）
                       ├─ get_all_embeddings()（稠密 + 稀疏向量）
                       └─ milvus_manager.insert()（批量写入）
```

### 5.4 会话记忆管理

```
用户发送消息
    │
    ▼
storage.load(user_id, session_id) → 历史消息列表
    │
    ▼
消息数 > 50？
    │
    ├─ 是 → summarize_old_messages() → 生成摘要
    │         → 保留最近 10 条 + SystemMessage(摘要)
    │
    └─ 否 → 直接追加 HumanMessage
    │
    ▼
agent.invoke() → 生成回答
    │
    ▼
messages.append(AIMessage(回答))
    │
    ▼
storage.save(user_id, session_id, messages)
    → 写入 data/customer_service_history.json
```

---

## 6. 关键技术点

### 6.1 混合检索 (Hybrid Search)

**原理**：同时利用稠密向量（语义相似性）和稀疏向量（关键词匹配），弥补单一检索方式的不足。

| 检索方式 | 优势 | 劣势 |
|----------|------|------|
| Dense Only | 语义理解强 | 不擅长精确术语匹配 |
| Sparse Only | 关键词精准 | 忽略语义相关性 |
| **Hybrid** | **兼顾两者** | 实现复杂度高 |

**实现**：Milvus 的 `AnnSearchRequest` 同时发起两路搜索请求，再通过 RRF 算法融合结果。

### 6.2 RRF 排序融合

**公式**：

$$RRF(d) = \sum_{i=1}^{N} \frac{1}{k + rank_i(d)}$$

- $k$：默认 60（超参数，控制排名差异的衰减）
- $rank_i(d)$：文档 $d$ 在第 $i$ 路检索中的排名

**特点**：无参数化融合，无需调节权重，仅依赖排名顺序。适合两路检索量纲不同的情况。

### 6.3 三级分块 + Auto-Merging

```
文档原文
    │
    ├─ L1 块 1（~1000 tokens）─┬─ L2 块 1-1（~500）─┬─ L3 块 1-1-1（~250）
    │                          │                     ├─ L3 块 1-1-2
    │                          ├─ L2 块 1-2
    │                          │                     ├─ L3 块 1-2-1
    │                          │                     └─ L3 块 1-2-2
    │                          │
    ├─ L1 块 2 ...
```

**Auto-Merging 逻辑**：
- 检索时只召回 L3 叶子块（减少向量冗余）
- 如果同一个 L2 父块下有 ≥2 个 L3 叶子块被召回 → 用 L2 父块替换
- 如果同一个 L1 父块下有 ≥2 个 L2 块被召回 → 用 L1 父块替换
- 效果：小块精准匹配 + 父块扩大上下文

### 6.4 Jina Rerank 精排

**流程**：
1. Hybrid 检索召回 top_k × 3 个候选（candidate_k）
2. 将候选文本 + 查询发送给 Jina Rerank API
3. API 返回按相关性排序的结果及分数
4. 取 top_k 进入生成阶段

**优势**：比直接向量检索更准确区分语义相关性与表面词汇匹配。

### 6.5 查询重写 (Step-Back / HyDE)

| 策略 | 适用场景 | 核心思想 |
|------|----------|----------|
| **step_back** | 包含具体细节的问题 | 抽象出通用原理再检索 |
| **hyde** | 模糊、概念性问题 | 生成假文档引导检索 |
| **complex** | 多步骤复杂问题 | 同时使用 step_back + hyde |

### 6.6 相关性评分门控

使用 LLM + Pydantic 结构化输出判断文档相关性：

```python
class GradeDocuments(BaseModel):
    binary_score: str  # "yes" 或 "no"

# 如果评分为 "no"，触发查询重写 → 扩展检索
# 如果评分为 "yes"，直接进入生成
```

### 6.7 跨线程 RAG 步骤推送

**问题**：FastAPI 的 asyncio 事件循环在主线程运行，但 LangChain 同步工具被调度到 ThreadPoolExecutor 子线程执行。

**解决方案**：Global Loop Capture + Threadsafe Callback

```python
# 主线程
_RAG_STEP_LOOP = asyncio.get_running_loop()
_RAG_STEP_QUEUE = queue

# 子线程（工具内部）
_RAG_STEP_LOOP.call_soon_threadsafe(
    _RAG_STEP_QUEUE.put_nowait,
    step_data
)
```

`call_soon_threadsafe` 是 asyncio 唯一允许从其他线程向 Loop 注入回调的方法，确保 RAG 步骤在工具执行期间实时推送。

### 6.8 流式输出 + 打字机效果

**SSE 协议**：每个事件格式为 `data: {JSON}\n\n`

**前端处理**：
1. `response.body.getReader()` 逐块读取响应
2. 累积到缓冲区，按 `\n\n` 分割事件
3. 解析 `data: ` 前缀后的 JSON
4. 追加文本到气泡，实现打字机效果

### 6.9 回答终止功能

**前端**：`AbortController.abort()` 取消正在进行的 fetch 请求

**后端**：FastAPI 检测到客户端断开连接时，向 SSE 生成器抛出 `GeneratorExit`

```python
except GeneratorExit:
    agent_task.cancel()  # 立即取消后台 Agent 任务
    # → asyncio.CancelledError 被注入
    # → httpx 关闭 TCP 连接
    # → 上游 LLM 服务检测到掉线，停止推理
```

### 6.10 会话摘要压缩

当消息数超过 50 条时：
1. 提取最近 40 条消息
2. 调用 LLM 生成摘要（"包含用户信息、重要事实、待办事项"）
3. 保留摘要 + 最近 10 条消息，丢弃中间部分
4. 以 SystemMessage 注入摘要

---

## 7. 环境配置

创建 `.env` 文件：

```env
# ===== 模型配置 =====
ARK_API_KEY=your_ark_api_key
MODEL=your_model_name
BASE_URL=https://your-llm-endpoint/v1
EMBEDDER=your_embedding_model

# ===== Rerank（可选）=====
RERANK_MODEL=your_rerank_model
RERANK_BINDING_HOST=https://your-rerank-host
RERANK_API_KEY=your_rerank_api_key

# ===== Milvus =====
MILVUS_HOST=127.0.0.1
MILVUS_PORT=19530
MILVUS_COLLECTION=embeddings_collection

# ===== Auto-Merging =====
AUTO_MERGE_ENABLED=true
AUTO_MERGE_THRESHOLD=2
LEAF_RETRIEVE_LEVEL=3

# ===== 工具（可选）=====
AMAP_WEATHER_API=https://restapi.amap.com/v3/weather/weatherInfo
AMAP_API_KEY=your_amap_api_key
```

---

## 8. 部署指南

### 8.1 环境准备

- Python 3.12+
- Docker / Docker Compose
- 推荐使用 `uv` 作为包管理器

### 8.2 安装依赖

```bash
# 克隆项目
cd SuperMew-main

# 安装 Python 依赖
uv sync

# 或 pip
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
pip install -e .
```

### 8.3 启动 Milvus

```bash
docker compose up -d

# 查看服务状态
docker compose ps

# 查看日志
docker compose logs -f standalone
```

**端口说明**：
| 服务 | 端口 |
|------|------|
| Milvus | 19530 |
| Milvus 健康检查 | 9091 |
| MinIO API | 9000 |
| MinIO Console | 9001 |
| Attu（可视化） | 8080 |

### 8.4 启动应用

```bash
uv run uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

### 8.5 访问

- 前端页面：http://127.0.0.1:8000/
- API 文档：http://127.0.0.1:8000/docs

---

## 9. API 接口速查

### 聊天

```bash
# 流式聊天
curl -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "RAG 是什么", "user_id": "user1", "session_id": "sess1"}'

# 非流式聊天
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "RAG 是什么", "user_id": "user1", "session_id": "sess1"}'
```

### 会话

```bash
# 列出会话
curl http://127.0.0.1:8000/sessions/user1

# 获取会话消息
curl http://127.0.0.1:8000/sessions/user1/sess1

# 删除会话
curl -X DELETE http://127.0.0.1:8000/sessions/user1/sess1
```

### 文档

```bash
# 列出文档
curl http://127.0.0.1:8000/documents

# 上传文档
curl -X POST http://127.0.0.1:8000/documents/upload \
  -F "file=@/path/to/document.pdf"

# 删除文档
curl -X DELETE http://127.0.0.1:8000/documents/document.pdf
```

---

## 10. 未来迭代方向

### RAG 优化
- 文档结构感知分块（按标题/段落/表格/代码块智能切分）
- 多文档冲突处理（显式标注「来源存在冲突」）
- 子问题分解（CoT / 专门分解模型）
- 多文档 Refine（串行 Refine）

### 检索增强
- BM25 参数（k1、b）自动化调优
- 多模态 Embedding（支持图片、图表）
- Rerank 策略评估（top_k、candidate_k 比例调优）

### 评估体系
- 构建标准标注集
- 评估 Dense Only / Sparse Only / Hybrid / Hybrid+Rerank 各模式效果

### 系统能力
- 用户认证（SQLAlchemy + 加密密码）
- Redis 会话缓存
- 多 Agent 分工协作
- 暂停/人工介入机制
- 死循环检测与恢复

---

*文档版本：2026-03-26*

