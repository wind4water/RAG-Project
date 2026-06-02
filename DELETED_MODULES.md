# 模块删除清单

## 已删除的 /chat 链路模块

### 1. Agent 模块 (`app/agents/`)
- `memory.py` - 内存存储 Agent
- `sqlite.py` - SQLite 持久化 Agent（无工具）
- `sqlite_with_tools.py` - SQLite + Tool Calling Agent
- `postgres.py` - PostgreSQL 持久化 Agent
- `__init__.py` - Agent 包导出

### 2. 任务规划模块 (`app/planner/`)
- `task_planner.py` - 任务规划器
- `task_executor.py` - 任务执行器
- `models.py` - 任务数据模型
- `__init__.py` - Planner 包导出

### 3. Skill 系统 (`app/skills/`)
- `loader.py` - Skill 加载器
- `models.py` - Skill 数据模型
- `__init__.py` - Skills 包导出
- `defs/skill_template.json` - Skill 模板

### 4. 工具系统 (`app/tools/`)
- `builtin.py` - 9个内置工具
- `rag_tool.py` - RAG 搜索工具
- `loader.py` - 工具加载器
- `__init__.py` - Tools 包导出

### 5. Token 统计
- `app/token_usage.py` - Token 使用统计（仅 chat 链路使用）

### 6. 相关测试文件
- `tests/test_rag_tool.py`
- `tests/test_rag_tool_quick.py`
- `tests/integration/test_tool_calling.py`
- `tests/integration/test_new_features.py`
- `tests/demos/test_compression.py`

### 7. 相关脚本
- `scripts/test_rag_drift_debug.py`
- `scripts/test/test_langfuse_fixed.py`
- `scripts/test/test_langfuse_debug.py`

## 修改的文件

### `app/__init__.py`
- 移除 agents 导入
- 简化包导出

### `app/rag/core/chain.py`
- 移除 `from app.token_usage import record_llm_token_usage`
- 移除 `_record_token_usage` 方法中的 token 记录调用

## 保留的核心模块

### RAG 服务核心
```
app/
├── __init__.py              # 简化后的包导出
├── main.py                  # FastAPI RAG 服务入口
├── integrations/
│   └── __init__.py
└── rag/                     # RAG 系统（完整保留）
    ├── __init__.py
    ├── system.py            # RAG 系统管理器
    ├── config.py            # RAG 配置
    ├── core/                # RAG 核心组件
    │   ├── embeddings.py
    │   ├── vectorstore.py
    │   ├── hybrid_retriever.py
    │   ├── chain.py
    │   ├── document_registry.py
    │   ├── glm_reranker.py
    │   ├── reranker.py
    │   ├── es_keyword_retriever.py
    │   └── ... (其他检索器)
    ├── loaders/
    │   └── document_loader.py
    ├── processors/
    │   └── splitter.py
    └── utils/
```

## 服务变更

### 变更前
支持接口:
- `/chat` - 对话接口（支持工具调用）
- `/chat/stream` - 流式对话
- `/tools` - 查看可用工具
- `/history/{session_id}` - 获取历史记录
- `/sessions` - 列出所有会话
- `/stats/tokens/{session_id}` - Token 统计
- `/rag/query` - RAG 知识库问答
- `/rag/rebuild` - 重建知识库
- `/rag/sync` - 同步知识库
- `/rag/stats` - RAG 统计

### 变更后
支持接口:
- `/` - 服务信息
- `/health` - 健康检查
- `/rag/query` - RAG 知识库问答
- `/rag/rebuild` - 重建知识库
- `/rag/sync` - 同步知识库
- `/rag/stats` - RAG 统计

## 代码量对比

| 指标 | 变更前 | 变更后 | 减少 |
|------|--------|--------|------|
| Python 文件数 | ~47 | ~30 | ~17 (36%) |
| 代码行数(估算) | ~8000+ | ~4000 | ~4000 (50%) |
| 依赖复杂度 | 高 | 中 | - |

## 验证命令

```bash
# 验证导入
python -c "from app.main import app; print('✅ 导入成功')"

# 启动服务
python app/main.py
```
