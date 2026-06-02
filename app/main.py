# 确保工作目录是项目根目录（支持 python app/main.py 和 uvicorn 两种启动方式）
import os
import sys

# 获取项目根目录（main.py 所在目录的上级）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)

# 必须先加载环境变量，再导入其他模块
from dotenv import load_dotenv
load_dotenv()

# 配置日志输出到控制台
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)

from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from app.rag import rag_system  # RAG 系统
import uvicorn
import os


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理 - 仅初始化RAG系统"""
    # 初始化 RAG 系统（如果启用）
    try:
        await rag_system.initialize()
        print("✅ RAG 系统初始化完成")
    except Exception as e:
        print(f"⚠️ RAG 系统初始化失败: {e}")
        print("   请检查配置或查看启动日志")

    yield
    # 关闭时清理
    print("🔄 Shutting down...")


# 创建FastAPI应用
app = FastAPI(
    title="RAG Service",
    description="基于 LangChain 的 RAG 检索增强生成服务，支持多模型混合检索",
    version="2.0.0",
    lifespan=lifespan
)


@app.get("/")
async def root():
    """根路径 - 返回服务信息"""
    return {
        "message": "RAG Service API",
        "description": "检索增强生成服务",
        "version": "2.0.0",
        "endpoints": {
            "GET /": "服务信息",
            "GET /health": "健康检查",
            "POST /rag/query": "RAG 知识库问答",
            "POST /rag/rebuild": "重建知识库（全量）",
            "POST /rag/sync": "智能同步知识库（增量更新）⭐推荐",
            "GET /rag/stats": "RAG 系统统计信息",
        }
    }


@app.get("/health")
async def health():
    """健康检查"""
    return {
        "status": "healthy",
        "rag_initialized": rag_system._initialized,
        "rag_enabled": rag_system.config.enabled if rag_system.config else False,
    }


# ============================================================================
# RAG 相关接口
# ============================================================================

class RAGQueryRequest(BaseModel):
    """RAG 查询请求"""
    question: str = Field(..., description="用户问题")
    with_sources: bool = Field(default=True, description="是否返回来源信息")
    metadata_filter: dict | None = Field(
        default=None,
        description="可选的元数据过滤条件（Chroma filter），例如 {\"filename\": \"README.md\"}"
    )
    doc_group: str | None = Field(
        default=None,
        description="可选的文档分组收窄条件（'documents' 或 'projects'）"
    )


class RAGQueryResponse(BaseModel):
    """RAG 查询响应"""
    answer: str = Field(..., description="答案")
    sources: list = Field(default=[], description="来源列表")
    source_count: int = Field(default=0, description="来源数量")


@app.post("/rag/query", response_model=RAGQueryResponse)
async def rag_query(request: RAGQueryRequest):
    """
    RAG 知识库问答

    - **question**: 用户问题
    - **with_sources**: 是否返回来源信息（默认 true）
    - **metadata_filter**: 可选元数据过滤条件（例如 `{"extension": ".md"}`）

    返回基于知识库的答案及来源
    """
    try:
        if not rag_system._initialized:
            raise HTTPException(
                status_code=503,
                detail="RAG 系统未初始化。请检查 RAG_ENABLED 配置或查看启动日志"
            )

        result = await rag_system.query(
            question=request.question,
            with_sources=request.with_sources,
            metadata_filter=request.metadata_filter,
            doc_group=request.doc_group
        )

        return RAGQueryResponse(
            answer=result.get("answer", ""),
            sources=result.get("sources", []),
            source_count=result.get("source_count", 0)
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG 查询失败: {str(e)}")


class RebuildRequest(BaseModel):
    """重建知识库请求体"""
    targets: Optional[List[str]] = Field(
        default=None,
        description="重建目标列表: es(关键词索引), doc(文档向量库), code(代码向量库)。不传或传空则全部重建",
        examples=[["es"], ["doc", "code"]]
    )


@app.post("/rag/rebuild")
async def rag_rebuild(request: RebuildRequest = RebuildRequest()):
    """
    重建知识库（支持选择性重建）

    请求体 JSON 参数 targets（可选）:
    - "es": 重建 ES 关键词索引（IK 分词）
    - "doc": 重建文档向量库（BGE 等通用文本模型）
    - "code": 重建代码向量库（UniXcoder/CodeBERT 等代码模型）
    - 不传或传空: 全部重建

    示例:
    - POST /rag/rebuild                        → 全部重建
    - POST /rag/rebuild  {"targets":["es"]}    → 仅重建 ES 关键词索引
    - POST /rag/rebuild  {"targets":["doc","code"]} → 重建文档和代码向量库
    """
    try:
        if not rag_system._initialized:
            raise HTTPException(
                status_code=503,
                detail="RAG 系统未初始化。请检查 RAG_ENABLED 配置"
            )

        result = await rag_system.rebuild_knowledge_base(targets=request.targets)
        target_desc = ", ".join(request.targets) if request.targets else "全部"
        return {
            "message": f"知识库重建完成 (targets: {target_desc})",
            **result
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"重建知识库失败: {str(e)}")


@app.post("/rag/sync")
async def rag_sync():
    """
    智能同步知识库（增量更新）⭐

    自动检测文档变更，只更新变化的部分：
    - 新增文档：索引新文档
    - 修改文档：删除旧版本，索引新版本
    - 删除文档：从索引中移除

    推荐：日常使用此接口，性能更好
    """
    try:
        if not rag_system._initialized:
            raise HTTPException(
                status_code=503,
                detail="RAG 系统未初始化。请检查 RAG_ENABLED 配置"
            )

        result = await rag_system.sync_knowledge_base()

        if result["has_changes"]:
            return {
                "message": "知识库智能同步完成",
                **result
            }
        else:
            return {
                "message": "知识库无变更，跳过同步",
                **result
            }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"同步知识库失败: {str(e)}")


@app.get("/rag/stats")
async def rag_stats():
    """
    获取 RAG 系统统计信息

    返回：
    - 系统状态
    - 文档数量
    - 配置信息
    """
    try:
        stats = rag_system.get_stats()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取 RAG 统计信息失败: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        reload_excludes=[
            "data",
            "vectordb",
            "checkpoints",
        ]
    )
