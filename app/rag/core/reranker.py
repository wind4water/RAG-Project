"""
Reranker 模块 - 重排序器统一入口

使用 GLM-Rerank API 对检索结果进行精排（无需 PyTorch）
该模块向后兼容，实际调用已迁移到 GLM-Reranker
"""
from typing import List, Optional
from langchain_core.documents import Document
import logging

# 从新的实现导入
from app.rag.core.glm_reranker import GLMReranker, GLMRerankerManager

logger = logging.getLogger(__name__)

# 向后兼容：保留旧的类名和接口
CrossEncoderReranker = GLMReranker
RerankerManager = GLMRerankerManager

logger.debug("Reranker 模块已加载（使用 GLM-Rank API）")
