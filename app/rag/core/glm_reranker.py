"""
GLM-Rerank API 封装
使用智谱 AI 的 GLM-Rerank 模型对检索结果进行精排
API 文档: https://open.bigmodel.cn/dev/api#rerank
"""
from typing import List, Optional
import os
import logging
import httpx
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class GLMReranker:
    """
    智谱 GLM-Rerank API 封装
    
    使用 OpenAI 兼容接口调用 GLM-Rerank 模型，无需 PyTorch
    """
    
    DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
    DEFAULT_MODEL = "glm-rerank"
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = None,
        top_n: int = 5,
        timeout: float = 30.0
    ):
        """
        初始化 GLM-Reranker
        
        Args:
            api_key: 智谱 API Key，默认从 OPENAI_API_KEY 环境变量获取
            base_url: API 基础 URL，默认智谱兼容接口地址
            model: 模型名称，默认 glm-rerank
            top_n: 返回结果数量
            timeout: API 调用超时时间
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", self.DEFAULT_BASE_URL)
        self.model = model or os.getenv("RERANKER_MODEL", self.DEFAULT_MODEL)
        self.top_n = top_n
        self.timeout = timeout
        
        if not self.api_key:
            raise ValueError("GLM-Reranker 需要配置 OPENAI_API_KEY")
        
        self._client = None
        
    def _get_client(self) -> httpx.Client:
        """获取 HTTP 客户端（懒加载）"""
        if self._client is None:
            ssl_verify = os.getenv("SSL_VERIFY", "true").lower() == "true"
            self._client = httpx.Client(
                timeout=self.timeout,
                verify=ssl_verify
            )
        return self._client
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: Optional[int] = None
    ) -> List[Document]:
        """
        对文档进行重排序
        
        Args:
            query: 查询文本
            documents: 待重排序的文档列表
            top_k: 返回前 top_k 个结果，默认使用构造时的 top_n
            
        Returns:
            按相关性排序的文档列表
        """
        if not documents:
            return []
        
        if len(documents) == 1:
            documents[0].metadata['_rerank_score'] = 1.0
            return documents
        
        top_n = top_k or self.top_n
        
        # 准备请求数据
        texts = [doc.page_content for doc in documents]
        
        try:
            results = self._call_api(query, texts, top_n)
            return self._apply_results(documents, results)
        except Exception as e:
            logger.warning(f"GLM-Rerank API 调用失败: {e}")
            raise
    
    def _call_api(
        self,
        query: str,
        documents: List[str],
        top_n: int
    ) -> List[dict]:
        """
        调用 GLM-Rerank API
        
        Args:
            query: 查询文本
            documents: 文档内容列表
            top_n: 返回结果数量
            
        Returns:
            API 返回的排序结果
        """
        url = f"{self.base_url}/rerank"
        
        # 确保使用 glm-rerank 模型
        model = self.model if "rerank" in self.model.lower() else self.DEFAULT_MODEL
        
        payload = {
            "model": model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
            "return_documents": False  # 我们已有原文档，只需索引和分数
        }
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        client = self._get_client()
        
        logger.debug(f"GLM-Rerank API 请求: {len(documents)} 个文档, top_n={top_n}")
        
        response = client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        
        data = response.json()
        
        if "results" not in data:
            raise ValueError(f"API 响应格式错误: {data}")
        
        return data["results"]
    
    def _apply_results(
        self,
        documents: List[Document],
        results: List[dict]
    ) -> List[Document]:
        """
        将 API 返回的排序结果应用到文档列表
        
        Args:
            documents: 原始文档列表
            results: API 返回的排序结果，每个元素包含 index 和 relevance_score
            
        Returns:
            重排序后的文档列表
        """
        reranked = []
        
        for item in results:
            idx = item.get("index", 0)
            score = item.get("relevance_score", 0.0)
            
            if 0 <= idx < len(documents):
                doc = documents[idx]
                # 创建文档副本避免修改原始对象
                new_doc = Document(
                    page_content=doc.page_content,
                    metadata=dict(doc.metadata) if doc.metadata else {}
                )
                new_doc.metadata['_rerank_score'] = float(score)
                reranked.append(new_doc)
        
        logger.info(
            f"GLM-Rerank 完成: {len(documents)} -> {len(reranked)} 条, "
            f"top_scores={[round(r.metadata.get('_rerank_score', 0), 4) for r in reranked[:3]]}"
        )
        
        return reranked
    
    def get_info(self) -> dict:
        """获取 Reranker 信息"""
        return {
            "type": "GLM-Rerank",
            "model": self.model,
            "base_url": self.base_url,
            "top_n": self.top_n,
            "initialized": self.api_key is not None
        }


class GLMRerankerManager:
    """
    GLM-Reranker 管理器
    
    管理 GLM-Reranker 实例，支持懒加载和全局访问
    """
    
    _instance: Optional[GLMReranker] = None
    _enabled: bool = True
    _init_error: Optional[str] = None
    
    @classmethod
    def get_reranker(cls) -> Optional[GLMReranker]:
        """获取 Reranker 实例（懒加载）"""
        if not cls._enabled:
            return None
        
        if cls._instance is None:
            try:
                # 检查环境变量是否禁用 reranker
                if os.getenv("RERANKER_ENABLED", "true").lower() == "false":
                    cls._enabled = False
                    logger.info("Reranker 已通过环境变量禁用")
                    return None
                
                cls._instance = GLMReranker()
                logger.info("✅ GLM-Reranker 初始化完成")
            except Exception as e:
                cls._init_error = str(e)
                logger.warning(f"⚠️ GLM-Reranker 初始化失败: {e}")
                cls._enabled = False
                return None
        
        return cls._instance
    
    @classmethod
    def is_enabled(cls) -> bool:
        """检查 Reranker 是否启用"""
        if not cls._enabled:
            return False
        return cls.get_reranker() is not None
    
    @classmethod
    def get_error(cls) -> Optional[str]:
        """获取初始化错误信息"""
        return cls._init_error
    
    @classmethod
    def rerank(
        cls,
        query: str,
        documents: List[Document],
        top_k: Optional[int] = None
    ) -> List[Document]:
        """
        对文档进行重排序（便捷方法）
        
        Args:
            query: 查询文本
            documents: 待重排序的文档列表
            top_k: 返回前 top_k 个结果
            
        Returns:
            按相关性排序的文档列表
        """
        reranker = cls.get_reranker()
        if reranker is None or not documents:
            # Reranker 未启用或文档为空，直接返回
            return documents
        
        return reranker.rerank(query, documents, top_k)
