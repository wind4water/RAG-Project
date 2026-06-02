"""
嵌入模型管理 - 支持 OpenAI 兼容接口（包括智谱 AI）
智谱 AI Embedding API: https://open.bigmodel.cn/dev/api#vector
"""
from typing import Optional
from langchain_openai import OpenAIEmbeddings
from langchain_core.embeddings import Embeddings
import os
import logging
import httpx
import urllib3

logger = logging.getLogger(__name__)

# SSL 验证配置（默认启用）
_SSL_VERIFY = os.getenv("SSL_VERIFY", "true").lower() != "false"
_http_client = None
if not _SSL_VERIFY:
    logger.warning("⚠️ SSL 证书验证已禁用（SSL_VERIFY=false）")
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    _http_client = httpx.Client(verify=False)


def create_embeddings(
    model_name: Optional[str] = None,
    embedding_type: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    chunk_size: Optional[int] = None,
    device: Optional[str] = None
) -> Embeddings:
    """
    创建 Embedding 实例（工厂函数）
    
    直接返回 LangChain 原生的 Embeddings 对象，避免序列化问题
    """
    emb_type = embedding_type or os.getenv("EMBEDDING_TYPE", "local")
    model = model_name or os.getenv("EMBEDDING_MODEL", "bge-base-zh-v1.5")
    
    if emb_type == "local":
        return _create_local_embeddings(model, device)
    else:
        return _create_remote_embeddings(model, api_key, base_url, chunk_size)


def _create_local_embeddings(
    model_name: str,
    device: Optional[str] = None
) -> Embeddings:
    """创建本地 Embedding 模型"""
    from langchain_huggingface import HuggingFaceEmbeddings
    
    dev = device or os.getenv("EMBEDDING_DEVICE", "cpu")
    logger.info(f"🔧 初始化本地嵌入模型: {model_name} (device={dev})")

    model_map = {
        "bge-base-zh-v1.5": "BAAI/bge-base-zh-v1.5",
        "bge-large-zh-v1.5": "BAAI/bge-large-zh-v1.5",
        "text2vec-base-chinese": "shibing624/text2vec-base-chinese",
        "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
        "paraphrase-multilingual-MiniLM-L12-v2": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    }

    full_model_name = model_map.get(model_name, model_name)

    embeddings = HuggingFaceEmbeddings(
        model_name=full_model_name,
        model_kwargs={'device': dev},
        encode_kwargs={'normalize_embeddings': True}
    )

    logger.info(f"✅ 本地嵌入模型加载成功: {full_model_name}")
    return embeddings


def _create_remote_embeddings(
    model_name: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    chunk_size: Optional[int] = None
) -> Embeddings:
    """创建远程 API Embedding 模型（OpenAI/智谱等兼容接口）"""
    logger.info(f"🌐 初始化远程嵌入模型: {model_name}")
    
    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("❌ remote 模式需要配置 OPENAI_API_KEY")
    
    url = base_url or os.getenv("OPENAI_BASE_URL")
    size = chunk_size or int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))

    emb_kwargs = {
        "model": model_name,
        "api_key": key,
        "chunk_size": size,
    }
    
    if url:
        emb_kwargs["base_url"] = url
        logger.info(f"   - 使用自定义 API 端点: {url}")
    
    if not _SSL_VERIFY:
        emb_kwargs["http_client"] = _http_client

    embeddings = OpenAIEmbeddings(**emb_kwargs)
    logger.info(f"✅ 远程嵌入模型配置成功")
    return embeddings


def get_dimension(model_name: str) -> int:
    """获取嵌入向量维度"""
    dimensions = {
        # 本地模型
        "bge-base-zh-v1.5": 768,
        "bge-large-zh-v1.5": 1024,
        "text2vec-base-chinese": 768,
        "all-MiniLM-L6-v2": 384,
        "paraphrase-multilingual-MiniLM-L12-v2": 384,
        # OpenAI 模型
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
        # 智谱 AI 模型
        "embedding-2": 1024,
        "embedding-3": 1024,
    }
    return dimensions.get(model_name, 768)


# 保留 EmbeddingManager 类以兼容现有代码
class EmbeddingManager:
    """嵌入模型管理器（兼容旧代码，直接返回原生 Embeddings）"""

    def __init__(
        self,
        model_name: str = "bge-base-zh-v1.5",
        embedding_type: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        chunk_size: Optional[int] = None,
        device: Optional[str] = None
    ):
        self.embedding_type = embedding_type or os.getenv("EMBEDDING_TYPE", "local")
        self.model_name = model_name
        self.device = device or os.getenv("EMBEDDING_DEVICE", "cpu")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self.chunk_size = chunk_size or int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))
        self._embeddings = None

    @property
    def embeddings(self) -> Embeddings:
        """获取嵌入模型实例"""
        if self._embeddings is None:
            self._embeddings = create_embeddings(
                model_name=self.model_name,
                embedding_type=self.embedding_type,
                api_key=self.api_key,
                base_url=self.base_url,
                chunk_size=self.chunk_size,
                device=self.device
            )
        return self._embeddings

    def embed_query(self, text: str) -> list[float]:
        return self.embeddings.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embeddings.embed_documents(texts)

    def get_dimension(self) -> int:
        return get_dimension(self.model_name)

    def get_info(self) -> dict:
        return {
            "type": self.embedding_type,
            "model": self.model_name,
            "dimension": self.get_dimension(),
            "device": self.device if self.embedding_type == "local" else "N/A",
            "api_endpoint": self.base_url if self.embedding_type == "remote" else "N/A",
        }
