"""
测试 GLM-Reranker 集成
"""
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.documents import Document
from app.rag.core.glm_reranker import GLMReranker, GLMRerankerManager


def test_glm_reranker_basic():
    """测试 GLM-Reranker 基本功能"""
    print("=" * 60)
    print("测试 GLM-Reranker 基本功能")
    print("=" * 60)
    
    # 检查环境变量
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
    
    if not api_key:
        print("❌ 未设置 OPENAI_API_KEY，跳过测试")
        print("   请设置环境变量: export OPENAI_API_KEY=your_key")
        return False
    
    print(f"✅ API Key: {'*' * 8}{api_key[-4:]}")
    print(f"✅ Base URL: {base_url}")
    
    try:
        # 创建 reranker 实例
        reranker = GLMReranker(api_key=api_key, base_url=base_url)
        print("✅ GLM-Reranker 初始化成功")
        
        # 测试数据
        query = "什么是机器学习"
        documents = [
            Document(page_content="机器学习是人工智能的一个分支，它使计算机能够从数据中学习。"),
            Document(page_content="深度学习是机器学习的一种，使用多层神经网络。"),
            Document(page_content="Python是一种流行的编程语言，广泛用于数据科学。"),
            Document(page_content="监督学习是机器学习的一种类型，使用标记数据训练模型。"),
            Document(page_content="无监督学习不需要标记数据，可以自动发现数据中的模式。"),
        ]
        
        print(f"\n查询: {query}")
        print(f"候选文档数: {len(documents)}")
        
        # 执行 rerank
        reranked = reranker.rerank(query, documents, top_k=3)
        
        print(f"\n重排序结果 (TOP 3):")
        for i, doc in enumerate(reranked, 1):
            score = doc.metadata.get('_rerank_score', 0)
            content = doc.page_content[:50] + "..."
            print(f"  {i}. [score={score:.4f}] {content}")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_manager():
    """测试 GLMRerankerManager"""
    print("\n" + "=" * 60)
    print("测试 GLMRerankerManager")
    print("=" * 60)
    
    # 重置状态
    GLMRerankerManager._instance = None
    GLMRerankerManager._enabled = True
    GLMRerankerManager._init_error = None
    
    # 检查是否启用
    is_enabled = GLMRerankerManager.is_enabled()
    print(f"Reranker 是否启用: {is_enabled}")
    
    if not is_enabled:
        error = GLMRerankerManager.get_error()
        if error:
            print(f"初始化错误: {error}")
        return
    
    # 使用便捷方法
    query = "什么是 RAG"
    documents = [
        Document(page_content="RAG 是检索增强生成的缩写，结合了检索和生成技术。"),
        Document(page_content="向量数据库用于存储和检索高维向量数据。"),
        Document(page_content="大语言模型可以理解和生成自然语言文本。"),
    ]
    
    print(f"\n查询: {query}")
    print(f"候选文档数: {len(documents)}")
    
    try:
        reranked = GLMRerankerManager.rerank(query, documents, top_k=2)
        print(f"重排序结果 (TOP 2):")
        for i, doc in enumerate(reranked, 1):
            score = doc.metadata.get('_rerank_score', 0)
            content = doc.page_content[:50] + "..."
            print(f"  {i}. [score={score:.4f}] {content}")
    except Exception as e:
        print(f"❌ Rerank 失败: {e}")


def test_hybrid_retriever():
    """测试 HybridRetriever 的 rerank 集成"""
    print("\n" + "=" * 60)
    print("测试 HybridRetriever Rerank 集成")
    print("=" * 60)
    
    from app.rag.core.hybrid_retriever import HybridRetriever
    
    # 创建 mock vectorstore_manager
    class MockVectorStore:
        def __init__(self):
            self.docs = [
                Document(page_content="RAG 系统可以使用向量检索和关键词检索。"),
                Document(page_content="智谱 AI 提供了 GLM 系列大语言模型。"),
                Document(page_content="Embedding 用于将文本转换为向量表示。"),
            ]
    
    class MockVectorStoreManager:
        def __init__(self):
            self.vectorstore = MockVectorStore()
        
        def get_retriever(self, **kwargs):
            class MockRetriever:
                def invoke(self, query):
                    return [
                        Document(page_content="RAG 系统可以使用向量检索和关键词检索。", metadata={"source": "doc1"}),
                        Document(page_content="Embedding 用于将文本转换为向量表示。", metadata={"source": "doc2"}),
                    ]
            return MockRetriever()
    
    mock_vs = MockVectorStoreManager()
    
    # 创建 HybridRetriever
    retriever = HybridRetriever(
        vectorstore_manager=mock_vs,
        k=2,
        keyword_k=3,
        use_reranker=True,
        reranker_top_k=5,
        reranker_final_k=2
    )
    
    print(f"配置:")
    print(f"  use_reranker: {retriever.use_reranker}")
    print(f"  reranker_top_k: {retriever.reranker_top_k}")
    print(f"  reranker_final_k: {retriever.reranker_final_k}")
    print(f"✅ HybridRetriever 初始化成功")


if __name__ == "__main__":
    print("GLM-Reranker 集成测试\n")
    
    # 测试 1: 基本功能
    success = test_glm_reranker_basic()
    
    # 测试 2: Manager
    if success:
        test_manager()
    
    # 测试 3: HybridRetriever 集成
    test_hybrid_retriever()
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)
