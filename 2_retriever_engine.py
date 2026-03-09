# 文件名：2_retriever_engine.py
import jieba
import numpy as np
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

class MedicalRetriever:
    def __init__(self):
        print("🚀 [模块 2] 正在初始化混合检索引擎 (Vector + BM25 + Reranker)...")
        # 1. 模拟数据源 (实际项目中这里应该是读取本地 PDF/TXT 文件)
        self.documents = [
            Document(page_content="布洛芬属于非甾体抗炎药，常用于缓解轻至中度疼痛，也用于普通感冒引起的发热。"),
            Document(page_content="阿莫西林是一种最常用的半合成青霉素类广谱β-内酰胺类抗生素。"),
            Document(page_content="缺乏维生素C会导致坏血病，表现为毛细血管脆性增加、牙龈出血等。"),
            Document(page_content="泛酸（维生素B5）在体内主要构成辅酶A（HS-CoA），参与糖、脂类及蛋白质的代谢。")
        ]
        
        # 2. 初始化模型
        self.embeddings = HuggingFaceEmbeddings(model_name="shibing624/text2vec-base-chinese")
        self.cross_encoder = CrossEncoder('BAAI/bge-reranker-base', max_length=512)
        
        # 3. 构建 Chroma 稠密索引
        self.vector_db = Chroma.from_documents(self.documents, self.embeddings)
        
        # 4. 构建 BM25 稀疏索引
        tokenized_corpus = [list(jieba.cut(doc.page_content)) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, top_k: int = 1) -> list:
        """多路召回与精排核心逻辑"""
        # 第一路：BM25
        tokenized_query = list(jieba.cut(query))
        bm25_docs = [self.documents[i].page_content for i in np.argsort(self.bm25.get_scores(tokenized_query))[::-1][:5]]
        
        # 第二路：Chroma
        vector_docs = [doc.page_content for doc in self.vector_db.similarity_search(query, k=5)]
        
        # 去重合并
        unique_candidates = list(set(bm25_docs + vector_docs))
        if not unique_candidates:
            return []
            
        # Reranker 精排
        cross_inp = [[query, doc] for doc in unique_candidates]
        best_docs = [unique_candidates[i] for i in np.argsort(self.cross_encoder.predict(cross_inp))[::-1]]
        
        return best_docs[:top_k]

# 测试代码（如果在当前文件直接运行）
if __name__ == "__main__":
    retriever = MedicalRetriever()
    print("测试检索结果:", retriever.search("发烧吃什么药？", top_k=1))