import numpy as np
from functools import lru_cache
from langchain_openai import ChatOpenAI

from app.rag.loader import load_documents
from app.rag.splitter import passage_text, split_documents
from app.rag.reranker import rerank
from app.rag.embedding import get_embedding_model


class SimpleRetriever:

    def __init__(
        self,
        documents,
        vectors,
        embedding_model,
        rank_model=None,
    ):
        self.documents = documents

        self.vectors = np.array(
            vectors,
            dtype=np.float32
        )

        self.embedding_model = embedding_model
        self.rank_model = rank_model


    def retrieve_candidates(
        self,
        question: str,
        k: int = 10
    ):
        if not self.documents or k <= 0:
            return []
        query_vector = self.embedding_model.embed_query(
            question
        )

        query_vector = np.array(
            query_vector,
            dtype=np.float32
        )

        doc_norms = np.linalg.norm(
            self.vectors,
            axis=1
        )

        query_norm = np.linalg.norm(
            query_vector
        )

        scores = (
            self.vectors @ query_vector
        ) / (
            doc_norms * query_norm + 1e-8
        )

        top_indices = np.argsort(
            scores
        )[::-1][:k]

        return [
            self.documents[index]
            for index in top_indices
        ]

    def invoke(self, question: str, k: int = 3):
        if k <= 0:
            return []
        candidates = self.retrieve_candidates(question, max(10, k))
        if self.rank_model is None:
            return candidates[:k]
        return rerank(self.rank_model, question, candidates, k)


def build_retriever():
    from app.config import LLM_API_KEY, LLM_BASE_URL, MODEL_NAME
    print("初始化知识库 Retriever...")

    documents = load_documents(
        "data/hiv_knowledge"
    )

    chunks = split_documents(
        documents
    )

    embedding_model = get_embedding_model()

    texts = [
        passage_text(chunk)
        for chunk in chunks
    ]

    vectors = embedding_model.embed_documents(texts) if texts else []

    print(
        f"Retriever 初始化完成，共 {len(chunks)} 个 chunk"
    )

    return SimpleRetriever(
        documents=chunks,
        vectors=vectors,
        embedding_model=embedding_model,
        rank_model=ChatOpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, model=MODEL_NAME, temperature=0),
    )


@lru_cache(maxsize=1)
def get_retriever():
    return build_retriever()
