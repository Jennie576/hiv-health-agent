from langchain_openai import OpenAIEmbeddings

from app.config import (
    SILICONFLOW_API_KEY,
    EMBEDDING_BASE_URL,
    EMBEDDING_MODEL
)


def get_embedding_model():
    """
    创建远程 Embedding 模型。

    当前使用 SiliconFlow 提供的 BAAI/bge-m3。
    """

    embeddings = OpenAIEmbeddings(
        api_key=SILICONFLOW_API_KEY,
        base_url=EMBEDDING_BASE_URL,
        model=EMBEDDING_MODEL,
        # The provider tokenizes our short passages with its own tokenizer.
        check_embedding_ctx_length=False,
        chunk_size=16,
    )

    return embeddings
