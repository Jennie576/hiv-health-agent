from langchain_openai import ChatOpenAI

from app.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    MODEL_NAME
)

from app.rag.retriever import get_retriever
from app.rag.reranker import RerankUnavailable
from app.rag.splitter import passage_text


def ask_rag(question: str):
    """
    基于知识库进行 RAG 问答。
    """

    # 1. 构建 Retriever
    retriever = get_retriever()

    # 2. 检索相关文档
    try:
        documents = retriever.invoke(question)
    except RerankUnavailable:
        return {"answer": "知识检索服务暂时不可用，请稍后重试。", "sources": []}
    if not documents:
        return {"answer": "当前知识库未提供足以回答该问题的信息。", "sources": []}

    # 3. 拼接上下文
    context = "\n\n".join(
        passage_text(doc)
        for doc in documents
    )

    # 4. 初始化 DeepSeek
    llm = ChatOpenAI(
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        model=MODEL_NAME,
        temperature=0
    )

    # 5. 构建 Prompt
    prompt = f"""
你是一个 HIV 健康知识咨询助手。

请严格根据下面提供的知识库内容回答用户问题。

要求：
1. 不要编造知识库中没有的信息。
2. 如果知识库信息不足，请明确说明。
3. 回答尽量简洁清晰。
4. 不进行医学诊断，只提供健康知识和就医建议。

知识库内容：
{context}

用户问题：
{question}
"""

    # 6. 调用模型
    response = llm.invoke(prompt)

    # 7. 返回答案和来源
    sources = list(dict.fromkeys(
        doc.metadata.get("source")
        for doc in documents
    ))

    return {
        "answer": response.content,
        "sources": sources
    }
