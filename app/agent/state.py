from typing import (
    TypedDict,
    List,
    Dict,
    Any,
    Annotated
)

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):

    user_query: str

    # 对话历史
    messages: Annotated[
        List[AnyMessage],
        add_messages
    ]

    # Planner
    intent: str
    need_rag: bool
    need_risk_tool: bool

    # RAG
    retrieval_query: str
    clarification: str
    rag_documents: List[Any]
    rag_context: str
    rag_unavailable: bool

    # 风险评估结构化参数
    risk_params: Dict[str, Any]

    # 风险评估结果
    risk_result: Dict[str, Any]

    final_answer: str
