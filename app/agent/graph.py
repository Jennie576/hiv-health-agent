from langgraph.graph import (
    StateGraph,
    START,
    END
)

from app.agent.state import AgentState
from langgraph.checkpoint.memory import InMemorySaver
from app.agent.nodes import (
    planner_node,
    clarify_node,
    rag_node,
    risk_node,
    answer_node,
    general_chat_node
)

memory = InMemorySaver()

def route_after_planner(state):
    """
    Planner 后的条件路由。
    """

    intent = state.get(
        "intent"
    )

    if intent == "risk_assessment":
        return "risk"

    if intent == "knowledge_query":
        if state.get("clarification"):
            return "clarify"
        return "rag"

    return "general_chat"


def build_graph():

    graph = StateGraph(
        AgentState
    )
    graph.add_node("clarify", clarify_node)
    graph.add_edge("clarify", END)

    # =========================
    # 添加节点
    # =========================

    graph.add_node(
        "planner",
        planner_node
    )

    graph.add_node(
        "rag",
        rag_node
    )

    graph.add_node(
        "risk",
        risk_node
    )

    graph.add_node(
        "answer",
        answer_node
    )

    graph.add_node(
        "general_chat",
        general_chat_node
    )

    # =========================
    # START → Planner
    # =========================

    graph.add_edge(
        START,
        "planner"
    )

    # =========================
    # Planner 条件路由
    # =========================

    graph.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "rag": "rag",
            "risk": "risk",
            "clarify": "clarify",
            "general_chat": "general_chat"
        }
    )

    # =========================
    # Knowledge
    # =========================

    graph.add_edge(
        "rag",
        "answer"
    )

    # =========================
    # Risk
    # =========================

    graph.add_edge(
        "risk",
        "rag"
    )

    # =========================
    # Answer
    # =========================

    graph.add_edge(
        "answer",
        END
    )

    # =========================
    # General Chat
    # =========================

    graph.add_edge(
        "general_chat",
        END
    )

    return graph.compile(
    checkpointer=memory
)


agent_graph = build_graph()
