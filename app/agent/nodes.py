from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    HumanMessage,
    AIMessage
)
from app.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    MODEL_NAME
)

from app.agent.planner import plan_task
from app.rag.retriever import get_retriever
from app.rag.reranker import RerankUnavailable
from app.rag.splitter import passage_text
from app.tools.risk_assessment import assess_hiv_risk


llm = ChatOpenAI(
    api_key=LLM_API_KEY,
    base_url=LLM_BASE_URL,
    model=MODEL_NAME,
    temperature=0
)


def planner_node(state):
    """
    任务规划节点。
    """

    user_query = state["user_query"]

    history = get_conversation_history(
        state
    )

    plan = plan_task(
        user_query=user_query,
        conversation_history=history
    )

    return plan


def clarify_node(state):
    question = state["clarification"]
    return {"final_answer": question, "messages": [AIMessage(content=question)]}

def rag_node(state):
    """
    RAG 检索节点。
    """

    user_query = state["user_query"]

    try:
        documents = get_retriever().invoke(state.get("retrieval_query") or user_query)
    except RerankUnavailable:
        return {"rag_documents": [], "rag_context": "", "rag_unavailable": True}

    context = "\n\n".join(
        passage_text(doc)
        for doc in documents
    )

    return {
        "rag_documents": documents,
        "rag_context": context,
        "rag_unavailable": False,
    }

def get_conversation_history(state):
    """
    将历史 messages 转换成文本，
    给 Planner / Risk Tool 使用。
    """

    messages = state.get(
        "messages",
        []
    )

    history = []

    if messages and isinstance(messages[-1], HumanMessage) and messages[-1].content == state.get("user_query"):
        messages = messages[:-1]
    for message in messages:

        if isinstance(message, HumanMessage):
            role = "用户"

        elif isinstance(message, AIMessage):
            role = "助手"

        else:
            role = "其他"

        history.append(
            f"{role}：{message.content}"
        )

    return "\n".join(history)

def risk_node(state):
    """
    风险评估节点。

    从当前问题中提取新的风险参数，
    再和历史保存的 risk_params 合并。
    """

    import json

    user_query = state["user_query"]

    # =========================
    # 1. 获取上一轮已经保存的结构化参数
    # =========================

    previous_params = state.get(
        "risk_params",
        {}
    )

    # =========================
    # 2. 只提取当前这一轮新增/修改的信息
    # =========================

    extraction_prompt = f"""
你负责从用户当前这一句话中，
提取 HIV 暴露风险评估相关参数。

注意：
只根据“当前用户输入”提取。
没有明确提到的字段必须返回 null，
不要自行猜测。

字段定义：

exposure_type：
- sexual_exposure
- vaginal_sex
- anal_sex
- shared_needle
- blood_exposure
- handshake
- hug
- shared_meal
- mosquito_bite
- unknown
- null

condom_used：
true / false / null

partner_status：
positive / negative / unknown / null

hours_since_exposure：
整数小时 / null

例如：

用户：
现在已经过去50小时了。

应该输出：

{{
    "exposure_type": null,
    "condom_used": null,
    "partner_status": null,
    "hours_since_exposure": 50
}}

当前用户输入：
{user_query}

只输出 JSON。
"""

    response = llm.invoke(
        extraction_prompt
    )

    content = response.content.strip()

    content = content.replace(
        "```json",
        ""
    )

    content = content.replace(
        "```",
        ""
    )

    content = content.strip()

    try:

        new_params = json.loads(
            content
        )

    except json.JSONDecodeError:

        new_params = {
            "exposure_type": None,
            "condom_used": None,
            "partner_status": None,
            "hours_since_exposure": None
        }

    # =========================
    # 3. 初始化参数
    # =========================

    merged_params = {
        "exposure_type": previous_params.get(
            "exposure_type",
            "unknown"
        ),
        "condom_used": previous_params.get(
            "condom_used"
        ),
        "partner_status": previous_params.get(
            "partner_status",
            "unknown"
        ),
        "hours_since_exposure": previous_params.get(
            "hours_since_exposure"
        )
    }

    # =========================
    # 4. 用当前轮的新信息覆盖旧信息
    # =========================

    for key, value in new_params.items():

        if value is not None:

            merged_params[key] = value

    # =========================
    # 5. 调用风险评估工具
    # =========================

    risk_result = assess_hiv_risk(
        exposure_type=merged_params.get(
            "exposure_type",
            "unknown"
        ),

        condom_used=merged_params.get(
            "condom_used"
        ),

        partner_status=merged_params.get(
            "partner_status",
            "unknown"
        ),

        hours_since_exposure=merged_params.get(
            "hours_since_exposure"
        )
    )

    # =========================
    # 6. 同时保存参数和评估结果
    # =========================

    return {
        "risk_params": merged_params,
        "risk_result": risk_result
    }


def answer_node(state):
    """
    最终回答节点。
    """

    user_query = state["user_query"]

    intent = state.get(
        "intent"
    )

    rag_context = state.get(
        "rag_context",
        ""
    )

    risk_result = state.get("risk_result", {}) if intent == "risk_assessment" else {}
    if not rag_context and not risk_result:
        answer = "当前知识库未提供足以回答该问题的信息。"
        if state.get("rag_unavailable"):
            answer = "知识检索服务暂时不可用，请稍后重试。"
        return {"final_answer": answer, "messages": [AIMessage(content=answer)]}

    prompt = f"""
你是 HIV 健康咨询 Agent。

请根据以下信息回答用户。

用户问题：
{user_query}

任务类型：
{intent}

本轮检索问题（仅用于理解指代）：
{state.get("retrieval_query", user_query)}

知识库内容：
{rag_context}

风险评估工具结果：
{risk_result}

严格遵守以下规则：

1. 医学事实只能来自“知识库内容”或“风险评估工具结果”。
2. 不允许使用你自身记忆补充知识库中没有的具体医学事实。
3. 如果知识库中没有某项信息，请明确说明“当前知识库未提供该信息”。
4. 不提供具体感染概率。
5. 不进行医学诊断。
6. 风险评估工具认为需要专业评估时，应建议咨询专业医疗机构。
7. 不要自行补充具体检测时间、药物名称、剂量、疗程等知识库没有提供的信息。
8. 回答简洁、清晰。
"""

    response = llm.invoke(
        prompt
    )

    return {
    "final_answer": response.content,

    "messages": [
        AIMessage(
            content=response.content
        )
    ]
}


def general_chat_node(state):
    """
    普通聊天节点。
    """

    user_query = state["user_query"]

    prompt = f"""
用户当前问题不属于 HIV 健康咨询范围。

请简洁回复用户，同时说明你主要负责 HIV 健康知识咨询。

用户问题：
{user_query}
"""

    response = llm.invoke(
        prompt
    )

    return {
    "final_answer": response.content,

    "messages": [
        AIMessage(
            content=response.content
        )
    ]
}
