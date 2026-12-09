import json

from langchain_openai import ChatOpenAI

from app.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    MODEL_NAME
)


llm = ChatOpenAI(
    api_key=LLM_API_KEY,
    base_url=LLM_BASE_URL,
    model=MODEL_NAME,
    temperature=0
)


def plan_task(
    user_query: str,
    conversation_history: str = ""
) -> dict:
    """
    根据当前问题和历史对话判断任务类型。
    """

    prompt = f"""
你是 HIV 健康咨询 Agent 的任务规划器。

请结合历史对话和当前用户问题，
判断当前任务属于以下哪一种：

1. knowledge_query
普通 HIV 知识咨询，例如：
- HIV传播途径
- HIV检测
- PEP
- HIV基础知识

2. risk_assessment
用户描述了具体暴露行为，
或者正在继续讨论之前的具体暴露情况，
需要进行风险分层。

例如：
- 昨天发生了无保护性行为，有风险吗？
- 我和别人共用了针具
- 现在已经过去50小时了
  （如果历史对话中正在讨论某次暴露）

3. general_chat
与 HIV 健康咨询无关的一般对话。

历史对话：
{conversation_history}

当前用户问题：
{user_query}

同时生成用于知识库检索的 retrieval_query。完整问题或切换话题时照抄当前问题；
明确的追问只从相关历史补回省略的对象，保留否定、疑问和用户最近的修正。
不要添加诊断、假定事实或历史中的无关个人信息。例如上文在问检测窗口期，
“那不同方法一样吗”可补为“HIV 不同检测方法的窗口期一样吗”。
若知识问题的指代有多种合理解释，请在 clarification 中给出一句具体的澄清问题；
其他情况该字段为空字符串。只输出 JSON。

格式：

{{
    "intent": "knowledge_query",
    "need_rag": true,
    "need_risk_tool": false,
    "retrieval_query": "...",
    "clarification": ""
}}
"""

    response = llm.invoke(prompt)

    content = response.content.strip() if isinstance(response.content, str) else ""

    # 去除可能的 Markdown JSON 标记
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
        result = json.loads(content)

    except json.JSONDecodeError:
        result = {}
    if not isinstance(result, dict):
        result = {}
    intent = result.get("intent")
    if intent not in ("risk_assessment", "knowledge_query", "general_chat"):
        result = {}
        intent = "knowledge_query"
    query = result.get("retrieval_query")
    clarify = result.get("clarification")
    return {
        "intent": intent,
        "need_rag": intent != "general_chat",
        "need_risk_tool": intent == "risk_assessment",
        "retrieval_query": query.strip() if isinstance(query, str) and query.strip() else user_query,
        "clarification": clarify.strip() if intent == "knowledge_query" and isinstance(clarify, str) else "",
    }
