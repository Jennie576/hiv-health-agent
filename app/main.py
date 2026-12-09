from fastapi import FastAPI
from pydantic import BaseModel

from langchain_core.messages import HumanMessage

from app.agent.graph import agent_graph


app = FastAPI(
    title="HIV Health Agent",
    version="0.1.0",
    description="基于 LangGraph、RAG 和风险评估工具的 HIV 健康咨询 Agent"
)


class ChatRequest(BaseModel):
    thread_id: str
    message: str


class ChatResponse(BaseModel):
    thread_id: str
    intent: str | None = None
    answer: str
    risk_result: dict | None = None
    risk_params: dict | None = None


@app.get("/health")
def health():
    return {
        "status": "ok"
    }


@app.post(
    "/chat",
    response_model=ChatResponse
)
def chat(request: ChatRequest):

    config = {
        "configurable": {
            "thread_id": request.thread_id
        }
    }

    result = agent_graph.invoke(
        {
            "user_query": request.message,
            "messages": [
                HumanMessage(
                    content=request.message
                )
            ]
        },
        config=config
    )

    return ChatResponse(
        thread_id=request.thread_id,
        intent=result.get("intent"),
        answer=result.get("final_answer", ""),
        risk_result=result.get("risk_result") if result.get("intent") == "risk_assessment" else None,
        risk_params=result.get("risk_params") if result.get("intent") == "risk_assessment" else None
    )
