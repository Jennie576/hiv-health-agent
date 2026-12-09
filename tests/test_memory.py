from langchain_core.messages import HumanMessage

from app.agent.graph import agent_graph


config = {
    "configurable": {
        "thread_id": "test_user_001"
    }
}


# =========================
# 第一轮
# =========================

question_1 = (
    "昨天发生了无保护性行为，"
    "不知道对方的HIV感染状态。"
)

print("=" * 70)
print("第一轮用户：")
print(question_1)


result_1 = agent_graph.invoke(
    {
        "user_query": question_1,

        "messages": [
            HumanMessage(
                content=question_1
            )
        ]
    },
    config=config
)


print("\n第一轮意图：")
print(
    result_1.get("intent")
)

print("\n第一轮回答：")
print(
    result_1.get("final_answer")
)
print("\n第一轮风险参数：")
print(
    result_1.get("risk_params")
)

# =========================
# 第二轮
# =========================

question_2 = "现在已经过去50小时了。"

print("\n" + "=" * 70)

print("第二轮用户：")
print(question_2)


result_2 = agent_graph.invoke(
    {
        "user_query": question_2,

        "messages": [
            HumanMessage(
                content=question_2
            )
        ]
    },
    config=config
)


print("\n第二轮意图：")
print(
    result_2.get("intent")
)

print("\n第二轮风险评估：")
print(
    result_2.get("risk_result")
)

print("\n第二轮回答：")
print(
    result_2.get("final_answer")
)
print("\n第二轮风险参数：")
print(
    result_2.get("risk_params")
)

# =========================
# 查看完整历史
# =========================

print("\n" + "=" * 70)

print("当前对话历史：")

for message in result_2.get(
    "messages",
    []
):
    print(
        type(message).__name__,
        ":",
        message.content
    )