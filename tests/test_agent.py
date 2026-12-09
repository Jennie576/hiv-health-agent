from langchain_core.messages import HumanMessage

from app.agent.graph import agent_graph


questions = [
    "HIV主要有哪些传播途径？",
    "昨天发生了无保护性行为，现在过去24小时了，有感染风险吗？",
    "和HIV感染者一起吃饭会感染吗？",
    "今天天气怎么样？"
]


for index, question in enumerate(
    questions,
    start=1
):

    print(
        "\n" + "=" * 70
    )

    print("用户问题：")
    print(question)

    # 每个问题使用不同 thread_id
    # 避免不同测试用例之间共享 Memory
    config = {
        "configurable": {
            "thread_id": f"test_agent_{index}"
        }
    }

    result = agent_graph.invoke(
        {
            "user_query": question,

            "messages": [
                HumanMessage(
                    content=question
                )
            ]
        },
        config=config
    )

    print(
        "\n意图：",
        result.get("intent")
    )

    print(
        "\n风险参数：",
        result.get("risk_params")
    )

    print(
        "\n风险评估：",
        result.get("risk_result")
    )

    print("\n最终回答：")
    print(
        result.get("final_answer")
    )