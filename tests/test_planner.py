from app.agent.planner import plan_task


questions = [
    "HIV主要通过哪些途径传播？",
    "昨天发生了无保护性行为，现在过去24小时了，有风险吗？",
    "今天天气怎么样？"
]


for question in questions:
    print("\n" + "=" * 50)
    print("用户问题：", question)

    result = plan_task(question)

    print("Planner结果：")
    print(result)