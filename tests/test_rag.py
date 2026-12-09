from app.rag.chain import ask_rag


question = "HIV感染后第5天一定会发烧吗？"

result = ask_rag(question)

print("用户问题：")
print(question)

print("\n模型回答：")
print(result["answer"])

print("\n参考来源：")
for source in result["sources"]:
    print("-", source)