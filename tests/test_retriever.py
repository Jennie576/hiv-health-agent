from app.rag.retriever import build_retriever


retriever = build_retriever()


question = "和HIV感染者一起吃饭会感染吗？"

print("\n用户问题：")
print(question)


results = retriever.invoke(
    question
)


print("\n检索结果：")


for index, document in enumerate(
    results,
    start=1
):

    print("\n" + "=" * 50)

    print(
        f"结果 {index}"
    )

    print(
        "来源：",
        document.metadata.get("source")
    )

    print("内容：")

    print(
        document.page_content
    )