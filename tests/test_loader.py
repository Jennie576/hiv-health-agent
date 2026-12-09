from app.rag.loader import load_documents


documents = load_documents(
    "data/hiv_knowledge"
)

print("文档数量：", len(documents))

for doc in documents:
    print("文件：", doc.metadata["source"])
    print(doc.page_content[:100])
    print("-" * 50)