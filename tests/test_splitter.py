from app.rag.loader import load_documents
from app.rag.splitter import split_documents


documents = load_documents(
    "data/hiv_knowledge"
)

chunks = split_documents(documents)

print("原始文档数量：", len(documents))
print("切分后的chunk数量：", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i + 1}")
    print("来源：", chunk.metadata["source"])
    print(chunk.page_content)