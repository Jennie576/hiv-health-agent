import chromadb


print("1. chromadb 导入成功")

client = chromadb.PersistentClient(
    path="chroma_test_db"
)

print("2. PersistentClient 创建成功")

collection = client.get_or_create_collection(
    name="test_collection"
)

print("3. Collection 创建成功")

collection.add(
    ids=["1"],
    documents=["这是一个测试文档"],
    embeddings=[
        [0.1, 0.2, 0.3, 0.4]
    ]
)

print("4. 数据写入成功")

result = collection.query(
    query_embeddings=[
        [0.1, 0.2, 0.3, 0.4]
    ],
    n_results=1
)

print("5. 查询成功")
print(result)