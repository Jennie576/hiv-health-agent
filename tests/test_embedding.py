from app.rag.embedding import get_embedding_model


embedding_model = get_embedding_model()

texts = [
    "HIV主要通过性接触传播。",
    "日常共同进餐一般不会传播HIV。",
    "PEP应由专业医疗人员进行评估。"
]

print("1. 开始批量 Embedding")

vectors = embedding_model.embed_documents(texts)

print("2. 批量 Embedding 成功")
print("向量数量：", len(vectors))

for i, vector in enumerate(vectors, start=1):
    print(f"向量 {i} 维度：{len(vector)}")