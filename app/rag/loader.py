from pathlib import Path

from langchain_core.documents import Document


def load_documents(data_dir: str):
    """
    加载指定目录中的所有 txt 文档
    """

    documents = []

    data_path = Path(data_dir)

    for file_path in data_path.glob("*.txt"):

        text = file_path.read_text(
            encoding="utf-8"
        )

        document = Document(
            page_content=text,
            metadata={
                "source": file_path.name
            }
        )

        documents.append(document)

    return documents