import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents, chunk_size=300):
    """按标题、问答和自然段切分，保留相对于原文的字符区间。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=min(40, chunk_size // 6),
        separators=["\n", "。", "！", "？", "；", "，", " ", ""],
        keep_separator="end",
        add_start_index=True,
    )
    chunks = []
    for document in documents:
        text = document.page_content
        heading = ""
        start = None
        end = 0
        in_qa = False
        question_title = ""

        def flush():
            if start is None:
                return
            for part in splitter.create_documents([text[start:end]]):
                offset = start + part.metadata["start_index"]
                chunks.append(Document(page_content=part.page_content, metadata={
                    **document.metadata, "heading": heading, "question": question_title,
                    "start_index": offset,
                    "end_index": offset + len(part.page_content),
                }))

        for line in re.finditer(r"[^\r\n]+", text):
            value = line.group().strip()
            if not value:
                continue
            title = re.fullmatch(r"#{1,6}\s+(.+)", value)
            question = value.startswith(("问：", "问:", "Q:", "Q：")) or value.endswith(("？", "?"))
            blank_line = start is not None and text[end:line.start()].count("\n") > 1
            if title or question or (blank_line and not in_qa):
                flush()
                start = None
            if title:
                heading = title[1]
                in_qa = False
                continue
            if start is None:
                start = line.start()
                in_qa = question
                question_title = value if question else ""
            end = line.end()
        flush()
    return chunks


def passage_text(document):
    heading = document.metadata.get("heading")
    question = document.metadata.get("question")
    prefix = [heading] if heading else []
    if question and not document.page_content.startswith(question):
        prefix.append(question)
    return "\n".join([*prefix, document.page_content])
