import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from app.rag.reranker import RerankUnavailable, rerank
from app.rag.splitter import passage_text, split_documents


def reply(content):
    return SimpleNamespace(content=content)


def test_chunks_preserve_offsets_and_question():
    text = "# 检测\n问：在哪里查询？\n\n答：" + "查阅服务名录。" * 16 + "\n\n# 其他\n另一段。"
    docs = split_documents([Document(page_content=text, metadata={"source": "guide"})], 32)
    assert len(docs) > 2
    for doc in docs:
        meta = doc.metadata
        assert meta["source"] == "guide"
        assert text[meta["start_index"]:meta["end_index"]] == doc.page_content
        assert len(doc.page_content) <= 32
    assert all("问：在哪里查询？" in passage_text(doc) for doc in docs[:-1])
    assert passage_text(docs[-1]) == "其他\n另一段。"


def test_reorder_filter_and_abstain():
    docs = [Document(page_content=str(i)) for i in range(4)]
    model = Mock()
    model.invoke.side_effect = [reply('{"ids":[2,2,0]}'), reply('{"ids":[]}'), reply('{"ids":[5]}')]
    assert rerank(model, "问题", docs, 3) == [docs[2], docs[0]]
    assert rerank(model, "问题", docs, 3) == []
    with pytest.raises(RerankUnavailable):
        rerank(model, "问题", docs, 3)


def test_chat_followup_and_clarification(monkeypatch):
    # Configuration is validated during import. All provider calls below use fakes.
    monkeypatch.setenv("LLM_API_KEY", "offline")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "offline")
    from app.agent import nodes, planner
    from app.agent.graph import build_graph
    from app.rag.retriever import SimpleRetriever

    model = Mock()
    standalone = "不同 HIV 检测方法的窗口期一样吗？"
    plans = [
        {"retrieval_query": "HIV 检测窗口期是什么？"},
        {"retrieval_query": standalone},
        {"clarification": "你指的是检测还是咨询？"},
    ]
    model.invoke.side_effect = [reply(json.dumps({"intent": "knowledge_query", **p})) for p in plans]
    monkeypatch.setattr(planner, "llm", model)
    answer_model = Mock()
    answer_model.invoke.return_value = reply("测试答复")
    monkeypatch.setattr(nodes, "llm", answer_model)
    embedding = Mock()
    embedding.embed_query.return_value = [1, 0]
    ranker = Mock()
    ranker.invoke.side_effect = [reply('{"ids":[1]}'), reply('{"ids":[]}')]
    docs = [Document(page_content="无关片段"), Document(page_content="测试依据")]
    retriever = SimpleRetriever(docs, [[1, 0], [0, 1]], embedding, ranker)
    monkeypatch.setattr(nodes, "get_retriever", lambda: retriever)
    graph = build_graph()

    def ask(question):
        return graph.invoke({"user_query": question, "messages": [HumanMessage(content=question)]},
                            config={"configurable": {"thread_id": "rag-pipeline-offline"}})

    assert ask("HIV 检测窗口期是什么？")["rag_context"] == "测试依据"
    state = ask("那不同方法一样吗？")
    embedding.embed_query.assert_called_with(standalone)
    assert "HIV 检测窗口期是什么" in model.invoke.call_args.args[0]
    assert state["rag_documents"] == [] and "未提供" in state["final_answer"]
    assert ask("那什么时候？")["final_answer"] == "你指的是检测还是咨询？"
    assert embedding.embed_query.call_count == 2
    assert answer_model.invoke.call_count == 1


def test_bad_plan_uses_original_question(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "offline")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "offline")
    from app.agent import planner

    model = Mock()
    model.invoke.return_value = reply("invalid json")
    monkeypatch.setattr(planner, "llm", model)
    plan = planner.plan_task("换个话题，PEP 是什么？")
    assert plan["retrieval_query"] == "换个话题，PEP 是什么？"
    assert plan["intent"] == "knowledge_query" and not plan["clarification"]


def test_rank_failure_preserves_risk_path(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "offline")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "offline")
    from app.agent import nodes

    retriever = Mock()
    retriever.invoke.side_effect = RerankUnavailable()
    monkeypatch.setattr(nodes, "get_retriever", lambda: retriever)
    state = {"intent": "risk_assessment", "user_query": "现在呢？",
             "risk_result": {"action": "测试用行动建议"}}
    state.update(nodes.rag_node(state))
    assert state["rag_unavailable"] and not state["rag_documents"]
    model = Mock()
    model.invoke.return_value = reply("测试用行动建议")
    monkeypatch.setattr(nodes, "llm", model)
    assert nodes.answer_node(state)["final_answer"] == "测试用行动建议"
    assert "测试用行动建议" in model.invoke.call_args.args[0]
    state["intent"] = "knowledge_query"
    assert "暂时不可用" in nodes.answer_node(state)["final_answer"]
