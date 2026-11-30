"""literature_review 工具单测：多源聚合 / 去重 / 按年排序（离线 mock）。"""
from __future__ import annotations

import agent_app.literature as lit
from agent_app.tools import literature_review


def _paper(title, year, source):
    return {
        "source": source, "id": title, "title": title,
        "authors": ["张三", "李四", "王五", "赵六"],
        "year": year, "abstract": "摘要内容。", "pdf_url": "", "page_url": "http://x",
    }


def test_merge_dedup_sort(monkeypatch):
    monkeypatch.setattr(lit, "_search_arxiv_raw", lambda q, max_results=8: [
        _paper("Traffic Flow Optimization", "2020", "arxiv"),
        _paper("Deep Learning Survey", "2023", "arxiv"),
    ])
    monkeypatch.setattr(lit, "_search_s2_raw", lambda q, max_results=8: [
        _paper("Traffic Flow Optimization", "2020", "semantic_scholar"),  # dup
        _paper("Graph Neural Networks", "2024", "semantic_scholar"),
        {"error": "api failed"},  # should be filtered
    ])
    out = literature_review.func("traffic")
    assert "3 篇" in out  # 4 - 1 dup = 3
    assert out.index("Graph Neural Networks") < out.index("Deep Learning Survey")
    assert out.index("Deep Learning Survey") < out.index("Traffic Flow Optimization")
    assert "et al." in out  # >3 authors
    assert "api failed" not in out


def test_no_results(monkeypatch):
    monkeypatch.setattr(lit, "_search_arxiv_raw", lambda q, max_results=8: [])
    monkeypatch.setattr(lit, "_search_s2_raw", lambda q, max_results=8: [{"error": "x"}])
    out = literature_review.func("nothing")
    assert "No papers found" in out