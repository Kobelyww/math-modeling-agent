"""data_quality 工具单测：缺失值 / 重复行 / 数值异常 profiling。"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_app.config import APP_ROOT
from agent_app.tools import data_quality


@pytest.fixture()
def workspace_csv():
    out = APP_ROOT / "output"
    out.mkdir(exist_ok=True)
    p = out / "_test_dq.csv"
    p.write_text(
        "a,b\n"
        "1,10\n"
        "2,20\n"
        "2,20\n"      # duplicate row
        ",30\n"        # missing a
        "5,10000\n",   # outlier in b
        encoding="utf-8",
    )
    yield p
    p.unlink(missing_ok=True)


def test_data_quality_reports_issues(workspace_csv):
    out = data_quality.func(str(workspace_csv))
    assert "Missing values" in out
    assert "Duplicate rows: 1" in out
    assert "Numeric outliers" in out
    assert "b" in out


def test_data_quality_clean_file():
    out_dir = APP_ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    p = out_dir / "_test_dq_clean.csv"
    p.write_text("x,y\n1,2\n3,4\n5,6\n", encoding="utf-8")
    try:
        out = data_quality.func(str(p))
        assert "Missing values: none" in out
        assert "Duplicate rows: 0" in out
    finally:
        p.unlink(missing_ok=True)


def test_data_quality_missing_file():
    out = data_quality.func(str(APP_ROOT / "output" / "_nope_.csv"))
    assert "not found" in out.lower()