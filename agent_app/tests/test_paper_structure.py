"""check_paper_structure 工具单测：MCM/ICM 章节完整性检查。"""
from __future__ import annotations

from agent_app.tools import check_paper_structure

COMPLETE = r"""
\documentclass{article}
\begin{document}
\begin{abstract} 本文建立了预测模型。 \end{abstract}
\section{问题重述} 背景描述。
\section{假设} 假设条件。
\section{模型建立} 模型公式。
\section{求解与结果} 实验结果。
\section{敏感性分析} 稳健性。
\begin{thebibliography}{9}
\bibitem{a} 参考文献一。
\bibitem{b} 参考文献二。
\end{thebibliography}
\end{document}
"""


def test_complete_paper():
    out = check_paper_structure.func(COMPLETE)
    assert "缺失章节: 无" in out
    assert "结构完整" in out
    assert "参考文献条目: 2" in out
    assert "摘要: 有" in out


def test_incomplete_paper():
    out = check_paper_structure.func(r"\section{模型} 只有模型。")
    assert "缺失章节" in out
    assert "建议补全" in out
    assert "摘要: 缺失" in out


def test_empty_paper():
    out = check_paper_structure.func("")
    assert "建议补全" in out
    assert "参考文献条目: 0" in out