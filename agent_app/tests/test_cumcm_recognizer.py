from agent_app.domain.contracts import SubproblemType
from agent_app.workflow_packs.cumcm.recognizer import recognize_subproblems
from agent_app.workflow_packs.cumcm.taxonomy import classify_subproblem


def test_recognizer_detects_four_b_problem_subproblems():
    text = """
    B 题 生产过程中的决策问题
    问题1：供应商声称次品率不会超过标称值，请设计抽样检测方案。
    问题2：已知两种零配件和成品次品率，请作出检测和拆解决策。
    问题3：对 m 道工序、n 个零配件，重复问题2，给出多工序决策方案。
    问题4：假设次品率均通过抽样检测得到，请重新完成问题2和问题3。
    """

    subproblems = recognize_subproblems(text)

    assert [item.subproblem_id for item in subproblems] == ["q1", "q2", "q3", "q4"]
    assert subproblems[0].primary_type == SubproblemType.SAMPLING_TEST
    assert subproblems[1].primary_type == SubproblemType.OPTIMIZATION
    assert subproblems[3].primary_type == SubproblemType.STATISTICS
    assert subproblems[3].dependencies == ["q2", "q3"]


def test_recognizer_handles_non_four_question_problem():
    text = "问题1：建立预测模型。问题2：对预测结果进行综合评价。"

    subproblems = recognize_subproblems(text)

    assert [item.subproblem_id for item in subproblems] == ["q1", "q2"]
    assert subproblems[0].primary_type == SubproblemType.PREDICTION
    assert subproblems[1].primary_type == SubproblemType.EVALUATION


def test_recognizer_handles_pdf_extracted_question_headings_without_colons():
    text = """
    请建立数学模型，解决以下问题：
    问题1  供应商声称次品率不会超过标称值，请设计抽样检测方案。
    问题2  已知两种零配件和成品次品率，请作出检测和拆解决策。
    问题3  对 m 道工序、n 个零配件，已知零配件、半成品和成品的次品率，重复问题
    2，给出生产过程的决策方案。
    问题4  假设问题2 和问题3 中零配件、半成品和成品的次品率均是通过抽样检测方法得到的。
    """

    subproblems = recognize_subproblems(text)

    assert [item.subproblem_id for item in subproblems] == ["q1", "q2", "q3", "q4"]
    assert subproblems[2].dependencies == ["q2"]
    assert subproblems[3].dependencies == ["q2", "q3"]


def test_classifier_prioritizes_sampling_over_generic_statistics():
    assert classify_subproblem("在95%的信度下认定次品率超过标称值").primary == SubproblemType.SAMPLING_TEST


def test_recognizer_handles_chinese_question_numbers():
    text = "问题一：建立预测模型。问题二：进行路径网络优化。"

    subproblems = recognize_subproblems(text)

    assert [item.subproblem_id for item in subproblems] == ["q1", "q2"]
    assert subproblems[0].primary_type == SubproblemType.PREDICTION
    assert subproblems[1].primary_type == SubproblemType.GRAPH_NETWORK


def test_recognizer_handles_live_agent_bold_markdown_question_headings():
    text = """
    # Multi-region resource planning problem

    **问题 1：** Audit sensor observations across all regions and weeks.

    **问题 2：** Estimate regional demand with uncertainty bounds.

    **问题 3：** Allocate constrained resources using 问题 1 and 问题 2.

    **问题 4：** Stress-test the allocation produced by 问题 3.

    **问题 5：** Produce bounded recommendations from 问题 1-4.
    """

    subproblems = recognize_subproblems(text)

    assert [item.subproblem_id for item in subproblems] == [
        "q1",
        "q2",
        "q3",
        "q4",
        "q5",
    ]
    assert [item.dependencies for item in subproblems] == [
        [],
        [],
        ["q1", "q2"],
        ["q3"],
        ["q1", "q2", "q3", "q4"],
    ]


def test_recognizer_honors_explicit_none_dependency_despite_cross_reference():
    text = """
    **问题 1：** Audit sensor observations. Dependencies: None.

    **问题 2：** Estimate demand as a branch parallel to 问题 1.
    Dependencies: None (runs independently of 问题 1).

    **问题 3：** Allocate resources.
    Dependencies: 问题 1, 问题 2.
    """

    subproblems = recognize_subproblems(text)

    assert [item.dependencies for item in subproblems] == [
        [],
        [],
        ["q1", "q2"],
    ]


def test_recognizer_distinguishes_upstream_dependencies_from_downstream_edges():
    text = """
    问题 1：Audit observations. This problem has no upstream dependencies.
    It feeds into 问题 3.

    问题 2：Estimate demand. This problem has no upstream dependencies
    (independent of 问题 1). It feeds into 问题 3 and 问题 4.

    问题 3：Allocate resources. Depends on: 问题 1 and 问题 2.
    Feeds into 问题 4 and 问题 5.

    问题 4：Stress-test allocations. Depends on: 问题 3.
    Feeds into 问题 5.

    问题 5：Produce recommendations. Depends on: 问题 3 and 问题 4
    (transitively on 问题 1 and 问题 2).
    """

    subproblems = recognize_subproblems(text)

    assert [item.dependencies for item in subproblems] == [
        [],
        [],
        ["q1", "q2"],
        ["q3"],
        ["q3", "q4"],
    ]


def test_recognizer_does_not_treat_feeds_into_as_an_upstream_dependency():
    text = """
    问题 1：Audit observations. It feeds into 问题 2.
    问题 2：Allocate resources. Depends on: 问题 1.
    """

    subproblems = recognize_subproblems(text)

    assert [item.dependencies for item in subproblems] == [[], ["q1"]]


def test_recognizer_selects_current_goal_from_trailing_dependency_table():
    text = """
    问题 1：Audit observations. This is the first independent branch.
    问题 2：Estimate demand. This is the second independent branch.
    问题 3：Allocate resources using upstream evidence.
    问题 4：Stress-test the allocation.
    问题 5：Produce bounded recommendations.

    Dependencies:
    - 问题 3 depends on 问题 1 and 问题 2.
    - 问题 4 depends on 问题 3.
    - 问题 5 depends on 问题 4 (and transitively on 问题 1-3).
    """

    subproblems = recognize_subproblems(text)

    assert [item.dependencies for item in subproblems] == [
        [],
        [],
        ["q1", "q2"],
        ["q3"],
        ["q4"],
    ]


def test_recognizer_handles_markdown_list_heading_and_strong_variants():
    text = """
    - **问题 1：** Audit observations.
    ### **问题 2：** Estimate demand from 问题 1.
    * __问题 3：__ Allocate resources using 问题 2.
    """

    subproblems = recognize_subproblems(text)

    assert [item.subproblem_id for item in subproblems] == ["q1", "q2", "q3"]
    assert [item.dependencies for item in subproblems] == [
        [],
        ["q1"],
        ["q2"],
    ]


def test_recognizer_handles_markdown_english_goals_and_dependencies():
    text = """
    ## Goal 1 - Sensor Quality Audit
    Audit observations and flag unreliable records.
    Dependencies: none.

    ## Goal 2 - Demand Estimation
    Estimate regional demand with uncertainty.
    Dependencies: none.

    ## Goal 3 - Constrained Allocation
    Allocate capacity using Goal 1 and Goal 2.
    Dependencies: Goal 1 AND Goal 2.

    ## Goal 4 - Stress Test
    Stress-test the allocation from Goal 3.
    Dependencies: Goal 3.

    ## Goal 5 - Policy Synthesis
    Produce bounded recommendations from Goals 1-4.
    Dependencies: Goals 1-4.
    """

    subproblems = recognize_subproblems(text)

    assert [item.subproblem_id for item in subproblems] == [
        "q1",
        "q2",
        "q3",
        "q4",
        "q5",
    ]
    assert subproblems[0].dependencies == []
    assert subproblems[1].dependencies == []
    assert subproblems[2].dependencies == ["q1", "q2"]
    assert subproblems[3].dependencies == ["q3"]
    assert subproblems[4].dependencies == ["q1", "q2", "q3", "q4"]


def test_recognizer_handles_agent_normalized_bare_subproblem_list():
    text = """
    The requested outcomes are composite.

    Subproblem decomposition:
    1. Audit observations. Dependencies: none.
    2. Estimate demand. Dependencies: Subproblem 1.
    3. Analyze capacity and cost. Dependencies: none.
    4. Allocate resources. Dependencies: Subproblems 2 and 3.
    5. Stress-test the allocation. Dependencies: Subproblem 4.
    6. Produce bounded policy recommendations. Dependencies: Subproblems 4 and 5.
    """

    subproblems = recognize_subproblems(text)

    assert [item.subproblem_id for item in subproblems] == [
        "q1",
        "q2",
        "q3",
        "q4",
        "q5",
        "q6",
    ]
    assert [item.dependencies for item in subproblems] == [
        [],
        ["q1"],
        [],
        ["q2", "q3"],
        ["q4"],
        ["q4", "q5"],
    ]


def test_recognizer_falls_back_to_single_analysis_problem():
    subproblems = recognize_subproblems("分析影响因素并给出建议。")

    assert [item.subproblem_id for item in subproblems] == ["q1"]
    assert subproblems[0].primary_type == SubproblemType.ANALYSIS
    assert subproblems[0].expected_outputs == ["results/q1_result.csv"]
