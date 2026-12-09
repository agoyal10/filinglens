from filinglens.agents.common import AgentAnswer, verify
from filinglens.schemas import Citation

CITE = [Citation(doc_id="AAPL_FY2024", page=31, table_id="AAPL_FY2024_T015")]
TOOLS = ['[{"line_item": "Net income", "value": 93736.0, "period_year": 2024}]',
         '[{"line_item": "Total net sales", "value": 391035.0}]',
         '{"expression": "93736 / 391035 * 100", "result": 23.971255769943866}']


def test_grounded_answer_passes():
    a = AgentAnswer(answer="23.97%", value=23.97, unit="percent", numbers_used=[93736, 391035], citations=CITE)
    assert verify(a, TOOLS) == []


def test_invented_input_rejected():
    a = AgentAnswer(answer="x", value=23.97, unit="percent", numbers_used=[94000], citations=CITE)
    assert any("94000" in p for p in verify(a, TOOLS))


def test_mental_arithmetic_rejected():
    a = AgentAnswer(answer="x", value=24.5, unit="percent", numbers_used=[93736], citations=CITE)
    assert any("headline value" in p for p in verify(a, TOOLS))


def test_unit_scaling_accepted():
    a = AgentAnswer(answer="x", value=93736e6, unit="USD", numbers_used=[93736], citations=CITE)
    assert verify(a, TOOLS) == []


def test_missing_citations_rejected_but_abstention_passes():
    assert "no citations" in verify(AgentAnswer(answer="x", value=23.97, numbers_used=[]), TOOLS)
    assert verify(AgentAnswer(answer="not in filings", found=False), []) == []


def test_rounded_tool_result_accepted():
    # regression: dev eval R27, 41.7728... rounded to 41.8 was rejected three times
    a = AgentAnswer(answer="41.8%", value=41.8, unit="percent", numbers_used=[93736], citations=CITE)
    assert verify(a, TOOLS + ['{"result": 41.7728806361041}']) == []
