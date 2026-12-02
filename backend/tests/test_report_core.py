from app.services.report_core import build_report, cell

RUN_A = {"id": 1, "module": "evaluation", "name": "run A", "duration_ms": 10.4, "created_at": "2026-01-01T10:00:00",
         "parameters": {"k": 5, "alpha": 0.5}, "result": {"vector": {"hit_rate": 0.6}},
         "metrics": {"vector.hit_rate": 0.6}}
RUN_B = {**RUN_A, "id": 2, "name": "run | B", "parameters": {"k": 5, "alpha": 0.7},
         "result": {"vector": {"hit_rate": 0.8}}, "metrics": {"vector.hit_rate": 0.8}}


def test_cell_cannot_break_a_table():
    assert cell("a|b\nc") == "a\\|b c" and cell(None) == "–"


def test_report_contains_comparison_caveats_and_parameters():
    text = build_report("My  report", "my note", [RUN_B, RUN_A], {"cpu_count": 8}, "2026-01-02T00:00:00+00:00")
    assert text.startswith("# My report\n")
    assert "## Comparison: evaluation" in text and "| vector.hit_rate | 0.6 | 0.8 |" in text
    assert "small sets are noisy" in text.lower() and "- cpu_count: 8" in text
    assert text.index("### Run #1") < text.index("### Run #2")  # oldest first
    assert "| alpha | 0.7 |" in text and "run \\| B" in text and "my note" in text


def test_report_handles_missing_data():
    bare = {"id": 3, "module": "custom", "name": "x", "duration_ms": None, "created_at": None,
            "parameters": None, "result": None, "metrics": {}}
    text = build_report("t", "", [bare], {}, "now")
    assert "**Parameters:** not recorded" in text and "not recorded" in text and "## Comparison" not in text