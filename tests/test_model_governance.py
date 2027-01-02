import json

from src.evaluation.model_governance import (
    METRICS_PATH,
    build_governance_summary,
    render_report,
)


def test_governance_selects_macro_f1_and_reports_each_class():
    summary = build_governance_summary()

    assert summary.selected_production_model == "logistic_regression"
    assert summary.selection_metric == "macro_f1"
    assert set(summary.per_class_metrics) == {"positive", "negative", "neutral", "question"}
    assert summary.human_review_threshold == 0.7
    assert "WangchanBERTa debug mode is not a benchmark" in summary.wangchanberta_status
    assert summary.low_confidence_review_count >= 0


def test_published_baseline_metrics_were_selected_on_validation():
    payload = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    validation = payload["validation"]
    selected = max(validation, key=lambda name: validation[name]["macro_f1"])
    summary = build_governance_summary()
    report = render_report(summary)

    assert payload["selection"] == {"split": "validation", "metric": "macro_f1"}
    assert payload["best_model"] == selected
    assert set(payload["test"]) == {selected}
    assert summary.macro_f1 == payload["test"][selected]["macro_f1"]
    assert f"validation `macro_f1` ({validation[selected]['macro_f1']:.4f})" in report
    assert f"Test macro F1: {summary.macro_f1:.4f}" in report
