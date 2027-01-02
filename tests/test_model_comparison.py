import json

import pandas as pd
import pytest

from src.evaluation.evaluate_model import generate_model_comparison


def _metrics(score: float) -> dict[str, float]:
    return {"accuracy": score, "macro_f1": score, "weighted_f1": score}


def _compare(tmp_path, *, transformer: dict) -> tuple[str, str]:
    baseline = {
        "best_model": "logistic_regression",
        "validation": {
            "logistic_regression": _metrics(0.61),
            "linear_svm": _metrics(0.52),
        },
        "test": {"logistic_regression": _metrics(0.41)},
    }
    (tmp_path / "baseline.json").write_text(json.dumps(baseline))
    (tmp_path / "transformer.json").write_text(json.dumps(transformer))
    for name in ("logistic_regression", "wangchanberta"):
        pd.DataFrame(
            {
                "label": ["positive"],
                "predicted_label": ["neutral"],
                "model_name": [name],
            }
        ).to_csv(tmp_path / f"{name}.csv", index=False)
    report_path = tmp_path / "comparison.md"
    best = generate_model_comparison(
        baseline_metrics_path=tmp_path / "baseline.json",
        transformer_metrics_path=tmp_path / "transformer.json",
        baseline_predictions_path=tmp_path / "logistic_regression.csv",
        transformer_predictions_path=tmp_path / "wangchanberta.csv",
        report_path=report_path,
        confusion_matrix_path=tmp_path / "confusion.png",
    )
    return best, report_path.read_text(encoding="utf-8")


def test_comparison_selects_on_validation_even_when_test_disagrees(tmp_path):
    best, report = _compare(
        tmp_path,
        transformer={"validation": _metrics(0.55), "test": _metrics(0.99)},
    )

    assert best == "logistic_regression"
    assert "Best model by validation macro F1: **logistic_regression**" in report
    assert "0.4100" in report
    assert "0.9900" not in report


def test_comparison_rejects_metrics_without_a_validation_score(tmp_path):
    with pytest.raises(ValueError, match="validation"):
        _compare(tmp_path, transformer=_metrics(0.99))
