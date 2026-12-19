"""Tests de contrato para el modelo multitarea Lite."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
JOB_PATH = ROOT / "jobs" / "03_lite_model.py"
SPEC = importlib.util.spec_from_file_location("finplus_lite_model", JOB_PATH)
LITE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LITE)


def _frame(rows: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    target = np.tile([0, 1], rows // 2).astype(float)
    return pd.DataFrame({
        "CLIENT_ID": [f"C{i}" for i in range(rows)],
        "NON_COMPLIANT_CONTRACT": target,
        "has_card": np.tile([True, False], rows // 2),
        "income": rng.normal(3000, 500, rows),
        "target_util_next": np.where(np.arange(rows) % 4 == 0, np.nan, rng.uniform(0, 1, rows)),
        "target_pay_cov_next": np.where(np.arange(rows) % 3 == 0, np.nan, rng.uniform(0, 1, rows)),
    })


def test_feature_contract_excludes_label_and_post_outcome_leakage():
    frame = _frame()

    columns = LITE.feature_columns(frame)

    assert columns == ["has_card", "income"]
    with pytest.raises(ValueError, match="fuga temporal"):
        LITE.feature_columns(frame.assign(BEHAVIORAL_SCORING=0.0))


def test_train_uses_shared_trunk_and_reports_test_against_prevalence():
    frame = _frame()
    columns = LITE.feature_columns(frame)
    LITE._seed_everything(2026)

    model, checkpoint, matrix = LITE.train_model(frame, columns, epochs=1)
    risk, utilization, payment = model(torch.from_numpy(matrix[:5]))

    assert risk.shape == utilization.shape == payment.shape == (5,)
    assert checkpoint["metrics"]["split"]["temporal_validation"] is False
    assert checkpoint["metrics"]["model"]["baseline_pr_auc"] == pytest.approx(0.5)
    assert checkpoint["metrics"]["model"]["rows"] == 12
    assert checkpoint["metrics"]["behavioural_test"]["next_observed_month_utilization"]["rows"] > 0


def test_prepare_matrix_imputes_missing_values_with_training_statistics():
    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [5.0, 5.0, 5.0]})

    matrix, medians, means, scales = LITE.prepare_matrix(frame, ["a", "b"])

    assert matrix[1, 0] == pytest.approx(0.0)
    assert medians.tolist() == [2.0, 5.0]
    assert scales[1] == pytest.approx(1.0)
