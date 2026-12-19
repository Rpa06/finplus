"""Tests unitarios de la Capa 2 (jobs/02_ml_pipeline.py)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
JOB_PATH = ROOT / "jobs" / "02_ml_pipeline.py"
MODEL_DIR = ROOT / "modelo"


@pytest.fixture(scope="module")
def ml():
    spec = importlib.util.spec_from_file_location("finplus_ml_pipeline", JOB_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_synthetic_frame(contract: dict, n_rows: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {
        "CLIENT_ID": [f"CL_{i:04d}" for i in range(n_rows)],
        "NON_COMPLIANT_CONTRACT": rng.binomial(1, 0.25, size=n_rows).astype(int),
        "has_card": np.where(np.arange(n_rows) < n_rows // 2, 1.0, 0.0),
    }
    for col in contract["static_feature_order"]:
        data[col] = rng.normal(0.5, 0.2, size=n_rows)
    for col in contract["card_feature_order"]:
        vals = rng.uniform(0.05, 0.95, size=n_rows)
        vals[n_rows // 2:] = np.nan
        data[col] = vals
    data["AMOUNT_PRODUCT"] = rng.uniform(1000.0, 15000.0, size=n_rows)
    data["NAME_PRODUCT_TYPE"] = rng.choice(["PRODUCT 1", "PRODUCT 2"], size=n_rows)
    data["OCCUPATION"] = rng.choice(["Payroll", "Students"], size=n_rows)
    data["DIGITAL_CLIENT"] = rng.integers(0, 2, size=n_rows)
    return pd.DataFrame(data)


def test_load_model_contract_matches_real_onnx(ml):
    contract = ml.load_model_contract(MODEL_DIR)
    assert contract["model_file"] == "finplus_risk_net.onnx"
    assert len(contract["static_feature_order"]) == 64
    assert len(contract["card_feature_order"]) == 8
    assert contract["outputs"] == [
        "prob_default",
        "pred_util_next",
        "pred_pay_cov_next",
        "anomaly_score",
    ]


def test_validate_features_against_contract_rejects_leakage_and_missing(ml):
    contract = ml.load_model_contract(MODEL_DIR)
    valid_cols = ["CLIENT_ID", "has_card"] + contract["static_feature_order"] + contract["card_feature_order"]
    ml.validate_features_against_contract(valid_cols, contract)

    with pytest.raises(ValueError, match="BEHAVIORAL_SCORING"):
        ml.validate_features_against_contract(valid_cols + ["audit_only_BEHAVIORAL_SCORING"], contract)

    with pytest.raises(ValueError, match="BEHAVIORAL_SCORING"):
        ml.validate_features_against_contract(valid_cols + ["BEHAVIORAL_SCORING"], contract)

    with pytest.raises(ValueError, match="Faltan features"):
        ml.validate_features_against_contract(valid_cols[:-1], contract)


def test_metadata_join_skips_columns_already_in_model_features(ml):
    metadata = ml.metadata_columns_to_join(
        ["CLIENT_ID", "NAME_PRODUCT_TYPE", "OCCUPATION", "DIGITAL_CLIENT"],
        ["CLIENT_ID", "DIGITAL_CLIENT"],
    )
    assert metadata == ["NAME_PRODUCT_TYPE", "OCCUPATION"]


def test_prepare_onnx_inputs_shapes_and_masks(ml):
    contract = ml.load_model_contract(MODEL_DIR)
    df = _make_synthetic_frame(contract, n_rows=10)
    df.loc[0, contract["static_feature_order"][0]] = np.nan

    inputs = ml.prepare_onnx_inputs(df, contract)
    assert inputs["x_static"].shape == (10, 64)
    assert inputs["static_missing"].shape == (10, 64)
    assert inputs["x_card"].shape == (10, 8)
    assert inputs["card_missing"].shape == (10, 8)
    assert inputs["has_card"].shape == (10,)
    assert all(arr.dtype == np.float32 for arr in inputs.values())
    assert inputs["static_missing"][0, 0] == pytest.approx(1.0)
    assert inputs["x_static"][0, 0] == pytest.approx(0.0)
    assert np.all(inputs["card_missing"][5:] == 1.0)
    assert np.all(inputs["x_card"][5:] == 0.0)


def test_prepare_onnx_inputs_rejects_duplicate_feature_columns(ml):
    contract = ml.load_model_contract(MODEL_DIR)
    df = _make_synthetic_frame(contract, n_rows=2)
    df = pd.concat([df, df[[contract["static_feature_order"][0]]]], axis=1)

    with pytest.raises(ValueError, match="nombres de columnas duplicados"):
        ml.prepare_onnx_inputs(df, contract)


def test_run_onnx_inference_real_model(ml):
    pytest.importorskip("onnxruntime")
    contract = ml.load_model_contract(MODEL_DIR)
    df = _make_synthetic_frame(contract, n_rows=12)

    outputs = ml.run_onnx_inference(df, MODEL_DIR, contract, batch_size=5)
    assert set(outputs.keys()) == set(contract["outputs"])
    for name, arr in outputs.items():
        assert arr.shape == (12,), f"Shape inesperada para {name}"
        assert np.all(np.isfinite(arr)), f"Valores no finitos en {name}"
    assert np.all((outputs["prob_default"] >= 0.0) & (outputs["prob_default"] <= 1.0))


def test_run_onnx_inference_rejects_static_mask_dimension_mismatch(ml, monkeypatch):
    pytest.importorskip("onnxruntime")
    contract = ml.load_model_contract(MODEL_DIR)
    df = _make_synthetic_frame(contract, n_rows=2)
    original_prepare = ml.prepare_onnx_inputs

    def prepare_with_extra_mask_column(frame, model_contract):
        inputs = original_prepare(frame, model_contract)
        inputs["static_missing"] = np.pad(inputs["static_missing"], ((0, 0), (0, 1)))
        return inputs

    monkeypatch.setattr(ml, "prepare_onnx_inputs", prepare_with_extra_mask_column)

    with pytest.raises(ValueError, match=r"static_missing.*eje 1: recibida 65, esperada 64"):
        ml.run_onnx_inference(df, MODEL_DIR, contract)


def test_assign_gmm_archetypes_labels_cohorts(ml):
    contract = ml.load_model_contract(MODEL_DIR)
    df = _make_synthetic_frame(contract, n_rows=40)
    archetypes, info = ml.assign_gmm_archetypes(df, random_seed=2026)

    assert info["fitted"] is True
    assert set(archetypes[20:]) == {ml.ARCHETYPE_NO_CARD}
    valid_card_labels = {
        ml.ARCHETYPE_SAFE_TRANSACTOR,
        ml.ARCHETYPE_POS_FINANCIER,
        ml.ARCHETYPE_ATM_STRESS,
        ml.ARCHETYPE_OVERLEVERAGED,
    }
    assert set(archetypes[:20]).issubset(valid_card_labels)


def test_calibrate_and_conformalize_bounds_and_summary(ml):
    rng = np.random.default_rng(2026)
    n = 120
    y = rng.binomial(1, 0.25, size=n)
    p_onnx = np.clip(0.15 + 0.35 * y + rng.normal(0, 0.08, size=n), 0.01, 0.99)
    p_lgbm = np.clip(0.12 + 0.40 * y + rng.normal(0, 0.08, size=n), 0.01, 0.99)
    has_card = np.where(np.arange(n) < n // 2, 1.0, 0.0)
    va_idx = np.arange(0, 40)
    te_idx = np.arange(40, 80)

    res = ml.calibrate_and_conformalize(
        y, p_onnx, p_lgbm, has_card, va_idx, te_idx, alpha=0.10
    )
    assert np.all((res["prob_lower"] >= 0.0) & (res["prob_lower"] <= res["prob_calibrated"]))
    assert np.all((res["prob_calibrated"] <= res["prob_upper"]) & (res["prob_upper"] <= 1.0))
    assert "with_card" in res["conformal_summary"]["by_cohort"]
    assert "without_card" in res["conformal_summary"]["by_cohort"]


def test_apply_prescriptive_engine_rules(ml):
    df = pd.DataFrame(
        [
            {
                "prob_calibrated": 0.40,
                "AMOUNT_PRODUCT": 10000.0,
                "interval_width": 0.10,
                "is_ood": True,
                "has_card": 1.0,
                "archetype": ml.ARCHETYPE_POS_FINANCIER,
                "utilization": 0.5,
                "atm_ratio": 0.1,
            },
            {
                "prob_calibrated": 0.25,
                "AMOUNT_PRODUCT": 8000.0,
                "interval_width": 0.10,
                "is_ood": False,
                "has_card": 1.0,
                "archetype": ml.ARCHETYPE_ATM_STRESS,
                "utilization": 0.85,
                "atm_ratio": 0.45,
            },
            {
                "prob_calibrated": 0.25,
                "AMOUNT_PRODUCT": 6000.0,
                "interval_width": 0.10,
                "is_ood": False,
                "has_card": 1.0,
                "archetype": ml.ARCHETYPE_OVERLEVERAGED,
                "utilization": 0.6,
                "atm_ratio": 0.05,
            },
            {
                "prob_calibrated": 0.08,
                "AMOUNT_PRODUCT": 5000.0,
                "interval_width": 0.10,
                "is_ood": False,
                "has_card": 1.0,
                "archetype": ml.ARCHETYPE_SAFE_TRANSACTOR,
                "utilization": 0.2,
                "atm_ratio": 0.0,
            },
        ]
    )
    thresholds = {
        "prob_critical": 0.35,
        "prob_preventive": 0.18,
        "uncertainty_manual_review": 0.22,
        "estimated_intervention_effectiveness": 0.38,
    }

    actions, el, savings = ml.apply_prescriptive_engine(df, thresholds)
    assert actions[0] == "Revisión Manual (OOD / Alta Incertidumbre)"
    assert actions[1] == "Bloqueo Disposiciones ATM"
    assert actions[2] == "Consolidación Preventiva de Cuotas"
    assert actions[3] == "Ampliación Segura de Límite"
    assert el[0] == pytest.approx(4000.0)
    assert savings[1] == pytest.approx(8000.0 * 0.25 * 0.38)
    assert savings[3] == pytest.approx(0.0)


def test_export_scored_portfolio_strict_json(ml, tmp_path):
    contract = ml.load_model_contract(MODEL_DIR)
    df = _make_synthetic_frame(contract, n_rows=3)
    df["prob_onnx"] = [0.1, 0.2, 0.3]
    df["prob_lgbm"] = [0.12, 0.22, 0.32]
    df["prob_calibrated"] = [0.11, 0.21, 0.31]
    df["prob_lower"] = [0.05, 0.15, 0.25]
    df["prob_upper"] = [0.17, 0.27, 0.37]
    df["interval_width"] = [0.12, 0.12, 0.12]
    df["high_confidence"] = [True, True, True]
    df["pred_util_next"] = [0.3, 0.4, 0.5]
    df["pred_pay_cov_next"] = [0.8, 0.7, 0.6]
    df["anomaly_score"] = [0.02, 0.03, 0.15]
    df["is_ood"] = [False, False, True]
    df["archetype"] = [ml.ARCHETYPE_SAFE_TRANSACTOR, ml.ARCHETYPE_POS_FINANCIER, ml.ARCHETYPE_NO_CARD]
    df["expected_loss"] = [100.0, 200.0, 300.0]
    df["estimated_savings"] = [0.0, 40.0, 50.0]
    df["recommended_action"] = ["Ampliación Segura de Límite", "Seguimiento Preventivo", "Revisión Manual (OOD / Alta Incertidumbre)"]

    out = tmp_path / "scored_portfolio.json"
    ml.export_scored_portfolio(df, out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert len(loaded) == 3
    assert loaded[0]["id"] == "CL_0000"
    assert loaded[2]["ood"] is True
