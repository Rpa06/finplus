"""Capa 2 — Motor ML multi-régimen para FinPlus FRL-Engine.

Carga los artefactos Gold generados por PySpark en Capa 1 y el modelo ONNX
autocontenido (FinPlusRiskNet) definido en modelo/onnx_model_contract.json.

Etapas:
1. Validación estricta del contrato ONNX y ausencia de fuga de información.
2. Baselines logísticos distribuidos en Spark MLlib (Ex-Ante vs. ablación con
   audit_only_BEHAVIORAL_SCORING) para auditar el sesgo de data leakage.
3. Inferencia por lotes con FinPlusRiskNet (ONNX Runtime):
   prob_default, pred_util_next, pred_pay_cov_next, anomaly_score.
4. Clustering GMM sobre la cohorte con tarjeta (4 arquetipos operativos).
5. Entrenamiento LightGBM multi-cohorte + ensamblado híbrido (ONNX + LightGBM)
   + calibración isotónica en validación.
6. Split Conformal Prediction por cohorte (has_card) para intervalos individuales.
7. Motor prescriptivo por coste esperado (EL) y ahorro potencial estimado.
8. Persistencia en artifacts/gold/gold_scored_clients.parquet y exportación de
   JSONs ligeros en artifacts/serving/.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import Imputer, StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler as SklearnStandardScaler

LOGGER = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT_DIR / "config" / "pipeline_config.yaml"

HIGH_CONFIDENCE_MAX_WIDTH = 0.16
STRESS_UTILIZATION_THRESHOLD = 0.70
STRESS_ATM_RATIO_THRESHOLD = 0.25

GMM_FEATURES = (
    "utilization",
    "atm_ratio",
    "payment_coverage",
    "instalments_mean_6m",
)

ARCHETYPE_NO_CARD = "Solo Admisión"
ARCHETYPE_SAFE_TRANSACTOR = "Transactor Seguro"
ARCHETYPE_POS_FINANCIER = "Financiador POS"
ARCHETYPE_ATM_STRESS = "Tensión Liquidez ATM"
ARCHETYPE_OVERLEVERAGED = "Sobreapalancado Cuotas"


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Carga la configuración YAML del pipeline."""
    with config_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"La configuración debe ser un mapa YAML: {config_path}")
    return config


def create_spark(app_name: str = "FinPlus-Capa2-ML") -> SparkSession:
    """Crea la sesión de Spark con zona horaria UTC y límites de memoria seguros."""
    driver_memory = os.environ.get("SPARK_DRIVER_MEMORY", "3g")
    shuffle_partitions = os.environ.get("SPARK_SHUFFLE_PARTITIONS", "32")
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", shuffle_partitions)
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .getOrCreate()
    )


def load_model_contract(model_dir: str | Path) -> dict[str, Any]:
    """Carga y valida el contrato JSON del modelo ONNX."""
    model_path = Path(model_dir)
    contract_path = model_path / "onnx_model_contract.json"
    if not contract_path.is_file():
        raise FileNotFoundError(f"No se encontró el contrato ONNX: {contract_path}")

    with contract_path.open("r", encoding="utf-8") as fh:
        contract = json.load(fh)

    required_keys = {
        "model_file",
        "static_feature_order",
        "card_feature_order",
        "inputs",
        "outputs",
        "calibrated_temperature",
        "ood_anomaly_p95_threshold",
    }
    missing = required_keys - set(contract.keys())
    if missing:
        raise ValueError(f"El contrato ONNX carece de claves obligatorias: {sorted(missing)}")

    onnx_file = model_path / contract["model_file"]
    if not onnx_file.is_file():
        raise FileNotFoundError(f"No se encontró el archivo ONNX: {onnx_file}")

    expected_inputs = {"x_static", "static_missing", "x_card", "card_missing", "has_card"}
    if set(contract["inputs"].keys()) != expected_inputs:
        raise ValueError(
            f"Entradas inesperadas en contrato ONNX: {sorted(contract['inputs'].keys())}"
        )

    return contract


def validate_features_against_contract(columns: list[str], contract: dict[str, Any]) -> None:
    """Verifica que la tabla gold_model_features cumpla exactamente el contrato ONNX."""
    col_set = set(columns)
    static_cols = contract["static_feature_order"]
    card_cols = contract["card_feature_order"]

    missing_static = [c for c in static_cols if c not in col_set]
    missing_card = [c for c in card_cols if c not in col_set]
    if missing_static or missing_card:
        raise ValueError(
            f"Faltan features del contrato ONNX. static={missing_static}, card={missing_card}"
        )
    if "BEHAVIORAL_SCORING" in col_set or "audit_only_BEHAVIORAL_SCORING" in col_set:
        raise ValueError(
            "BEHAVIORAL_SCORING no puede estar presente en la matriz de modelado"
        )
    if "has_card" not in col_set:
        raise ValueError("Falta la columna de cohorte 'has_card' en gold_model_features")


def metadata_columns_to_join(
    client_columns: list[str], feature_columns: list[str]
) -> list[str]:
    """Devuelve metadatos de cliente que aún no estén incluidos en las features."""
    feature_names = set(feature_columns)
    return [
        name
        for name in ("NAME_PRODUCT_TYPE", "OCCUPATION", "DIGITAL_CLIENT")
        if name in client_columns and name not in feature_names
    ]


def _safe_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float | None]:
    """Calcula PR-AUC, ROC-AUC y Brier Score de forma segura frente a una sola clase."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    brier = float(brier_score_loss(y_t, y_p))
    if len(np.unique(y_t)) < 2:
        return {"pr_auc": None, "roc_auc": None, "brier_score": brier}
    return {
        "pr_auc": float(average_precision_score(y_t, y_p)),
        "roc_auc": float(roc_auc_score(y_t, y_p)),
        "brier_score": brier,
    }


def _compute_calibration_bins(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> list[dict[str, float]]:
    """Calcula puntos de la curva de calibración por cuantiles/bins."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(np.unique(y_t)) < 2 or len(y_t) < 2:
        return []
    frac_pos, mean_pred = calibration_curve(y_t, y_p, n_bins=min(n_bins, max(2, len(y_t) // 2)), strategy="uniform")
    return [
        {"mean_predicted": float(mp), "observed_rate": float(fp)}
        for mp, fp in zip(mean_pred, frac_pos)
    ]


def train_spark_logistic_baseline(
    spark_df: DataFrame,
    feature_cols: list[str],
    target_col: str,
    id_col: str,
    seed: int = 2026,
    test_fraction: float = 0.20,
) -> dict[str, Any]:
    """Entrena un baseline logístico distribuido en Spark MLlib y devuelve métricas."""
    selected = [id_col, target_col] + feature_cols
    df = (
        spark_df.select(
            F.col(id_col),
            F.col(target_col).cast("double").alias("_label"),
            *[F.col(c).cast("double").alias(c) for c in feature_cols],
        )
        .where(F.col("_label").isin(0.0, 1.0))
    )

    if df.select("_label").distinct().count() < 2:
        return {"pr_auc": None, "roc_auc": None, "brier_score": None, "feature_count": len(feature_cols)}

    # Split estratificado reproducible usando la fracción de train/test
    fractions = {0.0: 1.0 - test_fraction, 1.0: 1.0 - test_fraction}
    train_df = df.sampleBy("_label", fractions=fractions, seed=seed)
    test_df = df.join(train_df.select(id_col), on=id_col, how="left_anti")

    train_count = int(train_df.count())
    test_count = int(test_df.count())
    if train_count == 0 or test_count == 0:
        train_df, test_df = df.randomSplit([1.0 - test_fraction, test_fraction], seed=seed)
        train_count = int(train_df.count())
        test_count = int(test_df.count())

    # Descarta columnas completamente nulas en train (p. ej. strings casteados a double)
    # para que Spark MLlib Imputer no falle al calcular la mediana.
    non_null_counts = train_df.agg(
        *[F.count(F.col(c)).alias(c) for c in feature_cols]
    ).first().asDict()
    usable_features = [c for c in feature_cols if (non_null_counts.get(c) or 0) > 0]
    if not usable_features:
        return {
            "pr_auc": None,
            "roc_auc": None,
            "brier_score": None,
            "feature_count": 0,
            "train_rows": train_count,
            "test_rows": test_count,
        }

    imputed_cols = [f"_imp_{i}" for i in range(len(usable_features))]
    imputer = Imputer(inputCols=usable_features, outputCols=imputed_cols, strategy="median")
    assembler = VectorAssembler(inputCols=imputed_cols, outputCol="_raw_features", handleInvalid="keep")
    scaler = StandardScaler(inputCol="_raw_features", outputCol="features", withMean=True, withStd=True)
    lr = LogisticRegression(
        featuresCol="features",
        labelCol="_label",
        maxIter=30,
        regParam=0.1,
        elasticNetParam=0.0,
    )

    pipeline = Pipeline(stages=[imputer, assembler, scaler, lr])
    model = pipeline.fit(train_df)
    preds = model.transform(test_df)

    pr_eval = BinaryClassificationEvaluator(
        labelCol="_label", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
    )
    roc_eval = BinaryClassificationEvaluator(
        labelCol="_label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )
    pr_auc = float(pr_eval.evaluate(preds))
    roc_auc = float(roc_eval.evaluate(preds))

    brier_row = (
        preds.select(
            F.pow(vector_to_array(F.col("probability")).getItem(1) - F.col("_label"), 2).alias("_sq_err")
        )
        .agg(F.avg("_sq_err").alias("brier"))
        .first()
    )
    brier = float(brier_row["brier"]) if brier_row and brier_row["brier"] is not None else None

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier_score": brier,
        "feature_count": len(usable_features),
        "dropped_all_null_features": [c for c in feature_cols if c not in usable_features],
        "train_rows": train_count,
        "test_rows": test_count,
        "selected_columns": len(selected),
    }


def prepare_onnx_inputs(
    df: pd.DataFrame, contract: dict[str, Any]
) -> dict[str, np.ndarray]:
    """Construye los 5 tensores float32 requeridos por onnx_model_contract.json."""
    duplicate_cols = df.columns[df.columns.duplicated()].unique().tolist()
    if duplicate_cols:
        raise ValueError(
            f"El dataframe contiene nombres de columnas duplicados: {duplicate_cols}"
        )

    static_cols = contract["static_feature_order"]
    card_cols = contract["card_feature_order"]

    xs_raw = df[static_cols].to_numpy(dtype=np.float32)
    if xs_raw.shape[1] != len(static_cols):
        raise ValueError(
            f"Ancho estático inválido: recibido {xs_raw.shape[1]}, "
            f"esperado {len(static_cols)} según el contrato ONNX."
        )
    xs_miss = np.isnan(xs_raw).astype(np.float32)
    xs_clean = np.nan_to_num(xs_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    xc_raw = df[card_cols].to_numpy(dtype=np.float32)
    if xc_raw.shape[1] != len(card_cols):
        raise ValueError(
            f"Ancho de tarjeta inválido: recibido {xc_raw.shape[1]}, "
            f"esperado {len(card_cols)} según el contrato ONNX."
        )
    xc_miss = np.isnan(xc_raw).astype(np.float32)
    xc_clean = np.nan_to_num(xc_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    has_card = df["has_card"].fillna(0.0).to_numpy(dtype=np.float32)

    return {
        "x_static": xs_clean,
        "static_missing": xs_miss,
        "x_card": xc_clean,
        "card_missing": xc_miss,
        "has_card": has_card,
    }


def run_onnx_inference(
    df: pd.DataFrame,
    model_dir: str | Path,
    contract: dict[str, Any],
    batch_size: int = 2048,
) -> dict[str, np.ndarray]:
    """Ejecuta inferencia por lotes con FinPlusRiskNet usando ONNX Runtime."""
    import onnxruntime as ort

    onnx_path = Path(model_dir) / contract["model_file"]
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    output_names = list(contract["outputs"])
    model_inputs = {item.name: item.shape for item in session.get_inputs()}

    n_rows = len(df)
    if n_rows == 0:
        return {name: np.empty(0, dtype=np.float32) for name in output_names}

    inputs = prepare_onnx_inputs(df, contract)
    for name, value in inputs.items():
        expected_shape = model_inputs[name]
        if len(value.shape) != len(expected_shape):
            raise ValueError(
                f"Rango inválido para entrada ONNX '{name}': recibido {value.shape}, "
                f"esperado {expected_shape}."
            )
        for axis, (actual, expected) in enumerate(zip(value.shape, expected_shape)):
            if isinstance(expected, int) and actual != expected:
                raise ValueError(
                    f"Dimensión inválida para entrada ONNX '{name}' en eje {axis}: "
                    f"recibida {actual}, esperada {expected}. "
                    "Alinea el orden y la cantidad de features del contrato con el modelo."
                )

    buffers: dict[str, list[np.ndarray]] = {name: [] for name in output_names}

    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        batch_feed = {k: v[start:end] for k, v in inputs.items()}
        outputs = session.run(output_names, batch_feed)
        for name, arr in zip(output_names, outputs):
            buffers[name].append(np.asarray(arr, dtype=np.float32).reshape(-1))

    return {name: np.concatenate(chunks, axis=0) for name, chunks in buffers.items()}


def assign_gmm_archetypes(
    df: pd.DataFrame, random_seed: int = 2026
) -> tuple[np.ndarray, dict[str, Any]]:
    """Segmenta clientes con tarjeta en 4 arquetipos operativos mediante GMM."""
    archetypes = np.full(len(df), ARCHETYPE_NO_CARD, dtype=object)
    card_mask = (df["has_card"].fillna(0.0).to_numpy(dtype=np.float32) > 0.5)
    card_indices = np.where(card_mask)[0]

    if len(card_indices) < 4:
        return archetypes, {"fitted": False, "reason": "insuficientes_clientes_con_tarjeta"}

    raw = df.iloc[card_indices][list(GMM_FEATURES)].apply(pd.to_numeric, errors="coerce")
    medians = raw.median().fillna(0.0)
    filled = raw.fillna(medians)

    scaler = SklearnStandardScaler()
    x_scaled = scaler.fit_transform(filled.to_numpy(dtype=np.float64))

    gmm = GaussianMixture(
        n_components=4,
        covariance_type="full",
        reg_covar=1e-4,
        random_state=random_seed,
        n_init=3,
    )
    cluster_ids = gmm.fit_predict(x_scaled)

    # Etiquetado determinista según centroides en escala original
    centroids = scaler.inverse_transform(gmm.means_)
    util_idx = GMM_FEATURES.index("utilization")
    atm_idx = GMM_FEATURES.index("atm_ratio")
    pay_idx = GMM_FEATURES.index("payment_coverage")
    inst_idx = GMM_FEATURES.index("instalments_mean_6m")

    remaining = {0, 1, 2, 3}
    label_map: dict[int, str] = {}

    atm_cluster = max(remaining, key=lambda c: centroids[c, atm_idx])
    label_map[atm_cluster] = ARCHETYPE_ATM_STRESS
    remaining.remove(atm_cluster)

    inst_cluster = max(remaining, key=lambda c: centroids[c, inst_idx])
    label_map[inst_cluster] = ARCHETYPE_OVERLEVERAGED
    remaining.remove(inst_cluster)

    safe_cluster = max(
        remaining,
        key=lambda c: (centroids[c, pay_idx] - centroids[c, util_idx]),
    )
    label_map[safe_cluster] = ARCHETYPE_SAFE_TRANSACTOR
    remaining.remove(safe_cluster)

    for c in remaining:
        label_map[c] = ARCHETYPE_POS_FINANCIER

    for pos, cid in zip(card_indices, cluster_ids):
        archetypes[pos] = label_map[int(cid)]

    gmm_info = {
        "fitted": True,
        "features": list(GMM_FEATURES),
        "n_components": 4,
        "bic": float(gmm.bic(x_scaled)),
        "aic": float(gmm.aic(x_scaled)),
        "cluster_label_map": {str(k): v for k, v in sorted(label_map.items())},
    }
    return archetypes, gmm_info


def _stratified_splits(
    y: np.ndarray, seed: int = 2026
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Genera índices estratificados train (70%) / val (15%) / test (15%)."""
    idx = np.arange(len(y))
    y_int = np.asarray(y, dtype=int)
    min_class = int(np.min(np.bincount(y_int))) if len(np.unique(y_int)) > 1 else 0

    if len(y) < 10 or min_class < 4:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(idx)
        n_tr = max(1, int(len(perm) * 0.70))
        n_va = max(1, int(len(perm) * 0.15))
        return perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]

    tr_idx, temp_idx = train_test_split(idx, test_size=0.30, stratify=y_int, random_state=seed)
    va_idx, te_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=y_int[temp_idx], random_state=seed
    )
    return tr_idx, va_idx, te_idx


def _fit_single_lgbm(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    seed: int = 2026,
) -> lgb.LGBMClassifier | None:
    """Entrena un clasificador LightGBM binario con parada temprana si aplica."""
    if len(x_train) < 10 or len(np.unique(y_train)) < 2:
        return None

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=250,
        learning_rate=0.04,
        num_leaves=31,
        subsample_for_bin=50000,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=max(5, min(40, len(x_train) // 20)),
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    if len(x_val) > 0 and len(np.unique(y_val)) == 2:
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )
    else:
        model.fit(x_train, y_train)
    return model


def train_multicohort_lgbm(
    df: pd.DataFrame,
    contract: dict[str, Any],
    target_col: str,
    seed: int = 2026,
) -> tuple[np.ndarray, dict[str, list[dict[str, Any]]], np.ndarray, np.ndarray, np.ndarray]:
    """Entrena LightGBM separado por cohorte has_card e incluye importancias globales."""
    static_cols = list(contract["static_feature_order"])
    card_cols = list(contract["card_feature_order"])
    y = df[target_col].to_numpy(dtype=int)
    has_card = df["has_card"].fillna(0.0).to_numpy(dtype=np.float32) > 0.5

    tr_idx, va_idx, te_idx = _stratified_splits(y, seed=seed)
    preds = np.full(len(df), float(np.mean(y[tr_idx])), dtype=np.float64)
    feature_importance: dict[str, list[dict[str, Any]]] = {}

    cohorts = [
        ("with_card", True, static_cols + card_cols),
        ("without_card", False, static_cols),
    ]
    for cohort_name, flag, cols in cohorts:
        c_mask = (has_card == flag)
        c_tr = tr_idx[has_card[tr_idx] == flag]
        c_va = va_idx[has_card[va_idx] == flag]
        c_all = np.where(c_mask)[0]

        if len(c_all) == 0:
            feature_importance[cohort_name] = []
            continue

        model = _fit_single_lgbm(
            df.iloc[c_tr][cols],
            y[c_tr],
            df.iloc[c_va][cols],
            y[c_va],
            seed=seed,
        )
        if model is None:
            fallback_p = float(np.mean(y[c_tr])) if len(c_tr) > 0 else float(np.mean(y[tr_idx]))
            preds[c_all] = fallback_p
            feature_importance[cohort_name] = []
            continue

        preds[c_all] = model.predict_proba(df.iloc[c_all][cols])[:, 1]
        importances = model.booster_.feature_importance(importance_type="gain")
        total_imp = float(np.sum(importances)) or 1.0
        top_pairs = sorted(
            zip(cols, importances),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:15]
        feature_importance[cohort_name] = [
            {"feature": name, "importance": float(val), "share": float(val / total_imp)}
            for name, val in top_pairs
        ]

    return preds, feature_importance, tr_idx, va_idx, te_idx


def calibrate_and_conformalize(
    y: np.ndarray,
    prob_onnx: np.ndarray,
    prob_lgbm: np.ndarray,
    has_card: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    alpha: float = 0.10,
    onnx_weight: float = 0.45,
) -> dict[str, Any]:
    """Combina ONNX + LightGBM, calibra isotónicamente en val y calcula Conformal Prediction."""
    raw_ensemble = np.clip(
        onnx_weight * np.asarray(prob_onnx, dtype=np.float64)
        + (1.0 - onnx_weight) * np.asarray(prob_lgbm, dtype=np.float64),
        0.0,
        1.0,
    )

    if len(va_idx) >= 20 and len(np.unique(y[va_idx])) == 2:
        calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        calibrator.fit(raw_ensemble[va_idx], y[va_idx])
        prob_cal = np.clip(calibrator.transform(raw_ensemble), 0.0, 1.0)
        cal_method = "isotonic_regression_on_val"
    else:
        prob_cal = raw_ensemble.copy()
        cal_method = "identity_fallback"

    # Split Conformal Prediction (residuo absoluto |y - p|) por cohorte has_card
    has_card_bool = np.asarray(has_card, dtype=np.float32) > 0.5
    q_by_cohort: dict[bool, float] = {}

    global_scores = np.abs(y[va_idx] - prob_cal[va_idx]) if len(va_idx) > 0 else np.array([0.08])
    global_q = float(np.quantile(global_scores, min(1.0, max(0.0, 1.0 - alpha))))

    for flag in (True, False):
        c_va = va_idx[has_card_bool[va_idx] == flag]
        if len(c_va) >= 10:
            scores = np.abs(y[c_va] - prob_cal[c_va])
            n = len(scores)
            level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
            q_by_cohort[flag] = float(np.quantile(scores, level))
        else:
            q_by_cohort[flag] = global_q

    q_vec = np.where(has_card_bool, q_by_cohort[True], q_by_cohort[False])
    prob_lower = np.clip(prob_cal - q_vec, 0.0, 1.0)
    prob_upper = np.clip(prob_cal + q_vec, 0.0, 1.0)
    interval_width = prob_upper - prob_lower
    high_confidence = interval_width < HIGH_CONFIDENCE_MAX_WIDTH

    # Métricas de cobertura empírica sobre test
    coverage_by_cohort: dict[str, Any] = {}
    for name, flag in (("with_card", True), ("without_card", False)):
        c_te = te_idx[has_card_bool[te_idx] == flag]
        if len(c_te) > 0:
            covered = (y[c_te] >= prob_lower[c_te]) & (y[c_te] <= prob_upper[c_te])
            coverage_by_cohort[name] = {
                "count": int(len(c_te)),
                "quantile_radius": q_by_cohort[flag],
                "mean_interval_width": float(np.mean(interval_width[c_te])),
                "empirical_coverage": float(np.mean(covered)),
                "high_confidence_share": float(np.mean(high_confidence[c_te])),
            }
        else:
            coverage_by_cohort[name] = {
                "count": 0,
                "quantile_radius": q_by_cohort[flag],
                "mean_interval_width": None,
                "empirical_coverage": None,
                "high_confidence_share": None,
            }

    te_covered = (
        float(np.mean((y[te_idx] >= prob_lower[te_idx]) & (y[te_idx] <= prob_upper[te_idx])))
        if len(te_idx) > 0
        else None
    )

    return {
        "prob_ensemble_raw": raw_ensemble,
        "prob_calibrated": prob_cal,
        "prob_lower": prob_lower,
        "prob_upper": prob_upper,
        "interval_width": interval_width,
        "high_confidence": high_confidence,
        "calibration_method": cal_method,
        "conformal_summary": {
            "method": "split_conformal_by_has_card_cohort",
            "alpha": float(alpha),
            "target_coverage": float(1.0 - alpha),
            "high_confidence_max_width": HIGH_CONFIDENCE_MAX_WIDTH,
            "portfolio_high_confidence_share": float(np.mean(high_confidence)) if len(high_confidence) else 0.0,
            "portfolio_mean_interval_width": float(np.mean(interval_width)) if len(interval_width) else 0.0,
            "test_empirical_coverage": te_covered,
            "by_cohort": coverage_by_cohort,
        },
    }


def apply_prescriptive_engine(
    df: pd.DataFrame,
    thresholds: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Asigna acción operativa, pérdida esperada (EL) y ahorro potencial estimado."""
    p_crit = float(thresholds.get("prob_critical", 0.35))
    p_prev = float(thresholds.get("prob_preventive", 0.18))
    unc_limit = float(thresholds.get("uncertainty_manual_review", 0.22))
    effectiveness = float(thresholds.get("estimated_intervention_effectiveness", 0.38))

    probs = df["prob_calibrated"].to_numpy(dtype=np.float64)
    amounts = df["AMOUNT_PRODUCT"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    widths = df["interval_width"].to_numpy(dtype=np.float64)
    is_ood = df["is_ood"].to_numpy(dtype=bool)
    has_card = df["has_card"].fillna(0.0).to_numpy(dtype=np.float64) > 0.5
    archetypes = df["archetype"].to_numpy(dtype=object)
    util = df["utilization"].fillna(0.0).to_numpy(dtype=np.float64)
    atm_ratio = df["atm_ratio"].fillna(0.0).to_numpy(dtype=np.float64)

    expected_loss = probs * amounts
    actions = np.empty(len(df), dtype=object)
    estimated_savings = np.zeros(len(df), dtype=np.float64)

    for i in range(len(df)):
        p = probs[i]
        arch = archetypes[i]
        if is_ood[i] or widths[i] >= unc_limit:
            actions[i] = "Revisión Manual (OOD / Alta Incertidumbre)"
            if p >= p_prev:
                estimated_savings[i] = expected_loss[i] * effectiveness * 0.5
        elif p >= p_prev and (
            arch == ARCHETYPE_ATM_STRESS
            or (has_card[i] and util[i] > STRESS_UTILIZATION_THRESHOLD and atm_ratio[i] > STRESS_ATM_RATIO_THRESHOLD)
        ):
            actions[i] = "Bloqueo Disposiciones ATM"
            estimated_savings[i] = expected_loss[i] * effectiveness
        elif p >= p_prev and arch == ARCHETYPE_OVERLEVERAGED:
            actions[i] = "Consolidación Preventiva de Cuotas"
            estimated_savings[i] = expected_loss[i] * effectiveness
        elif p >= p_crit:
            actions[i] = "Contención Preventiva de Límite"
            estimated_savings[i] = expected_loss[i] * effectiveness
        elif p >= p_prev:
            actions[i] = "Seguimiento Preventivo"
            estimated_savings[i] = expected_loss[i] * effectiveness * 0.6
        elif has_card[i] and p < p_prev and widths[i] < HIGH_CONFIDENCE_MAX_WIDTH and util[i] < STRESS_UTILIZATION_THRESHOLD:
            actions[i] = "Ampliación Segura de Límite"
        else:
            actions[i] = "Mantener Condiciones"

    return actions, expected_loss, estimated_savings


def build_archetypes_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Construye la radiografía ejecutiva por arquetipo GMM."""
    total = len(df) or 1
    rows = []
    for archetype, grp in df.groupby("archetype", sort=False):
        rows.append(
            {
                "archetype": str(archetype),
                "count": int(len(grp)),
                "share": float(len(grp) / total),
                "observed_default_rate": float(grp["NON_COMPLIANT_CONTRACT"].mean()),
                "predicted_default_rate": float(grp["prob_calibrated"].mean()),
                "total_exposure": float(grp["AMOUNT_PRODUCT"].fillna(0.0).sum()),
                "expected_loss": float(grp["expected_loss"].sum()),
                "utilization_mean": _optional_mean(grp["utilization"]),
                "atm_ratio_mean": _optional_mean(grp["atm_ratio"]),
                "payment_coverage_mean": _optional_mean(grp["payment_coverage"]),
                "instalments_mean_6m": _optional_mean(grp["instalments_mean_6m"]),
            }
        )
    rows.sort(key=lambda r: r["expected_loss"], reverse=True)
    return {"archetypes": rows}


def build_prescriptive_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Agrega la cartera por acción recomendada para KPIs y vistas ejecutivas."""
    total = len(df) or 1
    rows = []
    for action, grp in df.groupby("recommended_action", sort=False):
        rows.append(
            {
                "action": str(action),
                "count": int(len(grp)),
                "share": float(len(grp) / total),
                "total_exposure": float(grp["AMOUNT_PRODUCT"].fillna(0.0).sum()),
                "expected_loss": float(grp["expected_loss"].sum()),
                "estimated_savings": float(grp["estimated_savings"].sum()),
                "mean_prob": float(grp["prob_calibrated"].mean()),
            }
        )
    rows.sort(key=lambda r: r["expected_loss"], reverse=True)
    return {
        "total_expected_loss": float(df["expected_loss"].sum()),
        "total_estimated_savings": float(df["estimated_savings"].sum()),
        "actions": rows,
    }


def _optional_mean(series: pd.Series) -> float | None:
    val = pd.to_numeric(series, errors="coerce").dropna()
    return float(val.mean()) if len(val) else None


def _json_safe(value: Any) -> Any:
    """Convierte tipos de NumPy/Pandas/Python a primitivos JSON estrictos (sin NaN/Inf)."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value) if value.is_finite() else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if pd.isna(value):
        return None
    return str(value)


def write_json(path: str | Path, payload: Any, compact: bool = False) -> None:
    """Escribe un JSON UTF-8 estricto creando los directorios necesarios."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        if compact:
            json.dump(_json_safe(payload), fh, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        else:
            json.dump(_json_safe(payload), fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")


def export_scored_portfolio(df: pd.DataFrame, out_path: Path) -> None:
    """Exporta scored_portfolio.json en streaming compacto para minimizar uso de RAM."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("[")
        for idx, row in enumerate(df.itertuples(index=False)):
            if idx > 0:
                fh.write(",")
            record = {
                "id": row.CLIENT_ID,
                "target": int(row.NON_COMPLIANT_CONTRACT),
                "product": None if pd.isna(row.NAME_PRODUCT_TYPE) else str(row.NAME_PRODUCT_TYPE),
                "occupation": None if pd.isna(row.OCCUPATION) else str(row.OCCUPATION),
                "digital": None if pd.isna(row.DIGITAL_CLIENT) else int(row.DIGITAL_CLIENT),
                "has_card": int(row.has_card > 0.5),
                "amount": None if pd.isna(row.AMOUNT_PRODUCT) else round(float(row.AMOUNT_PRODUCT), 2),
                "util": None if pd.isna(row.utilization) else round(float(row.utilization), 4),
                "atm_ratio": None if pd.isna(row.atm_ratio) else round(float(row.atm_ratio), 4),
                "pay_cov": None if pd.isna(row.payment_coverage) else round(float(row.payment_coverage), 4),
                "p_onnx": round(float(row.prob_onnx), 4),
                "p_lgbm": round(float(row.prob_lgbm), 4),
                "p": round(float(row.prob_calibrated), 4),
                "p_low": round(float(row.prob_lower), 4),
                "p_high": round(float(row.prob_upper), 4),
                "width": round(float(row.interval_width), 4),
                "hi_conf": bool(row.high_confidence),
                "pred_util_next": round(float(row.pred_util_next), 4),
                "pred_pay_cov_next": round(float(row.pred_pay_cov_next), 4),
                "anomaly": round(float(row.anomaly_score), 5),
                "ood": bool(row.is_ood),
                "archetype": str(row.archetype),
                "el": round(float(row.expected_loss), 2),
                "savings": round(float(row.estimated_savings), 2),
                "action": str(row.recommended_action),
            }
            json.dump(_json_safe(record), fh, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        fh.write("]\n")


def run(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, str]:
    """Ejecuta el pipeline completo de la Capa 2."""
    config = load_config(config_path)
    gold_dir = Path(config["paths"]["gold_dir"])
    serving_dir = Path(config["paths"]["serving_dir"])
    model_dir = Path(config["paths"].get("model_dir", "modelo"))

    id_col = config["governance"]["id_col"]
    target_col = config["governance"]["target_col"]
    leakage_cols = config["governance"].get("leakage_columns", ["BEHAVIORAL_SCORING"])
    seed = int(config["reproducibility"]["random_seed"])
    alpha = float(config["reproducibility"]["conformal_alpha"])
    thresholds = config.get("prescriptive_thresholds", {})

    contract = load_model_contract(model_dir)
    ood_threshold = float(contract["ood_anomaly_p95_threshold"])
    static_cols = list(contract["static_feature_order"])
    card_cols = list(contract["card_feature_order"])

    gold_client_path = gold_dir / "gold_client.parquet"
    gold_features_path = gold_dir / "gold_model_features.parquet"
    if not gold_client_path.is_file() and not gold_client_path.is_dir():
        raise FileNotFoundError(f"No se encontró {gold_client_path}. Ejecuta primero Capa 1.")
    if not gold_features_path.is_file() and not gold_features_path.is_dir():
        raise FileNotFoundError(f"No se encontró {gold_features_path}. Ejecuta primero Capa 1.")

    spark = create_spark()
    try:
        client_spark = spark.read.parquet(str(gold_client_path)).cache()
        features_spark = spark.read.parquet(str(gold_features_path)).cache()
        validate_features_against_contract(features_spark.columns, contract)

        # 1. Baselines logísticos distribuidos en Spark MLlib (Ex-Ante vs. ablación de fuga)
        spark_baseline_features = [c for c in static_cols if c in features_spark.columns]
        spark_ex_ante = train_spark_logistic_baseline(
            features_spark, spark_baseline_features, target_col, id_col, seed=seed
        )

        audit_leak_cols = [
            f"audit_only_{c}" for c in leakage_cols if f"audit_only_{c}" in client_spark.columns
        ]
        spark_with_leakage = None
        if audit_leak_cols:
            joined_leak = features_spark.join(
                client_spark.select(id_col, *audit_leak_cols), on=id_col, how="left"
            )
            spark_with_leakage = train_spark_logistic_baseline(
                joined_leak,
                spark_baseline_features + audit_leak_cols,
                target_col,
                id_col,
                seed=seed,
            )

        # 2. Carga consolidada para inferencia ONNX, GMM, LightGBM, Conformal y Prescripción
        meta_cols = metadata_columns_to_join(
            client_spark.columns,
            features_spark.columns,
        )
        meta_spark = client_spark.select(id_col, *meta_cols)
        pdf = features_spark.join(meta_spark, on=id_col, how="left").toPandas()
        for col in ("NAME_PRODUCT_TYPE", "OCCUPATION", "DIGITAL_CLIENT"):
            if col not in pdf.columns:
                pdf[col] = None

        # Libera caché de Spark antes de ejecutar ONNX, GMM y LightGBM
        client_spark.unpersist()
        features_spark.unpersist()
        gc.collect()

        # 3. Inferencia ONNX (FinPlusRiskNet)
        onnx_outputs = run_onnx_inference(pdf, model_dir, contract, batch_size=1024)
        pdf["prob_onnx"] = onnx_outputs["prob_default"]
        pdf["pred_util_next"] = onnx_outputs["pred_util_next"]
        pdf["pred_pay_cov_next"] = onnx_outputs["pred_pay_cov_next"]
        pdf["anomaly_score"] = onnx_outputs["anomaly_score"]
        pdf["is_ood"] = pdf["anomaly_score"] > ood_threshold

        # 4. Arquetipos conductuales GMM (cohorte con tarjeta)
        archetypes, gmm_info = assign_gmm_archetypes(pdf, random_seed=seed)
        pdf["archetype"] = archetypes

        # 5. LightGBM multi-cohorte
        y = pdf[target_col].fillna(0).to_numpy(dtype=int)
        prob_lgbm, shap_global, _, va_idx, te_idx = train_multicohort_lgbm(
            pdf, contract, target_col, seed=seed
        )
        pdf["prob_lgbm"] = prob_lgbm

        # 6. Ensamblado híbrido + Calibración isotónica + Split Conformal Prediction
        cal = calibrate_and_conformalize(
            y=y,
            prob_onnx=pdf["prob_onnx"].to_numpy(dtype=np.float64),
            prob_lgbm=pdf["prob_lgbm"].to_numpy(dtype=np.float64),
            has_card=pdf["has_card"].fillna(0.0).to_numpy(dtype=np.float32),
            va_idx=va_idx,
            te_idx=te_idx,
            alpha=alpha,
        )
        pdf["prob_calibrated"] = cal["prob_calibrated"]
        pdf["prob_lower"] = cal["prob_lower"]
        pdf["prob_upper"] = cal["prob_upper"]
        pdf["interval_width"] = cal["interval_width"]
        pdf["high_confidence"] = cal["high_confidence"]

        # 7. Motor prescriptivo por coste esperado
        actions, el, savings = apply_prescriptive_engine(pdf, thresholds)
        pdf["recommended_action"] = actions
        pdf["expected_loss"] = el
        pdf["estimated_savings"] = savings

        # 8. Métricas de auditoría, calibración y KPIs globales
        card_stress_mask = (
            (pdf["has_card"].fillna(0.0) > 0.5)
            & (pdf["utilization"].fillna(0.0) > STRESS_UTILIZATION_THRESHOLD)
            & (pdf["atm_ratio"].fillna(0.0) > STRESS_ATM_RATIO_THRESHOLD)
        )
        card_count = int((pdf["has_card"].fillna(0.0) > 0.5).sum())

        model_metrics = {
            "contract": {
                "model_file": contract["model_file"],
                "calibrated_temperature": float(contract["calibrated_temperature"]),
                "ood_anomaly_p95_threshold": ood_threshold,
                "static_feature_count": len(static_cols),
                "card_feature_count": len(card_cols),
            },
            "models": {
                "spark_logistic_ex_ante": spark_ex_ante,
                "spark_logistic_with_leakage": spark_with_leakage,
                "finplus_risk_net_onnx_test": _safe_binary_metrics(y[te_idx], pdf["prob_onnx"].to_numpy()[te_idx]),
                "lightgbm_multicohort_test": _safe_binary_metrics(y[te_idx], pdf["prob_lgbm"].to_numpy()[te_idx]),
                "hybrid_calibrated_test": _safe_binary_metrics(y[te_idx], pdf["prob_calibrated"].to_numpy()[te_idx]),
            },
            "calibration": {
                "method": cal["calibration_method"],
                "bins_test": _compute_calibration_bins(y[te_idx], pdf["prob_calibrated"].to_numpy()[te_idx]),
            },
            "gmm": gmm_info,
            "kpis": {
                "total_clients": int(len(pdf)),
                "observed_default_rate": float(np.mean(y)),
                "predicted_default_rate": float(pdf["prob_calibrated"].mean()),
                "total_expected_loss": float(pdf["expected_loss"].sum()),
                "card_liquidity_stress_rate": float(card_stress_mask.sum() / card_count) if card_count else 0.0,
                "high_confidence_coverage": float(pdf["high_confidence"].mean()),
                "estimated_savings": float(pdf["estimated_savings"].sum()),
                "ood_anomaly_rate": float(pdf["is_ood"].mean()),
            },
        }

        archetypes_summary = build_archetypes_summary(pdf)
        prescriptive_summary = build_prescriptive_summary(pdf)

        # 9. Persistencia Parquet (Gold) y JSON (Serving)
        serving_dir.mkdir(parents=True, exist_ok=True)
        gold_scored_path = gold_dir / "gold_scored_clients.parquet"
        scored_cols = [
            id_col, target_col, "has_card", "AMOUNT_PRODUCT",
            "NAME_PRODUCT_TYPE", "OCCUPATION", "DIGITAL_CLIENT",
            "utilization", "atm_ratio", "payment_coverage", "instalments_mean_6m",
            "prob_onnx", "prob_lgbm", "prob_calibrated",
            "prob_lower", "prob_upper", "interval_width", "high_confidence",
            "pred_util_next", "pred_pay_cov_next", "anomaly_score", "is_ood",
            "archetype", "expected_loss", "estimated_savings", "recommended_action",
        ]
        spark.createDataFrame(pdf[scored_cols]).write.mode("overwrite").parquet(str(gold_scored_path))

        output_paths = {
            "gold_scored_clients": str(gold_scored_path),
            "scored_portfolio": str(serving_dir / "scored_portfolio.json"),
            "model_metrics": str(serving_dir / "model_metrics.json"),
            "archetypes_summary": str(serving_dir / "archetypes_summary.json"),
            "conformal_summary": str(serving_dir / "conformal_summary.json"),
            "prescriptive_summary": str(serving_dir / "prescriptive_summary.json"),
            "shap_global": str(serving_dir / "shap_global.json"),
        }
        export_scored_portfolio(pdf, Path(output_paths["scored_portfolio"]))
        write_json(output_paths["model_metrics"], model_metrics)
        write_json(output_paths["archetypes_summary"], archetypes_summary)
        write_json(output_paths["conformal_summary"], cal["conformal_summary"])
        write_json(output_paths["prescriptive_summary"], prescriptive_summary)
        write_json(
            output_paths["shap_global"],
            {"method": "lightgbm_gain_importance_by_cohort", "cohorts": shap_global},
        )

        LOGGER.info(
            "Capa 2 completada: clientes=%d, EL=%.2f, ahorro_est=%.2f, alta_confianza=%.2f%%",
            len(pdf),
            model_metrics["kpis"]["total_expected_loss"],
            model_metrics["kpis"]["estimated_savings"],
            model_metrics["kpis"]["high_confidence_coverage"] * 100.0,
        )
        return output_paths
    finally:
        spark.stop()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
