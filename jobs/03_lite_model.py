"""Entrena o sirve el modelo compartido Lite de FinPlus."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT_DIR = Path(__file__).resolve().parents[1]
GOLD_DIR = ROOT_DIR / "artifacts" / "gold"
RAW_CLIENTS = ROOT_DIR / "data" / "raw" / "CLIENTS.csv"
MODEL_PATH = ROOT_DIR / "artifacts" / "models" / "finplus_lite_multitask_v2.pt"
SERVING_DIR = ROOT_DIR / "artifacts" / "serving"
FEATURES_PATH = GOLD_DIR / "gold_model_features.parquet"
TARGET = "NON_COMPLIANT_CONTRACT"
TARGET_UTIL = "target_util_next"
TARGET_PAYMENT = "target_pay_cov_next"
SEED = 2026
SERVING_SCHEMA_VERSION = "3"
LOGGER = logging.getLogger("finplus.lite")

PROFILE_COLUMNS = {
    "NAME_PRODUCT_TYPE": "product",
    "OCCUPATION": "occupation",
    "EMPLOYER_ORGANIZATION_TYPE": "sector",
    "DIGITAL_CLIENT": "digital",
    "AMOUNT_PRODUCT": "amount",
    "TOTAL_INCOME": "income",
    "INSTALLMENT": "installment",
    "AGE_IN_YEARS": "age",
    "GENDER": "gender",
    "EDUCATION": "education",
    "MARITAL_STATUS": "marital_status",
    "HOME_SITUATION": "home_situation",
    "REGION_SCORE": "region_score",
    "JOB_SENIORITY": "job_seniority",
    "HOME_SENIORITY": "home_seniority",
    "NUMBER_OF_PRODUCTS": "num_products",
    "REACTIVE_SCORING": "reactive_score",
    "PROACTIVE_SCORING": "proactive_score",
}


class LiteMultiTaskNet(nn.Module):
    """Tronco pequeño compartido con una cabeza por resultado."""

    def __init__(self, input_size: int):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.risk_head = nn.Linear(32, 1)
        self.utilization_head = nn.Linear(32, 1)
        self.payment_head = nn.Linear(32, 1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shared = self.trunk(features)
        return (
            self.risk_head(shared).squeeze(1),
            self.utilization_head(shared).squeeze(1),
            self.payment_head(shared).squeeze(1),
        )


def load_features(path: Path = FEATURES_PATH) -> pd.DataFrame:
    if not path.is_dir():
        raise FileNotFoundError(f"No se encontró la tabla Gold requerida: {path}")
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.appName("FinPlus-Lite-Features")
        .master("local[*]")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    try:
        return spark.read.parquet(str(path)).toPandas()
    finally:
        spark.stop()


def feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {"CLIENT_ID", TARGET, TARGET_UTIL, TARGET_PAYMENT}
    columns = sorted(
        name for name in frame.columns
        if name not in excluded and not name.startswith("audit_only_")
        and pd.api.types.is_numeric_dtype(frame[name])
    )
    if not columns:
        raise ValueError("La tabla Gold no contiene features numéricas para entrenar")
    if "BEHAVIORAL_SCORING" in columns or "audit_only_BEHAVIORAL_SCORING" in frame.columns:
        raise ValueError("BEHAVIORAL_SCORING está prohibido como feature por fuga temporal")
    return columns


def prepare_matrix(
    frame: pd.DataFrame,
    columns: list[str],
    medians: np.ndarray | None = None,
    means: np.ndarray | None = None,
    scales: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    matrix = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    matrix[~np.isfinite(matrix)] = np.nan
    if medians is None:
        medians = np.array(
            [np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else 0.0
             for column in matrix.T],
            dtype=np.float64,
        )
    matrix = np.where(np.isnan(matrix), medians, matrix)
    if means is None:
        means = matrix.mean(axis=0)
    if scales is None:
        scales = matrix.std(axis=0)
        scales[scales < 1e-6] = 1.0
    return ((matrix - means) / scales).astype(np.float32), medians, means, scales


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


def _loss(
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    targets: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    risk_logits, utilization, payment = outputs
    risk, target_util, target_payment = targets
    total = nn.functional.binary_cross_entropy_with_logits(risk_logits, risk)
    for prediction, target in ((utilization, target_util), (payment, target_payment)):
        valid = torch.isfinite(target)
        if valid.any():
            total = total + 0.2 * nn.functional.mse_loss(prediction[valid], target[valid])
    return total


def _predict(model: LiteMultiTaskNet, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    risk_parts: list[np.ndarray] = []
    util_parts: list[np.ndarray] = []
    payment_parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(matrix), 4096):
            batch = torch.from_numpy(matrix[start : start + 4096])
            risk, utilization, payment = model(batch)
            risk_parts.append(torch.sigmoid(risk).numpy())
            util_parts.append(torch.clamp(utilization, 0.0, 1.5).numpy())
            payment_parts.append(torch.clamp(payment, 0.0, 1.5).numpy())
    return tuple(np.concatenate(parts) for parts in (risk_parts, util_parts, payment_parts))


def _classification_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float | int]:
    prevalence = float(y_true.mean())
    top_count = max(1, math.ceil(len(y_true) * 0.10))
    top_indices = np.argsort(probabilities)[-top_count:]
    precision_top = float(y_true[top_indices].mean())
    return {
        "rows": int(len(y_true)),
        "positive_rate": prevalence,
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "brier": float(brier_score_loss(y_true, probabilities)),
        "baseline_pr_auc": prevalence,
        "baseline_brier": prevalence * (1.0 - prevalence),
        "precision_top_decile": precision_top,
        "recall_top_decile": float(y_true[top_indices].sum() / max(1, y_true.sum())),
        "lift_top_decile": float(precision_top / prevalence) if prevalence else 0.0,
    }


def _regression_metrics(
    y_true: np.ndarray,
    predictions: np.ndarray,
    baseline: float,
) -> dict[str, float | int | None]:
    valid = np.isfinite(y_true)
    if not valid.any():
        return {"rows": 0, "mae": None, "baseline_mae": None}
    actual = y_true[valid]
    return {
        "rows": int(valid.sum()),
        "mae": float(np.mean(np.abs(actual - predictions[valid]))),
        "baseline_mae": float(np.mean(np.abs(actual - baseline))),
    }


def train_model(
    frame: pd.DataFrame,
    columns: list[str],
    seed: int = SEED,
    epochs: int = 18,
) -> tuple[LiteMultiTaskNet, dict[str, Any], np.ndarray]:
    if frame[TARGET].isna().any() or not frame[TARGET].isin([0, 1]).all():
        raise ValueError(f"{TARGET} debe contener únicamente etiquetas binarias válidas")
    y = frame[TARGET].to_numpy(dtype=np.float32)
    if len(np.unique(y)) != 2 or int(y.sum()) < 4:
        raise ValueError("Se requieren ambas clases y al menos cuatro casos positivos")

    indices = np.arange(len(frame))
    train_idx, remainder_idx = train_test_split(
        indices, test_size=0.30, stratify=y, random_state=seed
    )
    val_idx, test_idx = train_test_split(
        remainder_idx, test_size=0.50, stratify=y[remainder_idx], random_state=seed
    )
    train_frame = frame.iloc[train_idx]
    matrix_train, medians, means, scales = prepare_matrix(train_frame, columns)
    matrix, _, _, _ = prepare_matrix(frame, columns, medians, means, scales)

    util_targets = frame[TARGET_UTIL].to_numpy(dtype=np.float32)
    payment_targets = frame[TARGET_PAYMENT].to_numpy(dtype=np.float32)
    tensors = TensorDataset(
        torch.from_numpy(matrix_train),
        torch.from_numpy(y[train_idx]),
        torch.from_numpy(util_targets[train_idx]),
        torch.from_numpy(payment_targets[train_idx]),
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(tensors, batch_size=2048, shuffle=True, generator=generator)
    model = LiteMultiTaskNet(len(columns))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    matrix_val = torch.from_numpy(matrix[val_idx])
    val_targets = (
        torch.from_numpy(y[val_idx]),
        torch.from_numpy(util_targets[val_idx]),
        torch.from_numpy(payment_targets[val_idx]),
    )
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for _ in range(epochs):
        model.train()
        for batch_features, batch_risk, batch_util, batch_payment in loader:
            optimizer.zero_grad()
            loss = _loss(
                model(batch_features),
                (batch_risk, batch_util, batch_payment),
            )
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = float(
                _loss(model(matrix_val), val_targets).item()
            )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("El entrenamiento Lite no produjo un estado de validación")
    model.load_state_dict(best_state)
    test_risk, test_util, test_payment = _predict(model, matrix[test_idx])
    train_util = util_targets[train_idx]
    train_payment = payment_targets[train_idx]
    metrics = {
        "model": _classification_metrics(y[test_idx], test_risk),
        "behavioural_test": {
            "next_observed_month_utilization": _regression_metrics(
                util_targets[test_idx],
                test_util,
                float(np.nanmean(train_util)) if np.isfinite(train_util).any() else 0.0,
            ),
            "next_observed_month_payment_coverage": _regression_metrics(
                payment_targets[test_idx],
                test_payment,
                float(np.nanmean(train_payment)) if np.isfinite(train_payment).any() else 0.0,
            ),
        },
        "split": {
            "method": "stratified random split",
            "seed": seed,
            "train_rows": int(len(train_idx)),
            "validation_rows": int(len(val_idx)),
            "test_rows": int(len(test_idx)),
            "temporal_validation": False,
        },
        "outputs": {
            "contract_non_compliance": "NON_COMPLIANT_CONTRACT",
            "next_observed_month_utilization": "masked when no future observation exists",
            "next_observed_month_payment_coverage": "masked when no future observation exists",
        },
        "limitations": [
            "La etiqueta mide incumplimiento contractual observado; no equivale a mora futura.",
            "La evaluación usa una partición aleatoria estratificada, no una validación temporal.",
            "El score es exploratorio y no debe usarse como decisión crediticia automática.",
        ],
    }
    state = {
        "feature_names": columns,
        "medians": torch.tensor(medians, dtype=torch.float64),
        "means": torch.tensor(means, dtype=torch.float64),
        "scales": torch.tensor(scales, dtype=torch.float64),
        "model_state": model.state_dict(),
        "input_size": len(columns),
        "seed": seed,
        "metrics": metrics,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return model, state, matrix


def _save_checkpoint(state: dict[str, Any], path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def _load_checkpoint(path: Path = MODEL_PATH) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"No existe el checkpoint Lite: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {"feature_names", "medians", "means", "scales", "model_state", "input_size", "metrics"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError(f"El checkpoint Lite está incompleto o no es compatible: {path}")
    return checkpoint


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_portfolio(path: Path, portfolio: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    portfolio.to_json(
        temporary, orient="records", force_ascii=False, double_precision=6
    )
    os.replace(temporary, path)


def _build_portfolio(
    frame: pd.DataFrame,
    model: LiteMultiTaskNet,
    checkpoint: dict[str, Any],
) -> pd.DataFrame:
    if not RAW_CLIENTS.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de clientes requerido: {RAW_CLIENTS}")
    profile = pd.read_csv(
        RAW_CLIENTS,
        usecols=["CLIENT_ID", *PROFILE_COLUMNS],
        dtype={
            "CLIENT_ID": "string",
            "EMPLOYER_ORGANIZATION_TYPE": "string",
        },
        encoding="utf-8-sig",
    )
    if profile["CLIENT_ID"].duplicated().any():
        raise ValueError("CLIENTS.csv contiene CLIENT_ID duplicados; no se puede servir un perfil único")
    feature_names = list(checkpoint["feature_names"])
    current_columns = feature_columns(frame)
    if feature_names != current_columns:
        raise ValueError("Cambió el esquema de features; reentrena explícitamente el modelo Lite")
    matrix, _, _, _ = prepare_matrix(
        frame,
        feature_names,
        checkpoint["medians"].numpy(),
        checkpoint["means"].numpy(),
        checkpoint["scales"].numpy(),
    )
    risk, utilization, payment = _predict(model, matrix)
    scored = pd.DataFrame({
        "CLIENT_ID": frame["CLIENT_ID"].astype("string"),
        "target": frame[TARGET].astype(int),
        "p": risk,
        "util_next_pred": utilization,
        "pay_cov_next_pred": payment,
        "has_card": frame["has_card"].fillna(False).astype(bool),
        "utilization": frame["utilization"] if "utilization" in frame else np.nan,
        "atm_ratio": frame["atm_ratio"] if "atm_ratio" in frame else np.nan,
        "payment_coverage": frame["payment_coverage"] if "payment_coverage" in frame else np.nan,
    })
    scored = scored.merge(
        profile, on="CLIENT_ID", how="left", validate="one_to_one", indicator=True
    )
    if (scored["_merge"] != "both").any():
        raise ValueError("Hay clientes Gold sin correspondencia en CLIENTS.csv")
    scored = scored.drop(columns=["_merge"])
    scored = scored.rename(columns={"CLIENT_ID": "id"})
    scored = scored.rename(columns=PROFILE_COLUMNS)
    return scored


def run(train_if_missing: bool = False, force_train: bool = False) -> dict[str, str]:
    _seed_everything(SEED)
    frame = load_features()
    if "CLIENT_ID" not in frame or TARGET not in frame:
        raise ValueError(f"La tabla Gold debe contener CLIENT_ID y {TARGET}")
    columns = feature_columns(frame)

    if force_train or not MODEL_PATH.is_file():
        if not (force_train or train_if_missing):
            raise FileNotFoundError(
                f"Falta {MODEL_PATH}; la ejecución debe solicitar entrenamiento explícitamente"
            )
        model, checkpoint, _ = train_model(frame, columns)
        _save_checkpoint(checkpoint)
        LOGGER.info("Modelo Lite entrenado y guardado en %s", MODEL_PATH)
    else:
        checkpoint = _load_checkpoint()
        if checkpoint["feature_names"] != columns:
            raise ValueError("Cambió el esquema de features; reentrena explícitamente el modelo Lite")
        model = LiteMultiTaskNet(int(checkpoint["input_size"]))
        model.load_state_dict(checkpoint["model_state"])

    portfolio = _build_portfolio(frame, model, checkpoint)
    metrics = dict(checkpoint["metrics"])
    metrics["model_name"] = "FinPlus Lite multitarea"
    metrics["artifact_version"] = SERVING_SCHEMA_VERSION
    metrics["feature_count"] = len(columns)
    metrics["seed"] = int(checkpoint.get("seed", SEED))
    metrics["trained_at_utc"] = checkpoint.get("trained_at_utc")
    version_path = SERVING_DIR / "_finplus_serving_version"
    if version_path.is_file():
        version_path.unlink()
    _write_json(SERVING_DIR / "model_metrics.json", metrics)
    _write_portfolio(SERVING_DIR / "scored_portfolio.json", portfolio)
    version_path.write_text(
        SERVING_SCHEMA_VERSION, encoding="utf-8"
    )
    return {
        "model": str(MODEL_PATH),
        "metrics": str(SERVING_DIR / "model_metrics.json"),
        "portfolio": str(SERVING_DIR / "scored_portfolio.json"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Entrena incluso si ya existe un checkpoint")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    outputs = run(train_if_missing=True, force_train=args.train)
    LOGGER.info("Serving Lite actualizado: %s", outputs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
