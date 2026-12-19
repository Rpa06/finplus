"""Prepara Gold y serving, entrenando Lite solo cuando falta el checkpoint."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
GOLD_DIR = ROOT_DIR / "artifacts" / "gold"
MODEL_PATH = ROOT_DIR / "artifacts" / "models" / "finplus_lite_multitask_v2.pt"
SERVING_DIR = ROOT_DIR / "artifacts" / "serving"
REQUIRED_GOLD_ARTIFACTS = (
    "gold_client.parquet",
    "gold_model_features.parquet",
    "gold_behavioural_windows.parquet",
)
REQUIRED_SERVING_ARTIFACTS = ("scored_portfolio.json", "model_metrics.json")
SERVING_SCHEMA_VERSION = "3"
LOGGER = logging.getLogger("finplus.pipeline")
GOLD_SCHEMA_VERSION = "3"


def has_gold_artifacts(gold_dir: Path = GOLD_DIR) -> bool:
    version_path = gold_dir / "_finplus_schema_version"
    if not version_path.is_file() or version_path.read_text(encoding="utf-8").strip() != GOLD_SCHEMA_VERSION:
        return False
    return all((gold_dir / name / "_SUCCESS").is_file() for name in REQUIRED_GOLD_ARTIFACTS)


def has_model_checkpoint(model_path: Path = MODEL_PATH) -> bool:
    return model_path.is_file() and model_path.stat().st_size > 0


def has_serving_artifacts(serving_dir: Path = SERVING_DIR) -> bool:
    version_path = serving_dir / "_finplus_serving_version"
    if not version_path.is_file() or version_path.read_text(encoding="utf-8").strip() != SERVING_SCHEMA_VERSION:
        return False
    return all(
        (serving_dir / name).is_file() and (serving_dir / name).stat().st_size > 0
        for name in REQUIRED_SERVING_ARTIFACTS
    )


def _run_job(job: str, *args: str) -> None:
    subprocess.run(
        [sys.executable, str(ROOT_DIR / "jobs" / job), *args],
        cwd=ROOT_DIR,
        check=True,
    )


def run_pipeline(force_etl: bool = False, force_train: bool = False) -> None:
    if force_etl or not has_gold_artifacts(GOLD_DIR):
        LOGGER.info("Gold inexistente o forzado; ejecutando ETL PySpark.")
        _run_job("01_spark_etl.py")

    if force_train:
        LOGGER.info("Reentrenamiento solicitado explícitamente.")
        _run_job("03_lite_model.py", "--train")
    elif not has_model_checkpoint(MODEL_PATH):
        LOGGER.info("No existe el checkpoint Lite; se entrena una sola vez.")
        _run_job("03_lite_model.py")
    elif not has_serving_artifacts(SERVING_DIR) or force_etl:
        LOGGER.info("Checkpoint existente; se regeneran únicamente los artefactos de serving.")
        _run_job("03_lite_model.py")
    else:
        LOGGER.info("Gold, checkpoint y serving completos; no se ejecuta ETL ni entrenamiento.")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    force_etl = os.environ.get("FINPLUS_FORCE_PIPELINE", "").lower() in {"1", "true", "yes"}
    force_train = os.environ.get("FINPLUS_RETRAIN_MODEL", "").lower() in {"1", "true", "yes"}
    run_pipeline(force_etl=force_etl, force_train=force_train)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
