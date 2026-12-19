"""Prepara los artefactos de serving solo cuando aún no existen."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SERVING_DIR = ROOT_DIR / "artifacts" / "serving"
REQUIRED_SERVING_ARTIFACTS = (
    "scored_portfolio.json",
    "model_metrics.json",
    "archetypes_summary.json",
    "conformal_summary.json",
    "prescriptive_summary.json",
    "shap_global.json",
)

LOGGER = logging.getLogger("finplus.pipeline")


def has_serving_artifacts(serving_dir: Path = SERVING_DIR) -> bool:
    """Devuelve True si existe el bundle completo de artefactos para la API."""
    return all(
        (serving_dir / name).is_file() and (serving_dir / name).stat().st_size > 0
        for name in REQUIRED_SERVING_ARTIFACTS
    )


def run_pipeline() -> None:
    """Ejecuta ETL y entrenamiento respetando sus códigos de salida."""
    for job in ("01_spark_etl.py", "02_ml_pipeline.py"):
        subprocess.run(
            [sys.executable, str(ROOT_DIR / "jobs" / job)],
            cwd=ROOT_DIR,
            check=True,
        )


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    force_pipeline = os.environ.get("FINPLUS_FORCE_PIPELINE", "").lower() in {
        "1",
        "true",
        "yes",
    }
    if has_serving_artifacts() and not force_pipeline:
        LOGGER.info(
            "Bundle de serving completo detectado en %s; se omiten ETL y entrenamiento.",
            SERVING_DIR,
        )
        return 0

    if force_pipeline:
        LOGGER.info("FINPLUS_FORCE_PIPELINE activo; se regeneran los artefactos.")
    else:
        missing = [
            name
            for name in REQUIRED_SERVING_ARTIFACTS
            if not (SERVING_DIR / name).is_file()
            or (SERVING_DIR / name).stat().st_size == 0
        ]
        LOGGER.info(
            "Bundle de serving incompleto (%s); se ejecutan ETL y entrenamiento.",
            ", ".join(missing),
        )
    run_pipeline()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
