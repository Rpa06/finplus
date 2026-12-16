"""Entry point for the FinPlus Spark ETL job."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "pipeline_config.yaml"


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load pipeline settings from the project's YAML configuration."""
    import yaml

    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if not isinstance(config, dict):
        raise ValueError(f"La configuración debe ser un mapa YAML: {config_path}")
    return config


def build_spark(app_name: str = "FinPlus-Capa1-ETL"):
    """Create the Spark session with deterministic session settings."""
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS")
        .getOrCreate()
    )


def run(config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Initialize the ETL runtime; processing stages are added incrementally."""
    config = load_config(config_path)
    LOGGER.info("Configuración cargada desde %s", config_path)

    spark = build_spark()
    try:
        LOGGER.info("Sesión Spark iniciada para el pipeline %s", config.get("project", "FinPlus"))
    finally:
        spark.stop()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
