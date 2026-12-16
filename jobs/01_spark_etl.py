"""Entry point for the FinPlus Spark ETL job."""

from __future__ import annotations

import logging
import csv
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


def build_csv_schema(csv_path: str | Path) -> Any:
    """Build an explicit all-string Spark schema from a CSV header.

    The authoritative data dictionary and raw CSVs are not in the repository.
    Keeping source values as strings avoids guessing types or dropping fields;
    typed casting and date normalization can follow after the schema audit.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el CSV requerido: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        header = next(csv.reader(csv_file), None)

    if not header or any(not name.strip() for name in header):
        raise ValueError(f"El CSV no contiene un encabezado válido: {path}")
    if len(set(header)) != len(header):
        raise ValueError(f"El encabezado contiene nombres de columna duplicados: {path}")

    from pyspark.sql.types import StringType, StructField, StructType

    return StructType([StructField(name, StringType(), nullable=True) for name in header])


def build_source_schemas(client_csv: str | Path, behavioural_csv: str | Path) -> tuple[Any, Any]:
    """Build explicit schemas for the two configured source CSV files."""
    return build_csv_schema(client_csv), build_csv_schema(behavioural_csv)


def read_explicit_csv(spark: Any, csv_path: str | Path, schema: Any):
    """Read a headered CSV with a caller-provided schema and strict parsing."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el CSV requerido: {path}")

    dataframe = (
        spark.read.option("header", "true")
        .option("inferSchema", "false")
        .option("enforceSchema", "false")
        .option("mode", "FAILFAST")
        .option("multiLine", "true")
        .schema(schema)
        .csv(str(path))
    )
    return dataframe


def run(config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Load both source CSVs using the schemas defined by the project spec."""
    config = load_config(config_path)
    LOGGER.info("Configuración cargada desde %s", config_path)

    spark = build_spark()
    try:
        client_schema, behavioural_schema = build_source_schemas(
            config["paths"]["client_csv"], config["paths"]["behavioural_csv"]
        )
        client_df = read_explicit_csv(spark, config["paths"]["client_csv"], client_schema)
        behavioural_df = read_explicit_csv(
            spark, config["paths"]["behavioural_csv"], behavioural_schema
        )
        LOGGER.info(
            "CSV cargados con esquemas explícitos: client=%d columnas, behavioural=%d columnas",
            len(client_df.columns),
            len(behavioural_df.columns),
        )
    finally:
        spark.stop()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
