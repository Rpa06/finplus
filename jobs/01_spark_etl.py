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


def normalize_behavioural_dates(behavioural_df: Any) -> Any:
    """Parse the observed ISO date and retain the original DATE source value."""
    from pyspark.sql import functions as F

    if "DATE" not in behavioural_df.columns:
        raise ValueError("BEHAVIOURAL.csv no contiene la columna DATE")

    return behavioural_df.withColumn(
        "DATE_PARSED", F.to_date(F.trim(F.col("DATE")), "yyyy-MM-dd")
    )


def _column_profile(dataframe: Any, column: str, cast_type: str = "double") -> dict[str, Any]:
    """Summarize nulls, parse failures and numeric range without collecting rows."""
    from pyspark.sql import functions as F

    total = dataframe.count()
    if column not in dataframe.columns:
        return {"present": False, "row_count": total}

    raw = F.trim(F.col(column))
    parsed = raw.cast(cast_type)
    row = dataframe.agg(
        F.count(F.when(F.col(column).isNull() | (raw == ""), 1)).alias("missing_count"),
        F.count(F.when(raw.isNotNull() & (raw != "") & parsed.isNull(), 1)).alias("invalid_count"),
        F.min(parsed).alias("minimum"),
        F.max(parsed).alias("maximum"),
    ).first()
    return {"present": True, "row_count": total, **row.asDict()}


def audit_source_quality(client_df: Any, behavioural_df: Any, config: dict[str, Any]) -> dict[str, Any]:
    """Audit source schemas, identifiers, target/ranges, joins and source dates."""
    from pyspark.sql import functions as F

    id_col = config["governance"]["id_col"]
    target_col = config["governance"]["target_col"]
    if id_col not in client_df.columns or id_col not in behavioural_df.columns:
        raise ValueError(f"La columna de cruce requerida {id_col} debe estar en ambas fuentes")
    if target_col not in client_df.columns:
        raise ValueError(f"La variable objetivo {target_col} no está en CLIENTS.csv")
    if "DATE_PARSED" not in behavioural_df.columns:
        behavioural_df = normalize_behavioural_dates(behavioural_df)

    client_rows = client_df.count()
    behavioural_rows = behavioural_df.count()
    client_ids = client_df.select(id_col).distinct()
    behavioural_ids = behavioural_df.select(id_col).distinct()
    unique_client_ids = client_ids.where(F.col(id_col).isNotNull()).count()
    unique_behavioural_ids = behavioural_ids.where(F.col(id_col).isNotNull()).count()
    duplicate_client_rows = (
        client_df.where(F.col(id_col).isNotNull())
        .groupBy(id_col)
        .count()
        .where(F.col("count") > 1)
        .agg(F.sum(F.col("count") - 1).alias("duplicate_rows"))
        .first()["duplicate_rows"]
        or 0
    )
    matching_clients = client_ids.join(behavioural_ids, id_col, "inner").count()

    target_counts = {
        str(row[target_col]): row["count"]
        for row in client_df.groupBy(target_col).count().collect()
    }
    valid_target_count = client_df.where(
        F.trim(F.col(target_col)).isin("0", "1")
    ).count()

    numeric_profiles = {
        column: _column_profile(client_df, column)
        for column in (
            "AMOUNT_PRODUCT",
            "TOTAL_INCOME",
            "INSTALLMENT",
            "REACTIVE_SCORING",
            "PROACTIVE_SCORING",
        )
        if column in client_df.columns
    }
    date_row = behavioural_df.agg(
        F.count(F.when(F.col("DATE").isNull() | (F.trim(F.col("DATE")) == ""), 1)).alias("missing_count"),
        F.count(F.when(F.col("DATE").isNotNull() & F.col("DATE_PARSED").isNull(), 1)).alias("invalid_count"),
        F.min("DATE_PARSED").alias("minimum_date"),
        F.max("DATE_PARSED").alias("maximum_date"),
    ).first().asDict()

    return {
        "source_files": {"client": "CLIENTS.csv", "behavioural": "BEHAVIOURAL.csv"},
        "schemas": {
            "client_columns": client_df.columns,
            "behavioural_columns": [c for c in behavioural_df.columns if c != "DATE_PARSED"],
        },
        "row_counts": {"client": client_rows, "behavioural": behavioural_rows},
        "identifiers": {
            "client_unique_non_null": unique_client_ids,
            "behavioural_unique_non_null": unique_behavioural_ids,
            "client_duplicate_rows": duplicate_client_rows,
            "client_null_rows": client_rows - client_df.where(F.col(id_col).isNotNull()).count(),
            "behavioural_null_rows": behavioural_rows
            - behavioural_df.where(F.col(id_col).isNotNull()).count(),
            "matched_unique_clients": matching_clients,
            "client_to_behavioural_coverage": matching_clients / unique_client_ids
            if unique_client_ids
            else 0.0,
        },
        "target": {
            "column": target_col,
            "value_counts": target_counts,
            "invalid_or_missing_count": client_rows - valid_target_count,
            "allowed_values": ["0", "1"],
        },
        "numeric_profiles": numeric_profiles,
        "behavioural_date": {
            "column": "DATE",
            "documented_format": "dd/mm/YYY (Data_Dictionary.xlsx)",
            "observed_format": "yyyy-MM-dd",
            **date_row,
        },
        "dictionary_discrepancies": [
            "El diccionario nombra CLIENT.CSV; el archivo disponible es CLIENTS.csv.",
            "El diccionario describe BEHAVIOURAL.DATE como dd/mm/YYY; los valores observados siguen yyyy-MM-dd.",
            "LAST_UPDATE es un número de días desde la última actualización según el diccionario; no se interpreta como fecha.",
            "No se detectó una columna Previous Debt explícita; sus agregados no se reconstruyen ni se inventan.",
        ],
    }


def safe_numeric_ratio(dataframe: Any, numerator: str, denominator: str, alias: str) -> Any:
    """Create a ratio only when both source columns exist and denominator is non-zero."""
    from pyspark.sql import functions as F

    if numerator not in dataframe.columns or denominator not in dataframe.columns:
        return F.lit(None).cast("double").alias(alias)

    numerator_value = F.col(numerator).cast("double")
    denominator_value = F.col(denominator).cast("double")
    return (
        F.when(
            F.col(denominator).isNull()
            | (F.col(denominator).cast("double") == 0),
            F.lit(None).cast("double"),
        )
        .otherwise(numerator_value / denominator_value)
        .alias(alias)
    )


def add_static_features(client_df: Any) -> Any:
    """Create admission features without using a posteriori behavioral scoring."""
    from pyspark.sql import functions as F

    result = client_df

    dti = safe_numeric_ratio(result, "INSTALLMENT", "TOTAL_INCOME", "dti_ratio")
    result = result.withColumn("dti_ratio", dti)

    denied = F.col("NUM_STATUS_DENIED").cast("double") if "NUM_STATUS_DENIED" in result.columns else F.lit(None).cast("double")
    authorized = F.col("NUM_STATUS_AUTHORIZED").cast("double") if "NUM_STATUS_AUTHORIZED" in result.columns else F.lit(None).cast("double")

    if "NUM_STATUS_DENIED" in result.columns and "NUM_STATUS_AUTHORIZED" in result.columns:
        denial_denominator = denied + authorized
        grant_denominator = denied + authorized
        result = result.withColumn(
            "denial_rate",
            F.when(denial_denominator.isNull() | (denial_denominator == 0), F.lit(None).cast("double"))
            .otherwise(denied / denial_denominator),
        ).withColumn(
            "credit_grant_ratio",
            F.when(grant_denominator.isNull() | (grant_denominator == 0), F.lit(None).cast("double"))
            .otherwise(authorized / grant_denominator),
        )
    else:
        result = result.withColumn("denial_rate", F.lit(None).cast("double"))
        result = result.withColumn("credit_grant_ratio", F.lit(None).cast("double"))

    proactive = F.col("PROACTIVE_SCORING").cast("double") if "PROACTIVE_SCORING" in result.columns else F.lit(0.0)
    reactive = F.col("REACTIVE_SCORING").cast("double") if "REACTIVE_SCORING" in result.columns else F.lit(0.0)

    return result.withColumn(
        "combined_scoring",
        F.lit(0.6) * proactive + F.lit(0.4) * reactive,
    )


def add_card_cohort(client_df: Any, behavioural_df: Any, id_col: str = "CLIENT_ID") -> Any:
    """Mark behavioural coverage explicitly; never zero-impute missing card history."""
    from pyspark.sql import functions as F

    if id_col not in client_df.columns:
        raise ValueError(f"La columna {id_col} no está en la tabla de clientes")
    if id_col not in behavioural_df.columns:
        raise ValueError(f"La columna {id_col} no está en la tabla conductual")

    card_ids = behavioural_df.select(F.col(id_col).alias("_card_client_id")).where(
        F.col("_card_client_id").isNotNull()
    ).distinct()

    return (
        client_df.withColumn("_client_id_for_card_join", F.col(id_col))
        .join(card_ids, F.col("_client_id_for_card_join") == F.col("_card_client_id"), "left")
        .withColumn("has_card", F.col("_card_client_id").isNotNull())
        .drop("_client_id_for_card_join", "_card_client_id")
    )


def isolate_leakage(client_df: Any, leakage_columns: list[str]) -> Any:
    """Remove posteriors from the admission gold table while reporting the isolation."""
    existing = [column for column in leakage_columns if column in client_df.columns]
    return client_df.drop(*existing)


def run(config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Load both source CSVs using the schemas defined by the project spec."""
    from pyspark.sql import functions as F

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
        behavioural_df = normalize_behavioural_dates(behavioural_df)
        quality_report = audit_source_quality(client_df, behavioural_df, config)

        client_df = add_static_features(client_df)
        client_df = add_card_cohort(
            client_df,
            behavioural_df,
            id_col=config["governance"]["id_col"],
        )

        leakage_columns = config["governance"].get("leakage_columns", [])
        present_before_isolation = [
            column for column in leakage_columns if column in client_df.columns
        ]
        client_df = isolate_leakage(client_df, leakage_columns)
        quality_report["leakage_audit"] = {
            "source_columns_detected": present_before_isolation,
            "columns_removed_from_gold_client": present_before_isolation,
            "columns_remaining_in_gold_client": [
                column for column in leakage_columns if column in client_df.columns
            ],
            "has_card_cohort_available": "has_card" in client_df.columns,
        }

        LOGGER.info(
            "CSV auditados: clientes=%d filas, behavioral=%d filas, cobertura=%.2f%%, fechas inválidas=%d",
            quality_report["row_counts"]["client"],
            quality_report["row_counts"]["behavioural"],
            quality_report["identifiers"]["client_to_behavioural_coverage"] * 100,
            quality_report["behavioural_date"]["invalid_count"],
        )
        LOGGER.info(
            "Columnas cargadas con esquemas explícitos: client=%d, behavioural=%d",
            len(client_df.columns),
            len([column for column in behavioural_df.columns if column != "DATE_PARSED"]),
        )
        LOGGER.info(
            "Features estáticas y cohorte creadas: has_card=%d, sin tarjeta=%d",
            client_df.where(F.col("has_card") == True).count(),
            client_df.where(F.col("has_card") == False).count(),
        )
    finally:
        spark.stop()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
