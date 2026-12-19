"""Entry point for the FinPlus Spark ETL job."""

from __future__ import annotations

import logging
import csv
import json
import math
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
    """Keep leakage values only under audit-only names, outside admission features."""
    result = client_df
    for column in leakage_columns:
        audit_name = f"audit_only_{column}"
        if column in result.columns and audit_name in result.columns:
            raise ValueError(f"No se puede aislar {column}: ya existe {audit_name}")
        if column in result.columns:
            result = result.withColumnRenamed(column, audit_name)
    return result


def add_behavioural_ratios(behavioural_df: Any) -> Any:
    """Add monthly card ratios while preserving source columns and missing values.

    The provided CSV spells the balance field ``CREDICT_CARD_BALANCE``. The
    alternative dictionary spelling is accepted as well. Payment coverage is
    defined here as monthly payment divided by the observed statement balance;
    zero or invalid denominators result in null, never a fabricated zero.
    """
    from pyspark.sql import functions as F

    balance_col = next(
        (name for name in ("CREDICT_CARD_BALANCE", "CREDIT_CARD_BALANCE") if name in behavioural_df.columns),
        None,
    )
    if balance_col is None:
        raise ValueError("BEHAVIOURAL.csv no contiene CREDICT_CARD_BALANCE/CREDIT_CARD_BALANCE")

    required = ("CREDIT_CARD_LIMIT", "CREDIT_CARD_DRAWINGS_ATM", "CREDIT_CARD_DRAWINGS", "CREDIT_CARD_PAYMENT")
    missing = [column for column in required if column not in behavioural_df.columns]
    if missing:
        raise ValueError(f"Faltan columnas para calcular ratios conductuales: {missing}")

    def ratio(numerator: str, denominator: str):
        numerator_value = F.trim(F.col(numerator)).cast("double")
        denominator_value = F.trim(F.col(denominator)).cast("double")
        return F.when(
            denominator_value.isNull() | (denominator_value == 0) | numerator_value.isNull(),
            F.lit(None).cast("double"),
        ).otherwise(numerator_value / denominator_value)

    return (
        behavioural_df.withColumn("utilization", ratio(balance_col, "CREDIT_CARD_LIMIT"))
        .withColumn("atm_ratio", ratio("CREDIT_CARD_DRAWINGS_ATM", "CREDIT_CARD_DRAWINGS"))
        .withColumn("payment_coverage", ratio("CREDIT_CARD_PAYMENT", balance_col))
    )


def build_behavioural_windows(behavioural_df: Any) -> Any:
    """Add 3/6/12-row rolling statistics and next-observation targets.

    Rows are ordered by the parsed monthly DATE within each client and
    contract. The source remains intact; DATE_PARSED and derived fields are
    additional columns. A row-based window intentionally models observation
    periods and does not synthesize missing months.
    """
    from pyspark.sql import Window, functions as F

    required = {"CLIENT_ID", "CONTRACT_ID", "DATE"}
    missing = sorted(required.difference(behavioural_df.columns))
    if missing:
        raise ValueError(f"Faltan columnas para las ventanas conductuales: {missing}")

    result = normalize_behavioural_dates(behavioural_df)
    result = add_behavioural_ratios(result)
    order_window = Window.partitionBy("CLIENT_ID", "CONTRACT_ID").orderBy("DATE_PARSED")
    result = result.withColumn("_observation_index", F.row_number().over(order_window))
    result = result.withColumn(
        "utilization_t_plus_1", F.lead("utilization", 1).over(order_window)
    ).withColumn(
        "payment_coverage_t_plus_1", F.lead("payment_coverage", 1).over(order_window)
    )

    metrics = ("utilization", "atm_ratio", "payment_coverage")
    for months in (3, 6, 12):
        rolling_window = order_window.rowsBetween(-months + 1, 0)
        for metric in metrics:
            result = (
                result.withColumn(f"{metric}_mean_{months}m", F.avg(metric).over(rolling_window))
                .withColumn(f"{metric}_max_{months}m", F.max(metric).over(rolling_window))
                .withColumn(f"{metric}_std_{months}m", F.stddev_pop(metric).over(rolling_window))
                .withColumn(
                    f"{metric}_slope_{months}m",
                    F.regr_slope(F.col(metric), F.col("_observation_index")).over(rolling_window),
                )
            )

    return result.drop("_observation_index")


def build_temporal_trends(behavioural_df: Any) -> dict[str, Any]:
    """Aggregate monthly behavioural indicators into a compact JSON payload."""
    from pyspark.sql import functions as F

    if "DATE_PARSED" not in behavioural_df.columns:
        behavioural_df = normalize_behavioural_dates(behavioural_df)

    required_metrics = ("utilization", "atm_ratio", "payment_coverage")
    missing = [column for column in required_metrics if column not in behavioural_df.columns]
    if missing:
        raise ValueError(f"Faltan métricas conductuales para temporal_trends: {missing}")

    monthly_rows = (
        behavioural_df.withColumn("month", F.date_format("DATE_PARSED", "yyyy-MM"))
        .groupBy("month")
        .agg(
            F.count(F.lit(1)).alias("observations"),
            F.avg("utilization").alias("utilization_mean"),
            F.avg("atm_ratio").alias("atm_ratio_mean"),
            F.avg("payment_coverage").alias("payment_coverage_mean"),
        )
        .orderBy("month")
        .collect()
    )

    return {
        "source": "BEHAVIOURAL.csv",
        "date_column": "DATE",
        "date_format": "yyyy-MM-dd",
        "aggregation": "calendar month",
        "monthly": [row.asDict() for row in monthly_rows],
    }


def _json_safe(value: Any) -> Any:
    """Convert Spark/Python values to strict JSON-compatible primitives."""
    from datetime import date, datetime
    from decimal import Decimal

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value) if value.is_finite() else None
    if hasattr(value, "asDict"):
        return _json_safe(value.asDict(recursive=True))
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write UTF-8 strict JSON, creating the parent directory if needed."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as json_file:
        json.dump(_json_safe(payload), json_file, ensure_ascii=False, indent=2, allow_nan=False)
        json_file.write("\n")


def write_gold_outputs(
    client_df: Any,
    behavioural_df: Any,
    quality_report: dict[str, Any],
    temporal_trends: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, str]:
    """Persist Gold Parquet datasets and serving audit/trend JSON artefacts."""
    gold_dir = Path(config["paths"]["gold_dir"])
    serving_dir = Path(config["paths"]["serving_dir"])
    gold_dir.mkdir(parents=True, exist_ok=True)
    serving_dir.mkdir(parents=True, exist_ok=True)

    client_path = gold_dir / "gold_client.parquet"
    behavioural_path = gold_dir / "gold_behavioural_windows.parquet"
    quality_path = serving_dir / "data_quality_report.json"
    trends_path = serving_dir / "temporal_trends.json"

    client_df.write.mode("overwrite").parquet(str(client_path))
    behavioural_df.write.mode("overwrite").parquet(str(behavioural_path))
    write_json(quality_path, quality_report)
    write_json(trends_path, temporal_trends)

    return {
        "gold_client": str(client_path),
        "gold_behavioural_windows": str(behavioural_path),
        "data_quality_report": str(quality_path),
        "temporal_trends": str(trends_path),
    }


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
            "columns_removed_from_admission_features": present_before_isolation,
            "audit_only_columns_preserved": [
                f"audit_only_{column}"
                for column in present_before_isolation
                if f"audit_only_{column}" in client_df.columns
            ],
            "leakage_columns_remaining_unprefixed": [
                column for column in leakage_columns if column in client_df.columns
            ],
            "has_card_cohort_available": "has_card" in client_df.columns,
        }

        behavioural_df = build_behavioural_windows(behavioural_df)
        temporal_trends = build_temporal_trends(behavioural_df)
        output_paths = write_gold_outputs(
            client_df,
            behavioural_df,
            quality_report,
            temporal_trends,
            config,
        )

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
        LOGGER.info("Capa 1 completada. Artefactos escritos: %s", output_paths)
    finally:
        spark.stop()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
