"""Capa 1 — ETL y Feature Store en PySpark para FinPlus FRL-Engine.

Lee CLIENTS.csv y BEHAVIOURAL.csv con esquemas explícitos tipados, audita la
calidad de datos frente a Data_Dictionary.xlsx, aísla BEHAVIORAL_SCORING para
evitar fuga de información (data leakage), calcula variables estáticas y
ventanas temporales móviles (3, 6 y 12 meses) y guarda los artefactos Gold y
los JSON de auditoría/tendencias.
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "pipeline_config.yaml"
GOLD_SCHEMA_VERSION = "3"

# Esquemas explícitos tipados (verificados contra CLIENTS.csv, BEHAVIOURAL.csv y Data_Dictionary.xlsx)
CLIENT_SCHEMA = T.StructType(
    [
        T.StructField("CLIENT_ID", T.StringType(), True),
        T.StructField("NON_COMPLIANT_CONTRACT", T.IntegerType(), True),
        T.StructField("NAME_PRODUCT_TYPE", T.StringType(), True),
        T.StructField("GENDER", T.StringType(), True),
        T.StructField("TOTAL_INCOME", T.DoubleType(), True),
        T.StructField("AMOUNT_PRODUCT", T.DoubleType(), True),
        T.StructField("INSTALLMENT", T.DoubleType(), True),
        T.StructField("EDUCATION", T.StringType(), True),
        T.StructField("MARITAL_STATUS", T.StringType(), True),
        T.StructField("HOME_SITUATION", T.StringType(), True),
        T.StructField("REGION_SCORE", T.DoubleType(), True),
        T.StructField("AGE_IN_YEARS", T.DoubleType(), True),
        T.StructField("JOB_SENIORITY", T.DoubleType(), True),
        T.StructField("HOME_SENIORITY", T.DoubleType(), True),
        T.StructField("LAST_UPDATE", T.DoubleType(), True),
        T.StructField("OWN_INSURANCE_CAR", T.StringType(), True),
        T.StructField("CAR_AGE", T.DoubleType(), True),
        T.StructField("FAMILY_SIZE", T.DoubleType(), True),
        T.StructField("REACTIVE_SCORING", T.DoubleType(), True),
        T.StructField("PROACTIVE_SCORING", T.DoubleType(), True),
        T.StructField("BEHAVIORAL_SCORING", T.DoubleType(), True),
        T.StructField("DAYS_LAST_INFO_CHANGE", T.DoubleType(), True),
        T.StructField("NUMBER_OF_PRODUCTS", T.DoubleType(), True),
        T.StructField("OCCUPATION", T.StringType(), True),
        T.StructField("DIGITAL_CLIENT", T.IntegerType(), True),
        T.StructField("HOME_OWNER", T.StringType(), True),
        T.StructField("EMPLOYER_ORGANIZATION_TYPE", T.StringType(), True),
        T.StructField("CURRENCY", T.StringType(), True),
        T.StructField("NUM_PREVIOUS_LOAN_APP", T.DoubleType(), True),
        T.StructField("LOAN_ANNUITY_PAYMENT_MAX", T.DoubleType(), True),
        T.StructField("LOAN_ANNUITY_PAYMENT_MIN", T.DoubleType(), True),
        T.StructField("LOAN_ANNUITY_PAYMENT_SUM", T.DoubleType(), True),
        T.StructField("LOAN_APPLICATION_AMOUNT_MAX", T.DoubleType(), True),
        T.StructField("LOAN_APPLICATION_AMOUNT_MIN", T.DoubleType(), True),
        T.StructField("LOAN_APPLICATION_AMOUNT_SUM", T.DoubleType(), True),
        T.StructField("LOAN_CREDIT_GRANTED_MAX", T.DoubleType(), True),
        T.StructField("LOAN_CREDIT_GRANTED_MIN", T.DoubleType(), True),
        T.StructField("LOAN_CREDIT_GRANTED_SUM", T.DoubleType(), True),
        T.StructField("LOAN_VARIABLE_RATE_MAX", T.DoubleType(), True),
        T.StructField("LOAN_VARIABLE_RATE_MIN", T.DoubleType(), True),
        T.StructField("NUM_STATUS_ANNULLED", T.DoubleType(), True),
        T.StructField("NUM_STATUS_AUTHORIZED", T.DoubleType(), True),
        T.StructField("NUM_STATUS_DENIED", T.DoubleType(), True),
        T.StructField("NUM_STATUS_NOT_USED", T.DoubleType(), True),
        T.StructField("NUM_FLAG_INSURED", T.DoubleType(), True),
    ]
)

# Se conserva DATE como StringType para parsearla y auditar formatos inválidos.
# Nota: el CSV real escribe CREDICT_CARD_BALANCE (errata frente al diccionario).
BEHAVIOURAL_SCHEMA = T.StructType(
    [
        T.StructField("CONTRACT_ID", T.StringType(), True),
        T.StructField("CLIENT_ID", T.StringType(), True),
        T.StructField("DATE", T.StringType(), True),
        T.StructField("CREDICT_CARD_BALANCE", T.DoubleType(), True),
        T.StructField("CREDIT_CARD_LIMIT", T.DoubleType(), True),
        T.StructField("CREDIT_CARD_DRAWINGS_ATM", T.DoubleType(), True),
        T.StructField("CREDIT_CARD_DRAWINGS", T.DoubleType(), True),
        T.StructField("CREDIT_CARD_DRAWINGS_POS", T.DoubleType(), True),
        T.StructField("CREDIT_CARD_DRAWINGS_OTHER", T.DoubleType(), True),
        T.StructField("CREDIT_CARD_PAYMENT", T.DoubleType(), True),
        T.StructField("NUMBER_DRAWINGS_ATM", T.DoubleType(), True),
        T.StructField("NUMBER_DRAWINGS", T.IntegerType(), True),
        T.StructField("NUMBER_INSTALMENTS", T.DoubleType(), True),
        T.StructField("CURRENCY", T.StringType(), True),
    ]
)

AUDIT_NUMERIC_COLS = (
    "AMOUNT_PRODUCT",
    "TOTAL_INCOME",
    "INSTALLMENT",
    "REACTIVE_SCORING",
    "PROACTIVE_SCORING",
    "BEHAVIORAL_SCORING",
    "JOB_SENIORITY",
    "LAST_UPDATE",
)

DICTIONARY_DISCREPANCIES = [
    "Nombre de archivo: el diccionario indica CLIENT.CSV/BEHAVIOURAL.CSV; los archivos reales son CLIENTS.csv/BEHAVIOURAL.csv.",
    "Errata de columna: el diccionario nombra CREDIT_CARD_BALANCE; BEHAVIOURAL.csv la contiene como CREDICT_CARD_BALANCE.",
    "Formato de fecha: el diccionario describe BEHAVIOURAL.DATE como dd/mm/YYY (dd/mm/YY en inglés); el 100% observado sigue yyyy-MM-dd.",
    "Valores de producto: el diccionario indica producto1/producto2; CLIENTS.csv contiene PRODUCT 1 / PRODUCT 2.",
    "Campos de 'Previous Debt': es una categoría (Information type) del diccionario; las métricas base (LOAN_ANNUITY_PAYMENT, LOAN_APPLICATION_AMOUNT, LOAN_CREDIT_GRANTED, LOAN_VARIABLE_RATE) vienen desagregadas con sufijos _MIN, _MAX y _SUM.",
    "LAST_UPDATE es un número de días desde la última actualización demográfica; no se interpreta como fecha.",
    "BEHAVIORAL_SCORING es un análisis a posteriori según Data_Dictionary.xlsx; se aísla como audit_only_BEHAVIORAL_SCORING.",
]

# Orden fijo de features para que el entrenamiento sea reproducible aunque
# cambie el orden físico del Parquet.
MODEL_STATIC_FEATURES = (
    "GENDER", "TOTAL_INCOME", "AMOUNT_PRODUCT", "INSTALLMENT", "REGION_SCORE",
    "AGE_IN_YEARS", "JOB_SENIORITY", "HOME_SENIORITY", "LAST_UPDATE",
    "OWN_INSURANCE_CAR", "CAR_AGE", "FAMILY_SIZE", "REACTIVE_SCORING",
    "PROACTIVE_SCORING", "DAYS_LAST_INFO_CHANGE", "NUMBER_OF_PRODUCTS",
    "DIGITAL_CLIENT", "HOME_OWNER", "EMPLOYER_ORGANIZATION_TYPE", "CURRENCY",
    "NUM_PREVIOUS_LOAN_APP", "LOAN_ANNUITY_PAYMENT_MAX", "LOAN_ANNUITY_PAYMENT_MIN",
    "LOAN_ANNUITY_PAYMENT_SUM", "LOAN_APPLICATION_AMOUNT_MAX",
    "LOAN_APPLICATION_AMOUNT_MIN", "LOAN_APPLICATION_AMOUNT_SUM",
    "LOAN_CREDIT_GRANTED_MAX", "LOAN_CREDIT_GRANTED_MIN", "LOAN_CREDIT_GRANTED_SUM",
    "LOAN_VARIABLE_RATE_MAX", "LOAN_VARIABLE_RATE_MIN", "NUM_STATUS_ANNULLED",
    "NUM_STATUS_AUTHORIZED", "NUM_STATUS_DENIED", "NUM_STATUS_NOT_USED",
    "NUM_FLAG_INSURED", "dti_ratio", "product_to_income", "denial_rate",
    "approval_rate", "credit_grant_ratio", "combined_scoring",
    "NAME_PRODUCT_TYPE_PRODUCT 1", "NAME_PRODUCT_TYPE_PRODUCT 2",
    "OCCUPATION_Maternity_leave", "OCCUPATION_Payroll", "OCCUPATION_Pension",
    "OCCUPATION_Students", "OCCUPATION_Unemploy", "MARITAL_STATUS_MISSING",
    "MARITAL_STATUS_Married", "MARITAL_STATUS_Single",
    "EDUCATION_Incomplete University", "EDUCATION_MISSING", "EDUCATION_Master/PhD",
    "EDUCATION_Primary School", "EDUCATION_Secondary",
    "HOME_SITUATION_Cooperative/Corporation", "HOME_SITUATION_House",
    "HOME_SITUATION_Living with relative", "HOME_SITUATION_Public housing",
    "HOME_SITUATION_Rented apartment", "HOME_SITUATION_Small studio",
)
MODEL_CARD_FEATURES = (
    "utilization", "util_mean_3m", "util_max_6m", "atm_ratio",
    "atm_ratio_mean_3m", "payment_coverage", "pay_cov_mean_3m", "instalments_mean_6m",
)
MODEL_CATEGORICAL_FEATURES = {
    "NAME_PRODUCT_TYPE": ("PRODUCT 1", "PRODUCT 2"),
    "OCCUPATION": ("Maternity_leave", "Payroll", "Pension", "Students", "Unemploy"),
    "MARITAL_STATUS": ("MISSING", "Married", "Single"),
    "EDUCATION": (
        "Incomplete University", "MISSING", "Master/PhD", "Primary School", "Secondary",
    ),
    "HOME_SITUATION": (
        "Cooperative/Corporation", "House", "Living with relative", "Public housing",
        "Rented apartment", "Small studio",
    ),
}


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Carga la configuración YAML del pipeline."""
    with config_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"La configuración debe ser un mapa YAML: {config_path}")
    return config


def create_spark(app_name: str = "FinPlus-Capa1-ETL") -> SparkSession:
    """Crea la sesión de Spark con zona horaria UTC y límites de memoria seguros."""
    driver_memory = os.environ.get("SPARK_DRIVER_MEMORY", "3g")
    shuffle_partitions = os.environ.get("SPARK_SHUFFLE_PARTITIONS", "32")
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", shuffle_partitions)
        .getOrCreate()
    )


def read_csv_with_schema(spark: SparkSession, csv_path: str | Path, schema: T.StructType) -> DataFrame:
    """Lee un CSV con esquema explícito y modo FAILFAST (sin inferSchema)."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el CSV requerido: {path}")
    return (
        spark.read.option("header", "true")
        .option("inferSchema", "false")
        .option("mode", "FAILFAST")
        .schema(schema)
        .csv(str(path))
    )


def safe_div(numerator: str, denominator: str):
    """Divide dos columnas devolviendo null si algún operando es null o el divisor es 0."""
    num = F.col(numerator).cast("double")
    den = F.col(denominator).cast("double")
    return F.when(num.isNull() | den.isNull() | (den == 0), F.lit(None).cast("double")).otherwise(num / den)


def parse_behavioural_dates(behavioural_df: DataFrame) -> DataFrame:
    """Conserva DATE original y añade DATE_PARSED en formato yyyy-MM-dd."""
    return behavioural_df.withColumn("DATE_PARSED", F.to_date(F.trim(F.col("DATE")), "yyyy-MM-dd"))


def audit_quality(client_df: DataFrame, behavioural_df: DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Ejecuta controles de esquema, unicidad, nulos, rangos, fechas y tasa de cruce."""
    id_col = config["governance"]["id_col"]
    target_col = config["governance"]["target_col"]

    if "DATE_PARSED" not in behavioural_df.columns:
        behavioural_df = parse_behavioural_dates(behavioural_df)

    # Perfil de clientes en una sola pasada de agregación
    client_exprs = [
        F.count("*").alias("row_count"),
        F.count(id_col).alias("non_null_ids"),
        F.countDistinct(id_col).alias("unique_ids"),
        F.count(F.when(F.col(target_col).isin(0, 1), 1)).alias("valid_target_count"),
    ]
    for col_name in AUDIT_NUMERIC_COLS:
        if col_name in client_df.columns:
            client_exprs.extend(
                [
                    F.count(F.when(F.col(col_name).isNull(), 1)).alias(f"{col_name}__nulls"),
                    F.min(col_name).alias(f"{col_name}__min"),
                    F.max(col_name).alias(f"{col_name}__max"),
                ]
            )
    c_stats = client_df.agg(*client_exprs).first().asDict()

    target_counts = {
        str(row[target_col]): row["count"]
        for row in client_df.groupBy(target_col).count().collect()
    }

    # Perfil conductual y fechas en una sola pasada
    b_stats = behavioural_df.agg(
        F.count("*").alias("row_count"),
        F.count(id_col).alias("non_null_ids"),
        F.countDistinct(id_col).alias("unique_ids"),
        F.count(F.when(F.col("DATE").isNull() | (F.trim(F.col("DATE")) == ""), 1)).alias("date_missing"),
        F.count(F.when(F.col("DATE").isNotNull() & (F.trim(F.col("DATE")) != "") & F.col("DATE_PARSED").isNull(), 1)).alias("date_invalid"),
        F.min("DATE_PARSED").alias("min_date"),
        F.max("DATE_PARSED").alias("max_date"),
    ).first().asDict()

    dup_behav_keys = 0
    if {"CONTRACT_ID", "DATE_PARSED"}.issubset(behavioural_df.columns):
        dup_behav_keys = (
            behavioural_df.groupBy(id_col, "CONTRACT_ID", "DATE_PARSED")
            .count()
            .filter(F.col("count") > 1)
            .count()
        )

    # Cobertura del cruce CLIENT_ID entre ambas tablas
    client_ids = client_df.select(id_col).where(F.col(id_col).isNotNull()).distinct()
    behav_ids = behavioural_df.select(id_col).where(F.col(id_col).isNotNull()).distinct()
    matched_clients = client_ids.join(behav_ids, on=id_col, how="inner").count()
    orphan_behav_clients = behav_ids.join(client_ids, on=id_col, how="left_anti").count()

    # Coherencia entre NUM_PREVIOUS_LOAN_APP y la suma de los 4 estados históricos
    prev_cols = {
        "NUM_PREVIOUS_LOAN_APP",
        "NUM_STATUS_ANNULLED",
        "NUM_STATUS_AUTHORIZED",
        "NUM_STATUS_DENIED",
        "NUM_STATUS_NOT_USED",
    }
    prev_app_mismatch = None
    if prev_cols.issubset(client_df.columns):
        status_sum = (
            F.col("NUM_STATUS_ANNULLED")
            + F.col("NUM_STATUS_AUTHORIZED")
            + F.col("NUM_STATUS_DENIED")
            + F.col("NUM_STATUS_NOT_USED")
        )
        prev_app_mismatch = (
            client_df.filter(
                F.col("NUM_PREVIOUS_LOAN_APP").isNotNull()
                & (F.abs(F.col("NUM_PREVIOUS_LOAN_APP") - status_sum) > 1e-6)
            ).count()
        )

    numeric_profiles = {
        col_name: {
            "missing_count": c_stats[f"{col_name}__nulls"],
            "minimum": c_stats[f"{col_name}__min"],
            "maximum": c_stats[f"{col_name}__max"],
        }
        for col_name in AUDIT_NUMERIC_COLS
        if f"{col_name}__nulls" in c_stats
    }

    return {
        "source_files": {
            "client": config["paths"]["client_csv"],
            "behavioural": config["paths"]["behavioural_csv"],
        },
        "row_counts": {"client": c_stats["row_count"], "behavioural": b_stats["row_count"]},
        "identifiers": {
            "client_unique_non_null": c_stats["unique_ids"],
            "client_duplicate_rows": c_stats["non_null_ids"] - c_stats["unique_ids"],
            "client_null_rows": c_stats["row_count"] - c_stats["non_null_ids"],
            "behavioural_unique_non_null": b_stats["unique_ids"],
            "behavioural_null_rows": b_stats["row_count"] - b_stats["non_null_ids"],
            "behavioural_duplicate_client_contract_date_keys": dup_behav_keys,
            "matched_unique_clients": matched_clients,
            "orphan_behavioural_clients": orphan_behav_clients,
            "client_to_behavioural_coverage": (
                matched_clients / c_stats["unique_ids"] if c_stats["unique_ids"] else 0.0
            ),
        },
        "target": {
            "column": target_col,
            "value_counts": target_counts,
            "invalid_or_missing_count": c_stats["row_count"] - c_stats["valid_target_count"],
        },
        "numeric_profiles": numeric_profiles,
        "previous_loan_status_mismatch_rows": prev_app_mismatch,
        "behavioural_date": {
            "column": "DATE",
            "documented_format": "dd/mm/YYY (Data_Dictionary.xlsx)",
            "observed_format": "yyyy-MM-dd",
            "missing_count": b_stats["date_missing"],
            "invalid_count": b_stats["date_invalid"],
            "minimum_date": b_stats["min_date"],
            "maximum_date": b_stats["max_date"],
        },
        "dictionary_discrepancies": DICTIONARY_DISCREPANCIES,
    }


def build_gold_client(
    client_df: DataFrame,
    behavioural_df: DataFrame,
    id_col: str = "CLIENT_ID",
    leakage_columns: list[str] | None = None,
) -> DataFrame:
    """Construye features de admisión, marca la cohorte has_card y aísla columnas con fuga.

    Nota sobre combined_scoring:
    - Si existen PROACTIVE_SCORING y REACTIVE_SCORING: 0.6 * PROACTIVE + 0.4 * REACTIVE.
    - Si falta uno de los dos (REACTIVE_SCORING falta en ~56% de clientes): conserva el disponible.
    """
    leakage_columns = leakage_columns or []

    proactive = F.col("PROACTIVE_SCORING").cast("double")
    reactive = F.col("REACTIVE_SCORING").cast("double")
    combined = (
        F.when(proactive.isNotNull() & reactive.isNotNull(), F.lit(0.6) * proactive + F.lit(0.4) * reactive)
        .otherwise(F.coalesce(proactive, reactive))
    )

    result = (
        client_df.withColumn("dti_ratio", safe_div("INSTALLMENT", "TOTAL_INCOME"))
        .withColumn("denial_rate", safe_div("NUM_STATUS_DENIED", "NUM_PREVIOUS_LOAN_APP"))
        .withColumn("credit_grant_ratio", safe_div("LOAN_CREDIT_GRANTED_SUM", "LOAN_APPLICATION_AMOUNT_SUM"))
        .withColumn("combined_scoring", combined)
    )

    # Cohorte explícita sin imputar ceros en variables de tarjeta
    card_ids = (
        behavioural_df.select(F.col(id_col).alias("_card_client_id"))
        .where(F.col("_card_client_id").isNotNull())
        .distinct()
    )
    result = (
        result.join(F.broadcast(card_ids), result[id_col] == card_ids["_card_client_id"], "left")
        .withColumn("has_card", F.col("_card_client_id").isNotNull())
        .drop("_card_client_id")
    )

    # Aislamiento de columnas a posteriori bajo prefijo audit_only_
    for col_name in leakage_columns:
        audit_name = f"audit_only_{col_name}"
        if col_name in result.columns:
            if audit_name in result.columns:
                raise ValueError(f"No se puede aislar {col_name}: ya existe {audit_name}")
            result = result.withColumnRenamed(col_name, audit_name)

    return result


def build_model_features(client_df: DataFrame, behavioural_df: DataFrame) -> DataFrame:
    """Construye una fila de features estáticas y conductuales por cliente.

    Usa la observación más reciente disponible como entrada y la siguiente
    observación real como target conductual cuando existe.
    """
    categorical_feature_names = {
        f"{source}_{category}"
        for source, categories in MODEL_CATEGORICAL_FEATURES.items()
        for category in categories
    }
    engineered_feature_names = {
        "dti_ratio", "product_to_income", "denial_rate", "approval_rate",
        "credit_grant_ratio", "combined_scoring",
    }
    missing_base = {
        name for name in MODEL_STATIC_FEATURES
        if name not in categorical_feature_names
        and name not in engineered_feature_names
        and name not in client_df.columns
    }
    if missing_base:
        raise ValueError(f"Faltan columnas base requeridas por el contrato ONNX: {sorted(missing_base)}")
    missing_categories = set(MODEL_CATEGORICAL_FEATURES) - set(client_df.columns)
    if missing_categories:
        raise ValueError(f"Faltan columnas categóricas requeridas por el contrato ONNX: {sorted(missing_categories)}")

    def feature_ratio(numerator: str, denominator: str):
        num = F.coalesce(F.col(numerator).cast("double"), F.lit(0.0))
        den = F.coalesce(F.col(denominator).cast("double"), F.lit(0.0))
        return F.when(den > 0, num / den).otherwise(F.lit(0.0))

    engineered = {
        "dti_ratio": feature_ratio("INSTALLMENT", "TOTAL_INCOME"),
        "product_to_income": feature_ratio("AMOUNT_PRODUCT", "TOTAL_INCOME"),
        "denial_rate": feature_ratio("NUM_STATUS_DENIED", "NUM_PREVIOUS_LOAN_APP"),
        "approval_rate": feature_ratio("NUM_STATUS_AUTHORIZED", "NUM_PREVIOUS_LOAN_APP"),
        "credit_grant_ratio": feature_ratio("LOAN_CREDIT_GRANTED_SUM", "LOAN_APPLICATION_AMOUNT_SUM"),
        "combined_scoring": (
            F.when(
                F.col("PROACTIVE_SCORING").isNotNull() & F.col("REACTIVE_SCORING").isNotNull(),
                F.lit(0.6) * F.col("PROACTIVE_SCORING").cast("double")
                + F.lit(0.4) * F.col("REACTIVE_SCORING").cast("double"),
            )
            .otherwise(F.coalesce(
                F.col("PROACTIVE_SCORING").cast("double"),
                F.col("REACTIVE_SCORING").cast("double"),
            ))
        ),
    }

    static_exprs = []
    for feature in MODEL_STATIC_FEATURES:
        if feature in engineered:
            static_exprs.append(engineered[feature].cast("double").alias(feature))
            continue

        category_match = next(
            ((source, category) for source, categories in MODEL_CATEGORICAL_FEATURES.items()
             for category in categories if feature == f"{source}_{category}"),
            None,
        )
        if category_match:
            source, category = category_match
            category_value = F.coalesce(F.col(source).cast("string"), F.lit("MISSING"))
            static_exprs.append(
                F.when(category_value == F.lit(category), F.lit(1.0))
                .otherwise(F.lit(0.0)).alias(feature)
            )
        else:
            static_exprs.append(F.col(feature).cast("double").alias(feature))

    static_df = client_df.select(
        "CLIENT_ID",
        F.col("NON_COMPLIANT_CONTRACT").cast("double").alias("NON_COMPLIANT_CONTRACT"),
        *static_exprs,
    )

    if "DATE_PARSED" not in behavioural_df.columns:
        behavioural_df = parse_behavioural_dates(behavioural_df)
    balance_col = (
        "CREDICT_CARD_BALANCE"
        if "CREDICT_CARD_BALANCE" in behavioural_df.columns
        else "CREDIT_CARD_BALANCE"
    )
    monthly = (
        behavioural_df.where(F.col("DATE_PARSED").isNotNull())
        .groupBy("CLIENT_ID", "DATE_PARSED")
        .agg(
            *[
                F.coalesce(F.sum(F.col(column).cast("double")), F.lit(0.0)).alias(alias)
                for column, alias in (
                    (balance_col, "_model_balance"),
                    ("CREDIT_CARD_LIMIT", "_model_limit"),
                    ("CREDIT_CARD_DRAWINGS_ATM", "_model_atm_drawings"),
                    ("CREDIT_CARD_DRAWINGS", "_model_drawings"),
                    ("CREDIT_CARD_PAYMENT", "_model_payment"),
                )
            ],
            F.avg("NUMBER_INSTALMENTS").alias("_model_instalments"),
        )
        .withColumn(
            "utilization",
            F.when(F.col("_model_limit") > 0,
                   F.least(F.lit(1.5), F.col("_model_balance") / F.col("_model_limit")))
            .otherwise(F.lit(0.0)),
        )
        .withColumn(
            "atm_ratio",
            F.when(F.col("_model_drawings") > 0,
                   F.col("_model_atm_drawings") / F.col("_model_drawings"))
            .otherwise(F.lit(0.0)),
        )
        .withColumn(
            "payment_coverage",
            F.when(F.col("_model_balance") > 0,
                   F.least(F.lit(1.5), F.col("_model_payment") / F.col("_model_balance")))
            .otherwise(F.lit(1.0)),
        )
    )

    by_client = Window.partitionBy("CLIENT_ID").orderBy("DATE_PARSED")
    by_client_desc = Window.partitionBy("CLIENT_ID").orderBy(F.col("DATE_PARSED").desc())
    rolling = by_client.rowsBetween(-2, 0)
    rolling_six = by_client.rowsBetween(-5, 0)
    monthly = (
        monthly.withColumn("util_mean_3m", F.avg("utilization").over(rolling))
        .withColumn("util_max_6m", F.max("utilization").over(rolling_six))
        .withColumn("atm_ratio_mean_3m", F.avg("atm_ratio").over(rolling))
        .withColumn("pay_cov_mean_3m", F.avg("payment_coverage").over(rolling))
        .withColumn("instalments_mean_6m", F.avg("_model_instalments").over(rolling_six))
        .withColumn("target_util_next", F.lead("utilization", 1).over(by_client))
        .withColumn("target_pay_cov_next", F.lead("payment_coverage", 1).over(by_client))
        .withColumn("_model_reverse_rank", F.row_number().over(by_client_desc))
        .withColumn("_model_month_count", F.count(F.lit(1)).over(Window.partitionBy("CLIENT_ID")))
    )
    snapshot = monthly.where(
        ((F.col("_model_month_count") > 1) & (F.col("_model_reverse_rank") == 2))
        | ((F.col("_model_month_count") == 1) & (F.col("_model_reverse_rank") == 1))
    ).select(
        "CLIENT_ID", *[F.col(name) for name in MODEL_CARD_FEATURES],
        F.when(F.col("_model_month_count") > 1, F.col("target_util_next"))
        .otherwise(F.lit(None).cast("double")).alias("target_util_next"),
        F.when(F.col("_model_month_count") > 1, F.col("target_pay_cov_next"))
        .otherwise(F.lit(None).cast("double")).alias("target_pay_cov_next"),
        F.lit(1.0).alias("_model_has_card"),
    )

    result = (
        static_df.join(snapshot, on="CLIENT_ID", how="left")
        .withColumn("has_card", F.coalesce(F.col("_model_has_card"), F.lit(0.0)))
        .drop("_model_has_card")
    )
    expected = {"CLIENT_ID", "NON_COMPLIANT_CONTRACT", "has_card", *MODEL_STATIC_FEATURES,
                *MODEL_CARD_FEATURES, "target_util_next", "target_pay_cov_next"}
    if set(result.columns) != expected or len(MODEL_STATIC_FEATURES) != 64 or len(MODEL_CARD_FEATURES) != 8:
        raise ValueError("La tabla de features no coincide con las dimensiones declaradas por el contrato ONNX")
    if "BEHAVIORAL_SCORING" in result.columns or "audit_only_BEHAVIORAL_SCORING" in result.columns:
        raise ValueError("BEHAVIORAL_SCORING no puede entrar en la matriz de entrenamiento/inferencia")
    return result


def build_behavioural_windows(behavioural_df: DataFrame) -> DataFrame:
    """Calcula ratios mensuales, ventanas móviles 3/6/12 observaciones y targets t+1."""
    if "DATE_PARSED" not in behavioural_df.columns:
        behavioural_df = parse_behavioural_dates(behavioural_df)

    balance_col = "CREDICT_CARD_BALANCE" if "CREDICT_CARD_BALANCE" in behavioural_df.columns else "CREDIT_CARD_BALANCE"
    result = (
        behavioural_df.withColumn("utilization", safe_div(balance_col, "CREDIT_CARD_LIMIT"))
        .withColumn("atm_ratio", safe_div("CREDIT_CARD_DRAWINGS_ATM", "CREDIT_CARD_DRAWINGS"))
        .withColumn("payment_coverage", safe_div("CREDIT_CARD_PAYMENT", balance_col))
    )

    win_order = Window.partitionBy("CLIENT_ID", "CONTRACT_ID").orderBy("DATE_PARSED")
    result = (
        result.withColumn("_obs_idx", F.row_number().over(win_order))
        .withColumn("utilization_t_plus_1", F.lead("utilization", 1).over(win_order))
        .withColumn("payment_coverage_t_plus_1", F.lead("payment_coverage", 1).over(win_order))
    )

    for months in (3, 6, 12):
        win_roll = win_order.rowsBetween(-months + 1, 0)
        for metric in ("utilization", "atm_ratio", "payment_coverage"):
            result = (
                result.withColumn(f"{metric}_mean_{months}m", F.avg(metric).over(win_roll))
                .withColumn(f"{metric}_max_{months}m", F.max(metric).over(win_roll))
                .withColumn(f"{metric}_std_{months}m", F.stddev_pop(metric).over(win_roll))
                .withColumn(
                    f"{metric}_slope_{months}m",
                    F.regr_slope(F.col(metric), F.col("_obs_idx")).over(win_roll),
                )
            )

    return result.drop("_obs_idx")


def build_temporal_trends(
    behavioural_df: DataFrame,
    client_df: DataFrame | None = None,
    id_col: str = "CLIENT_ID",
    target_col: str = "NON_COMPLIANT_CONTRACT",
) -> dict[str, Any]:
    """Agrega métricas conductuales mensuales (global y por cumplimiento contractual)."""
    if "DATE_PARSED" not in behavioural_df.columns:
        behavioural_df = parse_behavioural_dates(behavioural_df)

    df = behavioural_df.withColumn("month", F.date_format("DATE_PARSED", "yyyy-MM"))

    monthly = [
        row.asDict()
        for row in (
            df.groupBy("month")
            .agg(
                F.count("*").alias("observations"),
                F.avg("utilization").alias("utilization_mean"),
                F.avg("atm_ratio").alias("atm_ratio_mean"),
                F.avg("payment_coverage").alias("payment_coverage_mean"),
            )
            .orderBy("month")
            .collect()
        )
    ]

    monthly_by_target: list[dict[str, Any]] = []
    if client_df is not None and target_col in client_df.columns:
        targets = client_df.select(
            id_col, F.col(target_col).cast("int").alias("_observed_target")
        ).where(F.col("_observed_target").isin(0, 1))
        observed_by_month = (
            df.select(id_col, "month")
            .where(F.col("month").isNotNull())
            .distinct()
            .join(F.broadcast(targets), on=id_col, how="inner")
            .groupBy("month")
            .agg(
                F.countDistinct(id_col).alias("clients_with_behavior"),
                F.sum(F.when(F.col("_observed_target") == 1, 1).otherwise(0))
                .alias("observed_noncompliant_clients"),
            )
            .collect()
        )
        observed_lookup = {row["month"]: row.asDict() for row in observed_by_month}
        for row in monthly:
            observed = observed_lookup.get(row["month"])
            if observed is None:
                row["clients_with_behavior"] = 0
                row["observed_noncompliant_clients"] = 0
                row["observed_contract_noncompliance_rate"] = None
            else:
                client_count = int(observed["clients_with_behavior"])
                noncompliant_count = int(observed["observed_noncompliant_clients"])
                row["clients_with_behavior"] = client_count
                row["observed_noncompliant_clients"] = noncompliant_count
                row["observed_contract_noncompliance_rate"] = (
                    noncompliant_count / client_count if client_count else None
                )

        targets = client_df.select(id_col, target_col)
        monthly_by_target = [
            row.asDict()
            for row in (
                df.join(F.broadcast(targets), on=id_col, how="inner")
                .groupBy("month", target_col)
                .agg(
                    F.count("*").alias("observations"),
                    F.avg("utilization").alias("utilization_mean"),
                    F.avg("atm_ratio").alias("atm_ratio_mean"),
                    F.avg("payment_coverage").alias("payment_coverage_mean"),
                )
                .orderBy("month", target_col)
                .collect()
            )
        ]

    return {
        "source": "BEHAVIOURAL.csv",
        "date_column": "DATE",
        "date_format": "yyyy-MM-dd",
        "aggregation": "calendar month; behavioral signals averaged per source row",
        "monthly_noncompliance_rate": (
            "Unique active clients in each month with their static observed contract label; "
            "not a monthly delinquency event rate"
        ),
        "monthly": monthly,
        "monthly_by_target": monthly_by_target,
    }


def validate_gold_client(client_df: DataFrame, id_col: str, leakage_columns: list[str]) -> dict[str, int]:
    """Valida unicidad/no nulidad de CLIENT_ID y ausencia de fugas sin prefijo audit_only_."""
    unprefixed = [col for col in leakage_columns if col in client_df.columns]
    if unprefixed:
        raise ValueError(f"Variables con fuga sin prefijo audit_only_ en gold_client: {unprefixed}")

    stats = client_df.agg(
        F.count("*").alias("row_count"),
        F.count(id_col).alias("non_null_id_count"),
        F.countDistinct(id_col).alias("unique_id_count"),
    ).first().asDict()
    duplicates = stats["non_null_id_count"] - stats["unique_id_count"]
    if stats["non_null_id_count"] != stats["row_count"] or duplicates > 0:
        raise ValueError(
            f"gold_client debe tener {id_col} no nulo y único por fila ({stats})"
        )
    return {**stats, "duplicate_id_count": duplicates}


def _json_safe(value: Any) -> Any:
    """Convierte tipos de Spark/Python a primitivos JSON estrictos (sin NaN/Inf)."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value) if value.is_finite() else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Escribe un JSON UTF-8 estricto creando los directorios necesarios."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(_json_safe(payload), fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")


def write_gold_outputs(
    client_df: DataFrame,
    behavioural_df: DataFrame,
    quality_report: dict[str, Any],
    temporal_trends: dict[str, Any],
    config: dict[str, Any],
    model_features: DataFrame | None = None,
    write_behavioural: bool = True,
) -> dict[str, str]:
    """Valida y persiste las tablas Gold en Parquet y los reportes JSON en serving."""
    gold_dir = Path(config["paths"]["gold_dir"])
    serving_dir = Path(config["paths"]["serving_dir"])
    gold_dir.mkdir(parents=True, exist_ok=True)
    serving_dir.mkdir(parents=True, exist_ok=True)

    validate_gold_client(
        client_df,
        config["governance"]["id_col"],
        config["governance"].get("leakage_columns", ["BEHAVIORAL_SCORING"]),
    )

    paths = {
        "gold_client": str(gold_dir / "gold_client.parquet"),
        "gold_behavioural_windows": str(gold_dir / "gold_behavioural_windows.parquet"),
        "data_quality_report": str(serving_dir / "data_quality_report.json"),
        "temporal_trends": str(serving_dir / "temporal_trends.json"),
    }
    if model_features is not None:
        paths["gold_model_features"] = str(gold_dir / "gold_model_features.parquet")
    client_df.write.mode("overwrite").parquet(paths["gold_client"])
    if write_behavioural:
        behavioural_df.write.mode("overwrite").parquet(paths["gold_behavioural_windows"])
    if model_features is not None:
        model_features.write.mode("overwrite").parquet(paths["gold_model_features"])
    write_json(paths["data_quality_report"], quality_report)
    write_json(paths["temporal_trends"], temporal_trends)
    (gold_dir / "_finplus_schema_version").write_text(GOLD_SCHEMA_VERSION, encoding="utf-8")
    return paths


def run(config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Ejecuta el pipeline completo de la Capa 1."""
    config = load_config(config_path)
    gold_dir = Path(config["paths"]["gold_dir"])
    version_path = gold_dir / "_finplus_schema_version"
    if version_path.is_file():
        version_path.unlink()
    id_col = config["governance"]["id_col"]
    target_col = config["governance"]["target_col"]
    leakage_columns = config["governance"].get("leakage_columns", [])

    spark = create_spark()
    client_df = None
    behavioural_df = None
    gold_client = None
    gold_behavioural = None
    gold_model_features = None
    try:
        client_df = read_csv_with_schema(spark, config["paths"]["client_csv"], CLIENT_SCHEMA).cache()
        behavioural_raw = read_csv_with_schema(spark, config["paths"]["behavioural_csv"], BEHAVIOURAL_SCHEMA)
        behavioural_df = parse_behavioural_dates(behavioural_raw).cache()

        quality_report = audit_quality(client_df, behavioural_df, config)

        present_leakage = [col for col in leakage_columns if col in client_df.columns]
        gold_client = build_gold_client(client_df, behavioural_df, id_col=id_col, leakage_columns=leakage_columns).cache()
        quality_report["leakage_audit"] = {
            "source_columns_detected": present_leakage,
            "audit_only_columns_preserved": [f"audit_only_{col}" for col in present_leakage],
            "leakage_columns_remaining_unprefixed": [col for col in leakage_columns if col in gold_client.columns],
            "has_card_cohort_available": "has_card" in gold_client.columns,
        }

        gold_behavioural = build_behavioural_windows(behavioural_df)
        gold_model_features = build_model_features(gold_client, behavioural_df)
        quality_report["model_features"] = {
            "static_feature_count": len(MODEL_STATIC_FEATURES),
            "behavioural_feature_count": len(MODEL_CARD_FEATURES),
            "input_artifact": "gold_model_features.parquet",
            "behavioural_targets": "next observed month only; null when no future observation exists",
            "leakage_excluded": "BEHAVIORAL_SCORING",
        }

        gold_dir = Path(config["paths"]["gold_dir"])
        gold_behav_path = gold_dir / "gold_behavioural_windows.parquet"
        gold_dir.mkdir(parents=True, exist_ok=True)
        gold_behavioural.write.mode("overwrite").parquet(str(gold_behav_path))

        gold_behavioural_for_trends = spark.read.parquet(str(gold_behav_path))
        temporal_trends = build_temporal_trends(
            gold_behavioural_for_trends, client_df=gold_client, id_col=id_col, target_col=target_col
        )
        output_paths = write_gold_outputs(
            gold_client, gold_behavioural_for_trends, quality_report, temporal_trends, config,
            model_features=gold_model_features,
            write_behavioural=False,
        )

        cohort_counts = {
            row["has_card"]: row["count"]
            for row in gold_client.groupBy("has_card").count().collect()
        }
        LOGGER.info(
            "Auditoría OK: clientes=%d, behavioural=%d, cobertura=%.2f%%, fechas_inválidas=%d",
            quality_report["row_counts"]["client"],
            quality_report["row_counts"]["behavioural"],
            quality_report["identifiers"]["client_to_behavioural_coverage"] * 100,
            quality_report["behavioural_date"]["invalid_count"],
        )
        LOGGER.info(
            "Cohorte tarjeta: has_card=%d, sin_tarjeta=%d",
            cohort_counts.get(True, 0),
            cohort_counts.get(False, 0),
        )
        LOGGER.info("Capa 1 completada. Artefactos: %s", output_paths)
    finally:
        for df in (gold_model_features, gold_behavioural, gold_client, behavioural_df, client_df):
            if df is not None:
                df.unpersist()
        spark.stop()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
