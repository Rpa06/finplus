"""Tests unitarios de la Capa 1 (jobs/01_spark_etl.py)."""

import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JOB_PATH = ROOT / "jobs" / "01_spark_etl.py"


@pytest.fixture(scope="module")
def etl():
    spec = importlib.util.spec_from_file_location("finplus_spark_etl", JOB_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def spark(etl):
    session = etl.create_spark("finplus-etl-tests")
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


def test_config_and_typed_schemas(etl):
    config = etl.load_config()
    assert config["paths"]["client_csv"] == "data/raw/CLIENTS.csv"
    assert config["paths"]["behavioural_csv"] == "data/raw/BEHAVIOURAL.csv"
    assert config["governance"]["leakage_columns"] == ["BEHAVIORAL_SCORING"]

    # Los esquemas son explícitos y tipados (no todo StringType)
    assert len(etl.CLIENT_SCHEMA.fields) == 45
    assert etl.CLIENT_SCHEMA["NON_COMPLIANT_CONTRACT"].dataType.simpleString() == "int"
    assert etl.CLIENT_SCHEMA["TOTAL_INCOME"].dataType.simpleString() == "double"
    assert etl.CLIENT_SCHEMA["CLIENT_ID"].dataType.simpleString() == "string"

    assert len(etl.BEHAVIOURAL_SCHEMA.fields) == 14
    assert etl.BEHAVIOURAL_SCHEMA["CREDICT_CARD_BALANCE"].dataType.simpleString() == "double"
    assert etl.BEHAVIOURAL_SCHEMA["NUMBER_DRAWINGS"].dataType.simpleString() == "int"
    assert etl.BEHAVIOURAL_SCHEMA["DATE"].dataType.simpleString() == "string"


def test_read_csv_with_schema_rejects_missing_file(etl, spark, tmp_path):
    with pytest.raises(FileNotFoundError, match="No se encontró el CSV requerido"):
        etl.read_csv_with_schema(spark, tmp_path / "missing.csv", etl.CLIENT_SCHEMA)


def test_parse_behavioural_dates_and_audit(etl, spark):
    client_df = spark.createDataFrame(
        [
            ("c1", 0, 100.0, 1000.0, 50.0, 0.4, 0.8, 0.7, 100.0, 10.0, 2.0, 0.0, 1.0, 1.0, 0.0),
            ("c2", 1, 200.0, 2000.0, 100.0, None, 0.5, 0.6, 200.0, 20.0, 2.0, 1.0, 1.0, 0.0, 0.0),
            ("c2", 2, 50.0, 500.0, 25.0, 0.2, 0.3, 0.4, 50.0, 5.0, 2.0, 0.0, 1.0, 0.0, 0.0),
            (None, 0, 80.0, 800.0, 40.0, 0.1, 0.2, 0.3, 80.0, 8.0, 1.0, 0.0, 1.0, 0.0, 0.0),
        ],
        [
            "CLIENT_ID",
            "NON_COMPLIANT_CONTRACT",
            "AMOUNT_PRODUCT",
            "TOTAL_INCOME",
            "INSTALLMENT",
            "REACTIVE_SCORING",
            "PROACTIVE_SCORING",
            "BEHAVIORAL_SCORING",
            "JOB_SENIORITY",
            "LAST_UPDATE",
            "NUM_PREVIOUS_LOAN_APP",
            "NUM_STATUS_ANNULLED",
            "NUM_STATUS_AUTHORIZED",
            "NUM_STATUS_DENIED",
            "NUM_STATUS_NOT_USED",
        ],
    )
    behav_df = spark.createDataFrame(
        [
            ("c2", "k1", "2021-08-31"),
            ("c2", "k1", "2021-08-31"),
            ("c3", "k2", "fecha-mala"),
        ],
        ["CLIENT_ID", "CONTRACT_ID", "DATE"],
    )
    config = {
        "paths": {"client_csv": "CLIENTS.csv", "behavioural_csv": "BEHAVIOURAL.csv"},
        "governance": {"id_col": "CLIENT_ID", "target_col": "NON_COMPLIANT_CONTRACT"},
    }

    report = etl.audit_quality(client_df, behav_df, config)

    assert report["identifiers"]["client_duplicate_rows"] == 1
    assert report["identifiers"]["client_null_rows"] == 1
    assert report["identifiers"]["matched_unique_clients"] == 1
    assert report["identifiers"]["orphan_behavioural_clients"] == 1
    assert report["identifiers"]["behavioural_duplicate_client_contract_date_keys"] == 1
    assert report["target"]["invalid_or_missing_count"] == 1
    assert report["behavioural_date"]["invalid_count"] == 1
    assert report["behavioural_date"]["minimum_date"].isoformat() == "2021-08-31"
    assert report["previous_loan_status_mismatch_rows"] == 1
    assert report["numeric_profiles"]["REACTIVE_SCORING"]["missing_count"] == 1


def test_build_gold_client_features_cohort_and_leakage(etl, spark):
    client_df = spark.createDataFrame(
        [
            ("c1", 100.0, 1000.0, 3.0, 10.0, 500.0, 1000.0, 0.8, 0.6, 0.9),
            ("c2", 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, None, 0.7),
            ("c3", 20.0, 500.0, 1.0, 2.0, 100.0, 200.0, None, None, 0.5),
        ],
        [
            "CLIENT_ID",
            "INSTALLMENT",
            "TOTAL_INCOME",
            "NUM_STATUS_DENIED",
            "NUM_PREVIOUS_LOAN_APP",
            "LOAN_CREDIT_GRANTED_SUM",
            "LOAN_APPLICATION_AMOUNT_SUM",
            "PROACTIVE_SCORING",
            "REACTIVE_SCORING",
            "BEHAVIORAL_SCORING",
        ],
    )
    behav_df = spark.createDataFrame([("c1",), ("c1",), ("c9",)], ["CLIENT_ID"])

    result = etl.build_gold_client(client_df, behav_df, leakage_columns=["BEHAVIORAL_SCORING"])
    rows = {r["CLIENT_ID"]: r for r in result.collect()}

    assert "BEHAVIORAL_SCORING" not in result.columns
    assert "audit_only_BEHAVIORAL_SCORING" in result.columns

    assert rows["c1"]["has_card"] is True
    assert rows["c1"]["dti_ratio"] == pytest.approx(0.1)
    assert rows["c1"]["denial_rate"] == pytest.approx(0.3)
    assert rows["c1"]["credit_grant_ratio"] == pytest.approx(0.5)
    assert rows["c1"]["combined_scoring"] == pytest.approx(0.72)

    # División por cero -> null, y missing REACTIVE_SCORING no anula PROACTIVE_SCORING
    assert rows["c2"]["has_card"] is False
    assert rows["c2"]["dti_ratio"] is None
    assert rows["c2"]["denial_rate"] is None
    assert rows["c2"]["credit_grant_ratio"] is None
    assert rows["c2"]["combined_scoring"] == pytest.approx(0.4)

    assert rows["c3"]["combined_scoring"] is None


def test_build_behavioural_windows_ratios_rollups_and_lead(etl, spark):
    source = spark.createDataFrame(
        [
            ("c1", "k1", "2024-01-31", 100.0, 1000.0, 20.0, 100.0, 50.0),
            ("c1", "k1", "2024-02-29", 200.0, 1000.0, 30.0, 100.0, 100.0),
            ("c1", "k1", "2024-03-31", 300.0, 1000.0, 40.0, 100.0, 150.0),
            ("c1", "k1", "2024-04-30", 400.0, 1000.0, 50.0, 100.0, 200.0),
            ("c1", "k2", "2024-01-31", 500.0, 0.0, 10.0, 0.0, 250.0),
        ],
        [
            "CLIENT_ID",
            "CONTRACT_ID",
            "DATE",
            "CREDICT_CARD_BALANCE",
            "CREDIT_CARD_LIMIT",
            "CREDIT_CARD_DRAWINGS_ATM",
            "CREDIT_CARD_DRAWINGS",
            "CREDIT_CARD_PAYMENT",
        ],
    )

    rows = {(r["CONTRACT_ID"], r["DATE"]): r for r in etl.build_behavioural_windows(source).collect()}

    april = rows[("k1", "2024-04-30")]
    march = rows[("k1", "2024-03-31")]
    k2 = rows[("k2", "2024-01-31")]

    assert april["utilization"] == pytest.approx(0.4)
    assert april["atm_ratio"] == pytest.approx(0.5)
    assert april["payment_coverage"] == pytest.approx(0.5)
    assert april["utilization_mean_3m"] == pytest.approx(0.3)
    assert april["utilization_max_3m"] == pytest.approx(0.4)
    assert april["utilization_slope_3m"] == pytest.approx(0.1)
    assert april["utilization_mean_12m"] == pytest.approx(0.25)
    assert march["utilization_t_plus_1"] == pytest.approx(0.4)
    assert march["payment_coverage_t_plus_1"] == pytest.approx(0.5)

    # Denominadores cero -> null (no ceros inventados)
    assert k2["utilization"] is None
    assert k2["atm_ratio"] is None
    assert k2["payment_coverage"] == pytest.approx(0.5)
    assert k2["utilization_t_plus_1"] is None


def test_build_temporal_trends_global_and_by_target(etl, spark):
    behav_df = spark.createDataFrame(
        [
            ("c1", "2024-02-01", 0.4, 0.2, 0.5),
            ("c1", "2024-01-15", 0.2, 0.1, 0.3),
            ("c2", "2024-02-20", 0.8, 0.6, 0.1),
        ],
        ["CLIENT_ID", "DATE", "utilization", "atm_ratio", "payment_coverage"],
    )
    client_df = spark.createDataFrame([("c1", 0), ("c2", 1)], ["CLIENT_ID", "NON_COMPLIANT_CONTRACT"])

    trends = etl.build_temporal_trends(behav_df, client_df=client_df)

    assert [r["month"] for r in trends["monthly"]] == ["2024-01", "2024-02"]
    assert trends["monthly"][1]["utilization_mean"] == pytest.approx(0.6)
    monthly = {row["month"]: row for row in trends["monthly"]}
    assert monthly["2024-01"]["observed_contract_noncompliance_rate"] == pytest.approx(0.0)
    assert monthly["2024-02"]["observed_noncompliant_clients"] == 1
    assert monthly["2024-02"]["observed_contract_noncompliance_rate"] == pytest.approx(0.5)
    by_target = {(r["month"], r["NON_COMPLIANT_CONTRACT"]): r for r in trends["monthly_by_target"]}
    assert by_target[("2024-02", 0)]["utilization_mean"] == pytest.approx(0.4)
    assert by_target[("2024-02", 1)]["utilization_mean"] == pytest.approx(0.8)


def test_build_model_features_and_mask_missing_future_behavior(etl, spark):
    categorical_features = {
        f"{source}_{category}"
        for source, categories in etl.MODEL_CATEGORICAL_FEATURES.items()
        for category in categories
    }
    engineered = {
        "dti_ratio", "product_to_income", "denial_rate", "approval_rate",
        "credit_grant_ratio", "combined_scoring",
    }
    base_columns = [
        name for name in etl.MODEL_STATIC_FEATURES
        if name not in categorical_features and name not in engineered
    ]
    first_client = {name: 0.0 for name in base_columns}
    first_client.update(
        {
            "CLIENT_ID": "c1",
            "NON_COMPLIANT_CONTRACT": 0,
            "has_card": True,
            "TOTAL_INCOME": 1000.0,
            "AMOUNT_PRODUCT": 400.0,
            "INSTALLMENT": 100.0,
            "NUM_PREVIOUS_LOAN_APP": 4.0,
            "NUM_STATUS_DENIED": 2.0,
            "NUM_STATUS_AUTHORIZED": 2.0,
            "PROACTIVE_SCORING": 0.8,
            "REACTIVE_SCORING": None,
            "NAME_PRODUCT_TYPE": "PRODUCT 1",
            "OCCUPATION": "Payroll",
            "MARITAL_STATUS": "Single",
            "EDUCATION": "Secondary",
            "HOME_SITUATION": "House",
            "audit_only_BEHAVIORAL_SCORING": 0.99,
        }
    )
    second_client = dict(first_client)
    second_client.update(
        {
            "CLIENT_ID": "c2",
            "NON_COMPLIANT_CONTRACT": 1,
            "has_card": False,
            "NAME_PRODUCT_TYPE": "PRODUCT 2",
            "OCCUPATION": "Students",
            "MARITAL_STATUS": "Married",
            "REACTIVE_SCORING": 0.5,
            "EDUCATION": "Primary School",
            "HOME_SITUATION": "Rented apartment",
        }
    )
    third_client = dict(first_client)
    third_client.update({"CLIENT_ID": "c3", "NON_COMPLIANT_CONTRACT": 0})
    client_df = spark.createDataFrame([first_client, second_client, third_client])
    behavioural_df = spark.createDataFrame(
        [
            ("c1", "2024-01-31", 100.0, 1000.0, 20.0, 100.0, 50.0, 1.0),
            ("c1", "2024-02-29", 200.0, 1000.0, 30.0, 100.0, 100.0, 2.0),
            ("c1", "2024-03-31", 600.0, 1000.0, 40.0, 100.0, 300.0, 3.0),
            ("c3", "2024-03-31", 500.0, 1000.0, 30.0, 100.0, 250.0, 1.0),
        ],
        [
            "CLIENT_ID", "DATE", "CREDICT_CARD_BALANCE", "CREDIT_CARD_LIMIT",
            "CREDIT_CARD_DRAWINGS_ATM", "CREDIT_CARD_DRAWINGS", "CREDIT_CARD_PAYMENT",
            "NUMBER_INSTALMENTS",
        ],
    )

    result = etl.build_model_features(client_df, behavioural_df)
    assert len(etl.MODEL_STATIC_FEATURES) == 64
    assert len(etl.MODEL_CARD_FEATURES) == 8
    assert result.columns[2:66] == list(etl.MODEL_STATIC_FEATURES)
    assert result.columns[66:74] == list(etl.MODEL_CARD_FEATURES)
    assert "BEHAVIORAL_SCORING" not in result.columns
    assert "audit_only_BEHAVIORAL_SCORING" not in result.columns

    rows = {row["CLIENT_ID"]: row.asDict() for row in result.collect()}
    c1 = rows["c1"]
    assert c1["dti_ratio"] == pytest.approx(0.1)
    assert c1["product_to_income"] == pytest.approx(0.4)
    assert c1["denial_rate"] == pytest.approx(0.5)
    assert c1["approval_rate"] == pytest.approx(0.5)
    assert c1["credit_grant_ratio"] == pytest.approx(0.0)
    assert c1["combined_scoring"] == pytest.approx(0.8)
    assert c1["NAME_PRODUCT_TYPE_PRODUCT 1"] == pytest.approx(1.0)
    assert c1["OCCUPATION_Payroll"] == pytest.approx(1.0)
    assert c1["utilization"] == pytest.approx(0.2)
    assert c1["util_mean_3m"] == pytest.approx(0.15)
    assert c1["util_max_6m"] == pytest.approx(0.2)
    assert c1["atm_ratio"] == pytest.approx(0.3)
    assert c1["atm_ratio_mean_3m"] == pytest.approx(0.25)
    assert c1["payment_coverage"] == pytest.approx(0.5)
    assert c1["pay_cov_mean_3m"] == pytest.approx(0.5)
    assert c1["instalments_mean_6m"] == pytest.approx(1.5)
    assert c1["target_util_next"] == pytest.approx(0.6)
    assert c1["target_pay_cov_next"] == pytest.approx(0.5)
    assert c1["has_card"] == pytest.approx(1.0)

    assert rows["c2"]["has_card"] == pytest.approx(0.0)
    assert rows["c2"]["utilization"] is None
    assert rows["c2"]["target_util_next"] is None
    assert rows["c3"]["has_card"] == pytest.approx(1.0)
    assert rows["c3"]["target_util_next"] is None
    assert rows["c3"]["target_pay_cov_next"] is None


def test_validate_and_write_gold_outputs(etl, spark, tmp_path):
    valid = spark.createDataFrame([("c1", True, 0.8)], ["CLIENT_ID", "has_card", "audit_only_BEHAVIORAL_SCORING"])
    behav = spark.createDataFrame([("c1", "k1", "2024-01-31", 0.1)], ["CLIENT_ID", "CONTRACT_ID", "DATE", "utilization"])
    config = {
        "paths": {"gold_dir": str(tmp_path / "gold"), "serving_dir": str(tmp_path / "serving")},
        "governance": {"id_col": "CLIENT_ID", "leakage_columns": ["BEHAVIORAL_SCORING"]},
    }

    paths = etl.write_gold_outputs(
        valid,
        behav,
        {"date": date(2024, 1, 1)},
        {"monthly": [{"month": "2024-01", "mean": float("nan")}]},
        config,
    )
    assert spark.read.parquet(paths["gold_client"]).count() == 1
    assert spark.read.parquet(paths["gold_behavioural_windows"]).count() == 1
    assert json.loads(Path(paths["data_quality_report"]).read_text("utf-8"))["date"] == "2024-01-01"
    assert json.loads(Path(paths["temporal_trends"]).read_text("utf-8"))["monthly"][0]["mean"] is None

    duplicate = spark.createDataFrame([("c1",), ("c1",)], ["CLIENT_ID"])
    with pytest.raises(ValueError, match="no nulo y único"):
        etl.validate_gold_client(duplicate, "CLIENT_ID", [])

    unsafe = spark.createDataFrame([("c1", 0.9)], ["CLIENT_ID", "BEHAVIORAL_SCORING"])
    with pytest.raises(ValueError, match="sin prefijo audit_only"):
        etl.validate_gold_client(unsafe, "CLIENT_ID", ["BEHAVIORAL_SCORING"])
