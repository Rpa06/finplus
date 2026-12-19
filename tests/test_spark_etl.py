"""Tests for the initial ETL runtime setup."""

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
JOB_PATH = ROOT / "jobs" / "01_spark_etl.py"


@pytest.fixture(scope="module")
def etl_module():
    pytest.importorskip("yaml")
    spec = importlib.util.spec_from_file_location("finplus_spark_etl", JOB_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_config_reads_project_settings(etl_module):
    config = etl_module.load_config()

    assert config["paths"]["client_csv"] == "data/raw/CLIENTS.csv"
    assert config["paths"]["behavioural_csv"] == "data/raw/BEHAVIOURAL.csv"
    assert config["reproducibility"]["random_seed"] == 2026


def test_build_spark_sets_expected_session_options(etl_module, monkeypatch):
    pytest.importorskip("pyspark")
    calls = []

    class FakeSession:
        def stop(self):
            calls.append(("stop",))

    class Builder:
        def appName(self, value):
            calls.append(("appName", value))
            return self

        def config(self, key, value):
            calls.append((key, value))
            return self

        def getOrCreate(self):
            calls.append(("getOrCreate",))
            return FakeSession()

    import pyspark.sql

    monkeypatch.setattr(pyspark.sql.SparkSession, "builder", Builder())
    spark = etl_module.build_spark("test-etl")
    spark.stop()

    assert ("appName", "test-etl") in calls
    assert ("spark.sql.session.timeZone", "UTC") in calls
    assert ("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS") in calls
    assert ("getOrCreate",) in calls
    assert ("stop",) in calls


def test_build_csv_schema_uses_explicit_string_fields(etl_module, tmp_path):
    pytest.importorskip("pyspark")
    csv_path = tmp_path / "source.csv"
    csv_path.write_text("CLIENT_ID,DATE,AMOUNT_PRODUCT\n001,31/12/24,125.5\n", encoding="utf-8")

    schema = etl_module.build_csv_schema(csv_path)

    assert schema.fieldNames() == ["CLIENT_ID", "DATE", "AMOUNT_PRODUCT"]
    assert all(field.dataType.simpleString() == "string" for field in schema.fields)
    assert schema["CLIENT_ID"].nullable is True


def test_build_csv_schema_rejects_missing_file(etl_module, tmp_path):
    with pytest.raises(FileNotFoundError, match="No se encontró el CSV requerido"):
        etl_module.build_csv_schema(tmp_path / "missing.csv")


@pytest.mark.parametrize(
    "header",
    ["", ",DATE", "CLIENT_ID,CLIENT_ID"],
)
def test_build_csv_schema_rejects_invalid_header(etl_module, tmp_path, header):
    csv_path = tmp_path / "invalid.csv"
    csv_path.write_text(header + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        etl_module.build_csv_schema(csv_path)


def test_read_explicit_csv_uses_strict_options(etl_module, tmp_path):
    csv_path = tmp_path / "source.csv"
    csv_path.write_text("CLIENT_ID\n001\n", encoding="utf-8")
    calls = []

    class Reader:
        def option(self, key, value):
            calls.append(("option", key, value))
            return self

        def schema(self, value):
            calls.append(("schema", value))
            return self

        def csv(self, value):
            calls.append(("csv", value))
            return "loaded-dataframe"

    class FakeSpark:
        read = Reader()

    result = etl_module.read_explicit_csv(FakeSpark(), csv_path, "explicit-schema")

    assert result == "loaded-dataframe"
    assert ("option", "header", "true") in calls
    assert ("option", "inferSchema", "false") in calls
    assert ("option", "enforceSchema", "false") in calls
    assert ("option", "mode", "FAILFAST") in calls
    assert ("schema", "explicit-schema") in calls
    assert ("csv", str(csv_path)) in calls


@pytest.fixture(scope="module")
def spark_session(etl_module):
    pytest.importorskip("pyspark")
    spark = etl_module.build_spark("finplus-etl-quality-tests")
    spark.sparkContext.setLogLevel("ERROR")
    yield spark
    spark.stop()


def test_normalize_behavioural_dates_preserves_source_and_parses_iso(
    etl_module, spark_session
):
    source = spark_session.createDataFrame(
        [("2024-12-31",), ("not-a-date",), (None,)], ["DATE"]
    )

    rows = etl_module.normalize_behavioural_dates(source).collect()

    assert rows[0]["DATE"] == "2024-12-31"
    assert str(rows[0]["DATE_PARSED"]) == "2024-12-31"
    assert rows[1]["DATE_PARSED"] is None
    assert rows[2]["DATE_PARSED"] is None


def test_audit_source_quality_reports_duplicates_coverage_and_invalid_data(
    etl_module, spark_session
):
    client_df = spark_session.createDataFrame(
        [
            ("c1", "0", "100.0", "2024.5", "1.0", "2.0"),
            ("c2", "1", "200.0", "2023.0", "2.0", "3.0"),
            ("c2", "2", "bad", "2022.0", "3.0", "4.0"),
            (None, "0", "50.0", "2020.0", "1.0", "1.0"),
        ],
        [
            "CLIENT_ID",
            "NON_COMPLIANT_CONTRACT",
            "AMOUNT_PRODUCT",
            "TOTAL_INCOME",
            "REACTIVE_SCORING",
            "PROACTIVE_SCORING",
        ],
    )
    behavioural_df = spark_session.createDataFrame(
        [("c2", "contract-1", "2024-12-31"), ("c3", "contract-2", "bad-date")],
        ["CLIENT_ID", "CONTRACT_ID", "DATE"],
    )
    config = {
        "governance": {"id_col": "CLIENT_ID", "target_col": "NON_COMPLIANT_CONTRACT"}
    }

    report = etl_module.audit_source_quality(client_df, behavioural_df, config)

    assert report["identifiers"]["client_duplicate_rows"] == 1
    assert report["identifiers"]["client_null_rows"] == 1
    assert report["identifiers"]["matched_unique_clients"] == 1
    assert report["target"]["invalid_or_missing_count"] == 1
    assert report["numeric_profiles"]["AMOUNT_PRODUCT"]["invalid_count"] == 1
    assert report["behavioural_date"]["invalid_count"] == 1
    assert report["behavioural_date"]["minimum_date"].isoformat() == "2024-12-31"


def test_audit_requires_configured_identifiers_and_target(etl_module, spark_session):
    client_df = spark_session.createDataFrame([("c1",)], ["CLIENT_ID"])
    behavioural_df = spark_session.createDataFrame([("c1",)], ["CLIENT_ID"])

    with pytest.raises(ValueError, match="variable objetivo"):
        etl_module.audit_source_quality(
            client_df,
            behavioural_df,
            {"governance": {"id_col": "CLIENT_ID", "target_col": "NON_COMPLIANT_CONTRACT"}},
        )


def test_add_static_features_creates_admission_features(etl_module, spark_session):
    client_df = spark_session.createDataFrame(
        [
            ("100.0", "1000.0", "3", "7", "0.8", "0.6"),
            ("50.0", "0", "0", "0", "0.4", None),
        ],
        [
            "INSTALLMENT",
            "TOTAL_INCOME",
            "NUM_STATUS_DENIED",
            "NUM_STATUS_AUTHORIZED",
            "PROACTIVE_SCORING",
            "REACTIVE_SCORING",
        ],
    )

    result = etl_module.add_static_features(client_df).collect()

    assert abs(result[0]["dti_ratio"] - 0.1) < 1e-9
    assert abs(result[0]["denial_rate"] - 0.3) < 1e-9
    assert abs(result[0]["credit_grant_ratio"] - 0.7) < 1e-9
    assert abs(result[0]["combined_scoring"] - 0.72) < 1e-9
    assert result[1]["dti_ratio"] is None
    assert result[1]["denial_rate"] is None
    assert result[1]["credit_grant_ratio"] is None


def test_add_card_cohort_marks_coverage_without_card_imputation(etl_module, spark_session):
    client_df = spark_session.createDataFrame(
        [("c1",), ("c2",), (None,)], ["CLIENT_ID"]
    )
    behavioural_df = spark_session.createDataFrame(
        [("c1",), ("c1",), ("c3",)], ["CLIENT_ID"]
    )

    result = etl_module.add_card_cohort(client_df, behavioural_df).collect()

    rows = {row["CLIENT_ID"]: row["has_card"] for row in result if row["CLIENT_ID"] is not None}
    assert rows == {"c1": True, "c2": False}


def test_isolate_leakage_preserves_only_audit_prefixed_column(etl_module, spark_session):
    client_df = spark_session.createDataFrame(
        [("c1", "0.75", "0.6")],
        ["CLIENT_ID", "BEHAVIORAL_SCORING", "combined_scoring"],
    )

    result = etl_module.isolate_leakage(client_df, ["BEHAVIORAL_SCORING"])

    assert "BEHAVIORAL_SCORING" not in result.columns
    assert "audit_only_BEHAVIORAL_SCORING" in result.columns
    assert "combined_scoring" in result.columns


def test_behavioural_windows_compute_ratios_rollups_and_t_plus_1(etl_module, spark_session):
    source = spark_session.createDataFrame(
        [
            ("c1", "k1", "2024-01-31", "100", "1000", "20", "100", "50"),
            ("c1", "k1", "2024-02-29", "200", "1000", "30", "100", "100"),
            ("c1", "k1", "2024-03-31", "300", "1000", "40", "100", "150"),
            ("c1", "k1", "2024-04-30", "400", "1000", "50", "100", "200"),
            ("c1", "k2", "2024-01-31", "500", "1000", "10", "100", "250"),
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

    rows = {
        (row["CONTRACT_ID"], row["DATE"]): row
        for row in etl_module.build_behavioural_windows(source).collect()
    }
    april = rows[("k1", "2024-04-30")]
    march = rows[("k1", "2024-03-31")]
    january_k1 = rows[("k1", "2024-01-31")]
    january_k2 = rows[("k2", "2024-01-31")]

    assert abs(april["utilization"] - 0.4) < 1e-9
    assert abs(april["atm_ratio"] - 0.5) < 1e-9
    assert abs(april["payment_coverage"] - 0.5) < 1e-9
    assert abs(april["utilization_mean_3m"] - 0.3) < 1e-9
    assert abs(april["utilization_max_3m"] - 0.4) < 1e-9
    assert abs(april["utilization_slope_3m"] - 0.1) < 1e-9
    assert abs(march["utilization_t_plus_1"] - 0.4) < 1e-9
    assert abs(march["payment_coverage_t_plus_1"] - 0.5) < 1e-9
    assert january_k1["utilization_t_plus_1"] == pytest.approx(0.2)
    assert january_k2["utilization_t_plus_1"] is None
    assert april["utilization_mean_12m"] == pytest.approx(0.25)


def test_behavioural_ratios_keep_zero_denominators_null(etl_module, spark_session):
    source = spark_session.createDataFrame(
        [("c1", "k1", "2024-01-31", "100", "0", "10", "0", "5")],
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

    row = etl_module.add_behavioural_ratios(source).first()

    assert row["utilization"] is None
    assert row["atm_ratio"] is None
    assert row["payment_coverage"] == pytest.approx(0.05)


def test_build_temporal_trends_returns_sorted_monthly_summary(etl_module, spark_session):
    source = spark_session.createDataFrame(
        [
            ("2024-02-01", 0.4, 0.2, 0.5),
            ("2024-01-15", 0.2, 0.1, 0.3),
            ("2024-02-20", 0.6, 0.4, 0.7),
        ],
        ["DATE", "utilization", "atm_ratio", "payment_coverage"],
    )

    report = etl_module.build_temporal_trends(source)

    assert [row["month"] for row in report["monthly"]] == ["2024-01", "2024-02"]
    assert report["monthly"][0]["observations"] == 1
    assert report["monthly"][1]["observations"] == 2
    assert report["monthly"][1]["utilization_mean"] == pytest.approx(0.5)


def test_write_gold_outputs_creates_parquet_and_json(etl_module, spark_session, tmp_path):
    client_df = spark_session.createDataFrame(
        [("c1", True, "0.8")], ["CLIENT_ID", "has_card", "audit_only_BEHAVIORAL_SCORING"]
    )
    behavioural_df = spark_session.createDataFrame(
        [("c1", "k1", "2024-01-31", 0.1)],
        ["CLIENT_ID", "CONTRACT_ID", "DATE", "utilization"],
    )
    config = {"paths": {"gold_dir": str(tmp_path / "gold"), "serving_dir": str(tmp_path / "serving")}}
