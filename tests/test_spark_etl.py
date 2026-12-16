"""Tests for the initial ETL runtime setup."""

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
JOB_PATH = ROOT / "jobs" / "01_spark_etl.py"


@pytest.fixture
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
