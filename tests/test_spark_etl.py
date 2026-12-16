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

    assert config["paths"]["client_csv"] == "data/raw/CLIENT.CSV"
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
