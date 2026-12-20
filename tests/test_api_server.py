"""Tests de resumen EDA y consulta de clientes."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SERVER_PATH = ROOT / "app" / "server.py"


@pytest.fixture(scope="module")
def server_module():
    spec = importlib.util.spec_from_file_location("finplus_api_server", SERVER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _portfolio():
    return [
        {
            "id": "C1", "target": 1, "product": "PRODUCT 1", "occupation": "Payroll",
            "sector": "0001",
            "digital": 1, "has_card": True, "amount": 10000.0, "income": 3000.0,
            "installment": 450.0, "age": 42, "p": 0.4, "utilization": 0.8,
            "atm_ratio": 0.3, "payment_coverage": 0.7,
        },
        {
            "id": "C2", "target": 0, "product": "PRODUCT 2", "occupation": "Students",
            "sector": "0002",
            "digital": 0, "has_card": False, "amount": 5000.0, "income": 1200.0,
            "installment": 150.0, "age": 22, "p": 0.1, "utilization": None,
            "atm_ratio": None, "payment_coverage": None,
        },
    ]


def test_summary_filters_and_eda_charts(server_module, tmp_path):
    (tmp_path / "scored_portfolio.json").write_text(json.dumps(_portfolio()), encoding="utf-8")
    (tmp_path / "model_metrics.json").write_text(
        json.dumps({"model_name": "Lite", "model": {"pr_auc": 0.2}}), encoding="utf-8"
    )
    store = server_module.PortfolioStore(tmp_path)

    summary = store.summary({"product": ["PRODUCT 1"]})
    charts = store.charts({})
    result = store.clients({"cohort": ["without_card"], "limit": ["10"]})
    multi_result = store.filter_portfolio({
        "product": ["PRODUCT 1", "PRODUCT 2"],
        "occupation": ["Payroll", "Students"],
        "digital": ["1", "0"],
        "cohort": ["with_card", "without_card"],
    })

    assert summary["tasa_incumplimiento_observada"] == 1.0
    assert summary["importe_contratos_incumplidos"] == 10000.0
    assert summary["scoring_available"] is True
    assert summary["model_metrics"]["pr_auc"] == 0.2
    assert charts["by_product"][0]["label"] == "PRODUCT 1"
    assert charts["by_age"][0]["label"] in {"<25", "35–44"}
    sectors = {row["label"]: row for row in charts["by_sector"]}
    contributions = {row["label"]: row for row in charts["by_sector_contribution"]}
    assert sectors["0001"]["positive_count"] == 1
    assert sectors["0001"]["count"] == 1
    assert contributions["0001"]["positive_share"] == 1.0
    assert contributions["0002"]["positive_share"] == 0.0
    assert result["total"] == 1
    assert result["clients"][0]["id"] == "C2"
    assert {row["id"] for row in multi_result} == {"C1", "C2"}
    assert store.client("C1")["income"] == 3000.0


def test_observed_only_fallback_never_claims_a_score(server_module, tmp_path):
    raw_clients = tmp_path / "CLIENTS.csv"
    raw_clients.write_text(
        "CLIENT_ID,NON_COMPLIANT_CONTRACT,NAME_PRODUCT_TYPE,OCCUPATION,EMPLOYER_ORGANIZATION_TYPE,DIGITAL_CLIENT,AMOUNT_PRODUCT,TOTAL_INCOME,INSTALLMENT,AGE_IN_YEARS\n"
        "C1,1,PRODUCT 1,Payroll,0001,1,10000,3000,450,42\n"
        "C2,0,PRODUCT 2,Students,0002,0,5000,1200,150,22\n",
        encoding="utf-8",
    )
    store = server_module.PortfolioStore(tmp_path / "serving", raw_clients_path=raw_clients)

    summary = store.summary({})
    charts = store.charts({})

    assert summary["total_clientes"] == 2
    assert summary["tasa_incumplimiento_observada"] == 0.5
    assert summary["scoring_available"] is False
    assert summary["importe_cartera_contractual"] == 15000.0
    assert charts["by_occupation"][0]["label"] == "Payroll"
    assert store.filter_options()["products"] == ["PRODUCT 1", "PRODUCT 2"]
    assert store.portfolio[0]["sector"] == "0001"
    assert charts["by_sector_contribution"][0]["positive_share"] == 1.0


def test_invalid_artifact_is_reported_instead_of_silently_ignored(server_module, tmp_path):
    (tmp_path / "scored_portfolio.json").write_text("{broken", encoding="utf-8")
    store = server_module.PortfolioStore(tmp_path)

    with pytest.raises(RuntimeError, match="No se pudo leer el artefacto"):
        _ = store.portfolio


def test_dashboard_has_business_disclaimer_and_no_simulator(server_module):
    dashboard = ROOT / "app" / "dashboard.html"
    html = dashboard.read_text(encoding="utf-8")
    assert "NON_COMPLIANT_CONTRACT" in html
    assert "/api/client" in html
    assert "simulat" not in html.lower()
    assert "no demuestra mora futura" in html.lower()
    assert "Clientes con incumplimiento observado" in html
    assert "Participación del segmento en el incumplimiento total" in html
    assert '<div class="card-pair">' in html
    assert 'draw(id,"pie"' in html
    assert "observed_contract_noncompliance_rate" in html
    assert "No representa mora mensual" in html
    assert (
        html.index('id="behaviorChart"')
        < html.index('id="temporalChart"')
        < html.index('<div class="card-pair">')
    )
    assert "¿Qué significa el score?" in html
    assert "Mejor que referencia" in html
    assert "y1:" not in html
    assert "multiselección" in html
    assert "params.append(key,input.value)" in html
    assert 'indexAxis:"y"' not in html
    assert 'type="checkbox"' in html
    assert 'labels = ordered.map(r=>r.label)' in html
