"""Tests unitarios de la Capa 3 - servicio REST."""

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
            "id": "C1",
            "target": 1,
            "product": "PRODUCT 1",
            "occupation": "Payroll",
            "digital": 1,
            "has_card": 1,
            "amount": 10000.0,
            "util": 0.8,
            "atm_ratio": 0.3,
            "p": 0.4,
            "el": 4000.0,
            "savings": 1520.0,
            "hi_conf": True,
            "archetype": "Tensión Liquidez ATM",
        },
        {
            "id": "C2",
            "target": 0,
            "product": "PRODUCT 2",
            "occupation": "Students",
            "digital": 0,
            "has_card": 0,
            "amount": 5000.0,
            "util": None,
            "atm_ratio": None,
            "p": 0.1,
            "el": 500.0,
            "savings": 0.0,
            "hi_conf": False,
            "archetype": "Solo Admisión",
        },
    ]


def test_store_filters_summary_and_ranking(server_module, tmp_path):
    store = server_module.PortfolioStore(tmp_path)
    (tmp_path / "scored_portfolio.json").write_text(
        json.dumps(_portfolio()), encoding="utf-8"
    )

    summary = store.summary({"product": ["PRODUCT 1"]})
    assert summary["morosidad_observada"] == 1.0
    assert summary["exposicion_riesgo"] == 4000.0
    assert summary["estres_liquidez_tarjetas"] == 1.0

    result = store.clients({"cohort": ["sin_tarjeta"], "limit": ["10"]})
    assert result["total"] == 1
    assert result["clients"][0]["id"] == "C2"


def test_store_handles_missing_artifacts(server_module, tmp_path):
    store = server_module.PortfolioStore(tmp_path)
    summary = store.summary({})
    charts = store.charts({})
    assert summary["total_clientes"] == 0
    assert charts["temporal"]["monthly"] == []
    assert charts["matriz_prescriptiva"] == []


def test_store_uses_observed_clients_without_claiming_predictions(server_module, tmp_path):
    raw_clients = tmp_path / "CLIENTS.csv"
    raw_clients.write_text(
        "CLIENT_ID,NON_COMPLIANT_CONTRACT,NAME_PRODUCT_TYPE,OCCUPATION,DIGITAL_CLIENT,AMOUNT_PRODUCT\n"
        "C1,1,PRODUCT 1,Payroll,1,10000\n"
        "C2,0,PRODUCT 2,Students,0,5000\n",
        encoding="utf-8",
    )
    store = server_module.PortfolioStore(tmp_path / "serving", raw_clients_path=raw_clients)

    summary = store.summary({})
    clients = store.clients({"limit": ["1"]})
    charts = store.charts({})

    assert summary["total_clientes"] == 2
    assert summary["morosidad_observada"] == 0.5
    assert summary["morosidad_predicha"] is None
    assert summary["scoring_available"] is False
    assert summary["importe_cartera"] == 15000.0
    assert summary["importe_medio"] == 7500.0
    assert summary["tasa_cliente_digital"] == 0.5
    assert clients["clients"][0]["id"] == "C1"
    assert charts["observado_por_ocupacion"][0]["label"] == "Payroll"
    assert charts["observado_por_producto"][0]["label"] == "PRODUCT 1"
    assert charts["observado_por_digital"][0]["label"] == "Cliente digital"
    assert store.filter_options()["products"] == ["PRODUCT 1", "PRODUCT 2"]


def test_simulation_is_bounded_and_uses_client_base(server_module, tmp_path):
    store = server_module.PortfolioStore(tmp_path)
    (tmp_path / "scored_portfolio.json").write_text(
        json.dumps(_portfolio()), encoding="utf-8"
    )

    result = store.simulate({
        "client_id": "C1",
        "utilization_delta": 0.2,
        "atm_ratio_delta": 0.1,
        "payment_coverage_delta": 0.0,
    })
    assert result["base_probability"] == 0.4
    assert result["probability"] == pytest.approx(0.545)
    assert 0.0 <= result["probability"] <= 1.0


def test_dashboard_is_served_at_root(server_module):
    dashboard = ROOT / "app" / "dashboard.html"
    assert dashboard.is_file()
    html = dashboard.read_text(encoding="utf-8")
    assert "FinPlus" in html
    assert "/api/summary" in html
    assert "/api/simulate" in html
