"""Capa 3 - Servicio HTTP REST para FinPlus FRL-Engine."""

from __future__ import annotations

import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


ROOT_DIR = Path(__file__).resolve().parents[1]
SERVING_DIR = ROOT_DIR / "artifacts" / "serving"
APP_DIR = ROOT_DIR / "app"
HOST = os.environ.get("FINPLUS_HOST", "0.0.0.0")
PORT = int(os.environ.get("FINPLUS_PORT", "8000"))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def load_json(name: str) -> dict[str, Any] | list[Any]:
    path = SERVING_DIR / name
    if not path.is_file():
        return {} if name != "scored_portfolio.json" else []
    try:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        return payload
    except (json.JSONDecodeError, OSError):
        return {} if name != "scored_portfolio.json" else []


class PortfolioStore:
    def __init__(self, serving_dir: Path = SERVING_DIR):
        self.serving_dir = serving_dir

    def _load(self, name: str) -> dict[str, Any] | list[Any]:
        path = self.serving_dir / name
        if not path.is_file():
            return {} if name != "scored_portfolio.json" else []
        try:
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except (json.JSONDecodeError, OSError):
            return {} if name != "scored_portfolio.json" else []

    @property
    def portfolio(self) -> list[dict[str, Any]]:
        payload = self._load("scored_portfolio.json")
        return payload if isinstance(payload, list) else []

    def filter_portfolio(self, params: dict[str, list[str]]) -> list[dict[str, Any]]:
        rows = self.portfolio
        product = params.get("product", params.get("NAME_PRODUCT_TYPE", [""]))[0].strip()
        occupation = params.get("occupation", params.get("OCCUPATION", [""]))[0].strip()
        digital = params.get("digital", params.get("DIGITAL_CLIENT", [""]))[0].strip()
        cohort = params.get("cohort", params.get("has_card", [""]))[0].strip().lower()

        def matches(row: dict[str, Any]) -> bool:
            if product and str(row.get("product") or "").strip().lower() != product.lower():
                return False
            if occupation and str(row.get("occupation") or "").strip().lower() != occupation.lower():
                return False
            if digital:
                expected = "1" if digital.lower() in {"1", "true", "yes", "si"} else "0"
                if str(row.get("digital") if row.get("digital") is not None else "") != expected:
                    return False
            if cohort in {"with_card", "con_tarjeta", "1", "true"}:
                if int(row.get("has_card", 0)) != 1:
                    return False
            if cohort in {"without_card", "sin_tarjeta", "0", "false"}:
                if int(row.get("has_card", 0)) != 0:
                    return False
            return True

        return [row for row in rows if matches(row)]

    def summary(self, params: dict[str, list[str]]) -> dict[str, Any]:
        rows = self.filter_portfolio(params)
        metrics = self._load("model_metrics.json")
        quality = self._load("data_quality_report.json")
        metrics_payload = metrics if isinstance(metrics, dict) else {}
        quality_payload = quality if isinstance(quality, dict) else {}

        if rows:
            count = len(rows)
            observed = sum(int(row.get("target", 0)) for row in rows) / count
            predicted = sum(_safe_float(row.get("p")) for row in rows) / count
            exposure = sum(_safe_float(row.get("el")) for row in rows)
            card_rows = [row for row in rows if int(row.get("has_card", 0)) == 1]
            stressed = sum(
                1
                for row in card_rows
                if _safe_float(row.get("util")) > 0.70
                and _safe_float(row.get("atm_ratio")) > 0.25
            )
            stress_rate = stressed / len(card_rows) if card_rows else 0.0
            high_confidence = sum(1 for row in rows if bool(row.get("hi_conf"))) / count
            savings = sum(_safe_float(row.get("savings")) for row in rows)
        else:
            kpis = metrics_payload.get("kpis", {}) if isinstance(metrics_payload, dict) else {}
            target = quality_payload.get("target", {}) if isinstance(quality_payload, dict) else {}
            counts = target.get("value_counts", {}) if isinstance(target, dict) else {}
            target_count = int(counts.get("1", 0))
            total = int(counts.get("0", 0)) + target_count
            observed = target_count / total if total else _safe_float(kpis.get("observed_default_rate"))
            predicted = _safe_float(kpis.get("predicted_default_rate"))
            exposure = _safe_float(kpis.get("total_expected_loss"))
            stress_rate = _safe_float(kpis.get("card_liquidity_stress_rate"))
            high_confidence = _safe_float(kpis.get("high_confidence_coverage"))
            savings = _safe_float(kpis.get("estimated_savings"))

        return {
            "morosidad_observada": round(observed, 6),
            "morosidad_predicha": round(predicted, 6),
            "exposicion_riesgo": round(exposure, 2),
            "estres_liquidez_tarjetas": round(stress_rate, 6),
            "cobertura_alta_confianza": round(high_confidence, 6),
            "ahorro_potencial": round(savings, 2),
            "total_clientes": len(rows),
            "artefactos_modelo_disponibles": bool(rows or metrics_payload),
        }

    def charts(self, params: dict[str, list[str]]) -> dict[str, Any]:
        rows = self.filter_portfolio(params)
        trends = self._load("temporal_trends.json")
        archetypes = self._load("archetypes_summary.json")
        conformal = self._load("conformal_summary.json")
        prescriptive = self._load("prescriptive_summary.json")
        shap = self._load("shap_global.json")
        metrics = self._load("model_metrics.json")
        temporal_payload = (
            trends
            if isinstance(trends, dict) and "monthly" in trends
            else {"monthly": [], "monthly_by_target": []}
        )
        return {
            "temporal": temporal_payload,
            "matriz_prescriptiva": [
                {
                    "id": row.get("id"),
                    "risk": row.get("p"),
                    "exposure": row.get("el"),
                    "archetype": row.get("archetype"),
                    "action": row.get("action"),
                }
                for row in rows
            ],
            "arquetipos": archetypes if isinstance(archetypes, dict) else {"archetypes": []},
            "modelos": (metrics.get("models", {}) if isinstance(metrics, dict) else {}),
            "conformidad": conformal if isinstance(conformal, dict) else {"by_cohort": {}},
            "prescriptivo": prescriptive if isinstance(prescriptive, dict) else {"actions": []},
            "shap_aproximado": shap if isinstance(shap, dict) else {"cohorts": {}},
            "calibration": (metrics.get("calibration", {}) if isinstance(metrics, dict) else {}),
        }

    def clients(self, params: dict[str, list[str]]) -> dict[str, Any]:
        try:
            limit = max(1, min(int(params.get("limit", ["100"])[0]), 500))
        except (TypeError, ValueError):
            limit = 100
        rows = self.filter_portfolio(params)
        ranked = sorted(rows, key=lambda row: _safe_float(row.get("el")), reverse=True)
        return {"total": len(rows), "limit": limit, "clients": ranked[:limit]}

    def simulate(self, payload: dict[str, Any]) -> dict[str, Any]:
        client_id = payload.get("client_id")
        base = None
        if client_id:
            base = next((row for row in self.portfolio if str(row.get("id")) == str(client_id)), None)

        base_probability = _safe_float(payload.get("base_probability"))
        if base is not None:
            base_probability = _safe_float(base.get("p"), base_probability)

        deltas = {
            "utilization": _safe_float(payload.get("utilization_delta"), 0.0),
            "atm_ratio": _safe_float(payload.get("atm_ratio_delta"), 0.0),
            "payment_coverage": _safe_float(payload.get("payment_coverage_delta"), 0.0),
            "amount": _safe_float(payload.get("amount_delta"), 0.0),
        }
        linear_shift = (
            deltas["utilization"] * 0.55
            + deltas["atm_ratio"] * 0.35
            - deltas["payment_coverage"] * 0.25
            + deltas["amount"] * 0.000005
        )
        probability = max(0.0, min(1.0, base_probability + linear_shift))
        amount = _safe_float(payload.get("amount"))
        if base is not None:
            amount = _safe_float(base.get("amount"), amount)
        amount += deltas["amount"]
        return {
            "client_id": client_id,
            "base_probability": round(base_probability, 4),
            "probability": round(probability, 4),
            "probability_change": round(probability - base_probability, 4),
            "expected_loss": round(probability * max(0.0, amount), 2),
            "factors": deltas,
            "method": "SHAP aproximado lineal sobre probabilidad calibrada",
            "disclaimer": "Simulación what-if orientativa; no sustituye inferencia clínica o validación fuera de muestra.",
        }


class FinPlusHandler(BaseHTTPRequestHandler):
    server_version = "FinPlusFRL/1.0"

    @property
    def store(self) -> PortfolioStore:
        return getattr(self.server, "portfolio_store", PortfolioStore())

    def log_message(self, fmt: str, *args: Any) -> None:
        print("%s - - [%s] %s" % (self.address_string(), self.log_date_time_string(), fmt % args))

    def _json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self._json(204, {})

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        path = parsed.path.rstrip("/") or "/"

        if path == "/":
            dashboard = APP_DIR / "dashboard.html"
            if dashboard.is_file():
                self._serve_file(dashboard)
            else:
                self._json(200, {
                    "service": "FinPlus FRL-Engine",
                    "status": "running",
                    "endpoints": [
                        "/api/health",
                        "/api/summary",
                        "/api/charts",
                        "/api/clients",
                        "/api/simulate",
                    ],
                })
            return
        if path == "/api/health":
            self._json(200, {
                "status": "ok",
                "portfolio_loaded": len(self.store.portfolio) > 0,
                "serving_dir": str(self.store.serving_dir),
            })
            return
        if path == "/api/summary":
            self._json(200, self.store.summary(params))
            return
        if path == "/api/charts":
            self._json(200, self.store.charts(params))
            return
        if path == "/api/clients":
            self._json(200, self.store.clients(params))
            return

        self._json(404, {"error": "Endpoint no encontrado", "path": path})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.rstrip("/") != "/api/simulate":
            self._json(404, {"error": "Endpoint no encontrado", "path": parsed.path})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("El cuerpo JSON no puede estar vacío")
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("El cuerpo debe ser un objeto JSON")
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            self._json(400, {"error": str(exc)})
            return
        self._json(200, self.store.simulate(payload))

    def _serve_file(self, path: Path) -> None:
        try:
            content = path.read_bytes()
        except OSError:
            self._json(404, {"error": "Archivo no encontrado"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(content)


def create_server(host: str = HOST, port: int = PORT) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), FinPlusHandler)
    server.portfolio_store = PortfolioStore(SERVING_DIR)
    return server


def main() -> int:
    server = create_server()
    print(f"FinPlus FRL-Engine API escuchando en http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
