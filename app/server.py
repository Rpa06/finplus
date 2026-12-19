"""Capa 3 - Servicio HTTP REST para FinPlus FRL-Engine."""

from __future__ import annotations

import csv
import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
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


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _binary_flag(value: Any) -> int | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "si", "sí", "y"}:
        return 1
    if normalized in {"0", "false", "no", "n"}:
        return 0
    return None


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
    def __init__(
        self,
        serving_dir: Path = SERVING_DIR,
        raw_clients_path: Path | None = None,
    ):
        self.serving_dir = serving_dir
        self.raw_clients_path = raw_clients_path
        if self.raw_clients_path is None and serving_dir == SERVING_DIR:
            self.raw_clients_path = ROOT_DIR / "data" / "raw" / "CLIENTS.csv"
        self._portfolio_cache: list[dict[str, Any]] | None = None
        self._scoring_available = False
        self._portfolio_lock = Lock()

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
        if self._portfolio_cache is not None:
            return self._portfolio_cache

        with self._portfolio_lock:
            if self._portfolio_cache is not None:
                return self._portfolio_cache

            payload = self._load("scored_portfolio.json")
            if isinstance(payload, list) and payload:
                self._portfolio_cache = payload
                self._scoring_available = True
                return self._portfolio_cache

            rows: list[dict[str, Any]] = []
            if self.raw_clients_path is not None and self.raw_clients_path.is_file():
                with self.raw_clients_path.open("r", encoding="utf-8-sig", newline="") as fh:
                    for source in csv.DictReader(fh):
                        rows.append({
                            "id": source.get("CLIENT_ID"),
                            "target": int(_safe_float(source.get("NON_COMPLIANT_CONTRACT"))),
                            "product": source.get("NAME_PRODUCT_TYPE") or None,
                            "occupation": source.get("OCCUPATION") or None,
                            "digital": source.get("DIGITAL_CLIENT") or None,
                            "has_card": None,
                            "amount": _optional_float(source.get("AMOUNT_PRODUCT")),
                            "p": None,
                            "el": None,
                            "savings": None,
                            "hi_conf": None,
                            "archetype": None,
                            "action": None,
                        })
            self._portfolio_cache = rows
        return self._portfolio_cache

    @property
    def scoring_available(self) -> bool:
        _ = self.portfolio
        return self._scoring_available

    def filter_options(self) -> dict[str, Any]:
        rows = self.portfolio
        return {
            "products": sorted({str(row["product"]) for row in rows if row.get("product")}),
            "occupations": sorted({str(row["occupation"]) for row in rows if row.get("occupation")}),
            "card_cohort_available": self.scoring_available,
        }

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
                if row.get("has_card") is None or int(row.get("has_card", 0)) != 1:
                    return False
            if cohort in {"without_card", "sin_tarjeta", "0", "false"}:
                if row.get("has_card") is None or int(row.get("has_card", 0)) != 0:
                    return False
            return True

        return [row for row in rows if matches(row)]

    def summary(self, params: dict[str, list[str]]) -> dict[str, Any]:
        rows = self.filter_portfolio(params)
        metrics = self._load("model_metrics.json")
        quality = self._load("data_quality_report.json")
        metrics_payload = metrics if isinstance(metrics, dict) else {}
        quality_payload = quality if isinstance(quality, dict) else {}
        portfolio_loaded = bool(self.portfolio)
        amount_values = [
            amount for amount in (_optional_float(row.get("amount")) for row in rows)
            if amount is not None
        ]
        digital_values = [
            value for value in (_binary_flag(row.get("digital")) for row in rows)
            if value is not None
        ]
        contractual_amount = sum(amount_values) if amount_values else None
        average_amount = (
            contractual_amount / len(amount_values) if contractual_amount is not None else None
        )
        digital_rate = (
            sum(digital_values) / len(digital_values) if digital_values else None
        )

        if rows and self.scoring_available:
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
        elif rows:
            count = len(rows)
            observed = sum(int(row.get("target", 0)) for row in rows) / count
            predicted = None
            exposure = None
            stress_rate = None
            high_confidence = None
            savings = None
        elif portfolio_loaded:
            observed = None
            predicted = None
            exposure = None
            stress_rate = None
            high_confidence = None
            savings = None
        else:
            kpis = metrics_payload.get("kpis", {}) if isinstance(metrics_payload, dict) else {}
            target = quality_payload.get("target", {}) if isinstance(quality_payload, dict) else {}
            counts = target.get("value_counts", {}) if isinstance(target, dict) else {}
            target_count = int(counts.get("1", 0))
            total = int(counts.get("0", 0)) + target_count
            observed = target_count / total if total else _safe_float(kpis.get("observed_default_rate"))
            predicted = _optional_float(kpis.get("predicted_default_rate"))
            exposure = _optional_float(kpis.get("total_expected_loss"))
            stress_rate = _optional_float(kpis.get("card_liquidity_stress_rate"))
            high_confidence = _optional_float(kpis.get("high_confidence_coverage"))
            savings = _optional_float(kpis.get("estimated_savings"))

        return {
            "morosidad_observada": round(observed, 6) if observed is not None else None,
            "morosidad_predicha": round(predicted, 6) if predicted is not None else None,
            "exposicion_riesgo": round(exposure, 2) if exposure is not None else None,
            "estres_liquidez_tarjetas": round(stress_rate, 6) if stress_rate is not None else None,
            "cobertura_alta_confianza": round(high_confidence, 6) if high_confidence is not None else None,
            "ahorro_potencial": round(savings, 2) if savings is not None else None,
            "importe_cartera": round(contractual_amount, 2) if contractual_amount is not None else None,
            "importe_medio": round(average_amount, 2) if average_amount is not None else None,
            "tasa_cliente_digital": round(digital_rate, 6) if digital_rate is not None else None,
            "total_clientes": len(rows) if portfolio_loaded else int(
                (quality_payload.get("row_counts", {}) or {}).get("client", 0)
            ),
            "artefactos_modelo_disponibles": self.scoring_available or bool(metrics_payload),
            "scoring_available": self.scoring_available,
            "datos_observados_disponibles": portfolio_loaded or bool(quality_payload),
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
        def summarize_observed_segments(key_for: Any) -> list[dict[str, Any]]:
            grouped: dict[str, dict[str, Any]] = {}
            for row in rows:
                label = str(key_for(row) or "Sin dato")
                segment = grouped.setdefault(label, {"count": 0, "defaults": 0, "amount": 0.0})
                segment["count"] += 1
                segment["defaults"] += int(row.get("target", 0))
                segment["amount"] += _safe_float(row.get("amount"))
            return [
                {
                    "label": label,
                    "count": segment["count"],
                    "observed_default_rate": segment["defaults"] / segment["count"],
                    "total_amount": round(segment["amount"], 2),
                }
                for label, segment in sorted(
                    grouped.items(), key=lambda item: item[1]["count"], reverse=True
                )
            ]

        observed_segments = summarize_observed_segments(lambda row: row.get("occupation"))
        observed_by_product = summarize_observed_segments(lambda row: row.get("product"))
        observed_by_digital = summarize_observed_segments(
            lambda row: {
                1: "Cliente digital",
                0: "No digital",
            }.get(_binary_flag(row.get("digital")))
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
            "observado_por_ocupacion": observed_segments,
            "observado_por_producto": observed_by_product,
            "observado_por_digital": observed_by_digital,
            "scoring_available": self.scoring_available,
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
        sort_field = "el" if self.scoring_available else "amount"
        ranked = sorted(rows, key=lambda row: _safe_float(row.get(sort_field)), reverse=True)
        return {
            "total": len(rows),
            "limit": limit,
            "scoring_available": self.scoring_available,
            "clients": ranked[:limit],
        }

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

    def do_HEAD(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        if path == "/":
            dashboard = APP_DIR / "dashboard.html"
            content = dashboard.read_bytes() if dashboard.is_file() else b""
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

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
                "scoring_available": self.store.scoring_available,
                "serving_dir": str(self.store.serving_dir),
            })
            return
        if path == "/api/filters":
            self._json(200, self.store.filter_options())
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
