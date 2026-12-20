"""API de exploración de cartera y evaluación del modelo FinPlus Lite."""

from __future__ import annotations

import csv
import json
import logging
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
LOGGER = logging.getLogger("finplus.api")


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _flag(value: Any) -> int | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "si", "sí", "y"}:
        return 1
    if normalized in {"0", "false", "no", "n"}:
        return 0
    numeric = _number(value)
    if numeric in {0.0, 1.0}:
        return int(numeric)
    return None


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

    def _load_json(self, name: str) -> Any:
        path = self.serving_dir / name
        if not path.is_file():
            return None
        try:
            with path.open("r", encoding="utf-8") as file:
                return json.load(file)
        except (json.JSONDecodeError, OSError) as exc:
            raise RuntimeError(f"No se pudo leer el artefacto {path}: {exc}") from exc

    @property
    def portfolio(self) -> list[dict[str, Any]]:
        if self._portfolio_cache is not None:
            return self._portfolio_cache

        with self._portfolio_lock:
            if self._portfolio_cache is not None:
                return self._portfolio_cache
            payload = self._load_json("scored_portfolio.json")
            if payload is not None:
                if not isinstance(payload, list):
                    raise ValueError("scored_portfolio.json debe contener una lista de clientes")
                self._portfolio_cache = payload
                self._scoring_available = bool(payload) and all("p" in row for row in payload)
                return self._portfolio_cache

            rows: list[dict[str, Any]] = []
            if self.raw_clients_path is not None and self.raw_clients_path.is_file():
                with self.raw_clients_path.open("r", encoding="utf-8-sig", newline="") as file:
                    for source in csv.DictReader(file):
                        rows.append({
                            "id": source.get("CLIENT_ID"),
                            "target": _flag(source.get("NON_COMPLIANT_CONTRACT")),
                            "product": source.get("NAME_PRODUCT_TYPE") or None,
                            "occupation": source.get("OCCUPATION") or None,
                            "sector": source.get("EMPLOYER_ORGANIZATION_TYPE") or None,
                            "digital": _flag(source.get("DIGITAL_CLIENT")),
                            "has_card": None,
                            "amount": _number(source.get("AMOUNT_PRODUCT")),
                            "income": _number(source.get("TOTAL_INCOME")),
                            "installment": _number(source.get("INSTALLMENT")),
                            "age": _number(source.get("AGE_IN_YEARS")),
                            "p": None,
                        })
            self._portfolio_cache = rows
            return rows

    @property
    def scoring_available(self) -> bool:
        _ = self.portfolio
        return self._scoring_available

    def filter_options(self) -> dict[str, Any]:
        rows = self.portfolio
        return {
            "products": sorted({str(row["product"]) for row in rows if row.get("product")}),
            "occupations": sorted({str(row["occupation"]) for row in rows if row.get("occupation")}),
            "card_cohort_available": any(row.get("has_card") is not None for row in rows),
        }

    def filter_portfolio(self, params: dict[str, list[str]]) -> list[dict[str, Any]]:
        products = {
            value.strip().lower()
            for value in params.get("product", [])
            if value.strip()
        }
        occupations = {
            value.strip().lower()
            for value in params.get("occupation", [])
            if value.strip()
        }
        digital_values = params.get("digital", [])
        digital = {_flag(value) for value in digital_values}
        digital.discard(None)
        cohorts = {
            value.strip().lower()
            for value in params.get("cohort", [])
            if value.strip()
        }
        cohort_flags = set()
        if cohorts.intersection({"with_card", "1", "true"}):
            cohort_flags.add(1)
        if cohorts.intersection({"without_card", "0", "false"}):
            cohort_flags.add(0)

        def matches(row: dict[str, Any]) -> bool:
            if products and str(row.get("product") or "").strip().lower() not in products:
                return False
            if occupations and str(row.get("occupation") or "").strip().lower() not in occupations:
                return False
            if digital_values and _flag(row.get("digital")) not in digital:
                return False
            if cohorts and _flag(row.get("has_card")) not in cohort_flags:
                return False
            return True

        return [row for row in self.portfolio if matches(row)]

    def summary(self, params: dict[str, list[str]]) -> dict[str, Any]:
        rows = self.filter_portfolio(params)
        valid_targets = [target for target in (_flag(row.get("target")) for row in rows) if target is not None]
        amounts = [amount for amount in (_number(row.get("amount")) for row in rows) if amount is not None]
        digital_flags = [flag for flag in (_flag(row.get("digital")) for row in rows) if flag is not None]
        card_flags = [flag for flag in (_flag(row.get("has_card")) for row in rows) if flag is not None]
        incumplido_amounts = [
            amount for row in rows if _flag(row.get("target")) == 1
            for amount in [_number(row.get("amount"))] if amount is not None
        ]
        positives = sum(valid_targets)
        metrics = self._load_json("model_metrics.json") or {}
        test_metrics = metrics.get("model", {}) if isinstance(metrics, dict) else {}
        return {
            "total_clientes": len(rows),
            "incumplimientos_observados": positives,
            "tasa_incumplimiento_observada": positives / len(valid_targets) if valid_targets else None,
            "importe_cartera_contractual": sum(amounts) if amounts else None,
            "importe_contratos_incumplidos": sum(incumplido_amounts) if incumplido_amounts else None,
            "importe_medio_contrato": sum(amounts) / len(amounts) if amounts else None,
            "tasa_cliente_digital": sum(digital_flags) / len(digital_flags) if digital_flags else None,
            "cobertura_conductual": sum(card_flags) / len(card_flags) if card_flags else None,
            "scoring_available": self.scoring_available,
            "datos_observados_disponibles": bool(self.portfolio),
            "model_metrics": test_metrics,
            "model_name": metrics.get("model_name") if isinstance(metrics, dict) else None,
        }

    @staticmethod
    def _group(rows: list[dict[str, Any]], label_for: Any) -> list[dict[str, Any]]:
        groups: dict[str, dict[str, float]] = {}
        for row in rows:
            label = str(label_for(row) or "Sin dato")
            group = groups.setdefault(
                label,
                {"count": 0, "observed_count": 0, "positive": 0, "amount": 0.0},
            )
            group["count"] += 1
            target = _flag(row.get("target"))
            if target is not None:
                group["observed_count"] += 1
                group["positive"] += target
            group["amount"] += _number(row.get("amount")) or 0.0
        return [
            {
                "label": label,
                "count": int(group["count"]),
                "positive_count": int(group["positive"]),
                "observed_rate": (
                    group["positive"] / group["observed_count"]
                    if group["observed_count"] else None
                ),
                "contract_amount": round(group["amount"], 2),
            }
            for label, group in sorted(groups.items(), key=lambda item: item[1]["count"], reverse=True)
        ]

    def charts(self, params: dict[str, list[str]]) -> dict[str, Any]:
        rows = self.filter_portfolio(params)
        by_digital = self._group(
            rows, lambda row: {1: "Digital", 0: "No digital"}.get(_flag(row.get("digital")))
        )
        by_card = self._group(
            rows, lambda row: {1: "Con tarjeta", 0: "Sin tarjeta"}.get(_flag(row.get("has_card")))
        )
        by_sector = self._group(rows, lambda row: row.get("sector"))
        total_positive = sum(_flag(row.get("target")) == 1 for row in rows)
        by_sector_contribution = [
            {
                **group,
                "positive_share": (
                    group["positive_count"] / total_positive if total_positive else None
                ),
            }
            for group in by_sector
        ]
        return {
            "by_product": self._group(rows, lambda row: row.get("product")),
            "by_occupation": self._group(rows, lambda row: row.get("occupation")),
            "by_sector": by_sector,
            "by_sector_contribution": by_sector_contribution,
            "by_digital": by_digital,
            "by_age": self._group(rows, self._age_band),
            "by_amount": self._group(rows, self._amount_band),
            "by_behavioral": by_card,
            "temporal": self._load_json("temporal_trends.json") or {"monthly": []},
            "model_metrics": self._load_json("model_metrics.json") or {},
        }

    @staticmethod
    def _age_band(row: dict[str, Any]) -> str:
        age = _number(row.get("age"))
        if age is None:
            return "Sin dato"
        if age < 25:
            return "<25"
        if age < 35:
            return "25–34"
        if age < 45:
            return "35–44"
        if age < 55:
            return "45–54"
        if age < 65:
            return "55–64"
        return "65+"

    @staticmethod
    def _amount_band(row: dict[str, Any]) -> str:
        amount = _number(row.get("amount"))
        if amount is None:
            return "Sin dato"
        if amount < 5000:
            return "<5 mil"
        if amount < 10000:
            return "5–10 mil"
        if amount < 20000:
            return "10–20 mil"
        return "20 mil+"

    def clients(self, params: dict[str, list[str]]) -> dict[str, Any]:
        try:
            limit = max(1, min(int(params.get("limit", ["100"])[0]), 500))
        except (TypeError, ValueError):
            limit = 100
        query = params.get("q", [""])[0].strip().lower()
        rows = self.filter_portfolio(params)
        if query:
            rows = [row for row in rows if query in str(row.get("id", "")).lower()]
        ranked = sorted(
            rows,
            key=lambda row: (
                _number(row.get("p")) if _number(row.get("p")) is not None else -1.0,
                _number(row.get("amount")) or 0.0,
            ),
            reverse=True,
        )
        return {
            "total": len(rows),
            "limit": limit,
            "scoring_available": self.scoring_available,
            "clients": ranked[:limit],
        }

    def client(self, client_id: str) -> dict[str, Any] | None:
        return next((row for row in self.portfolio if str(row.get("id")) == client_id), None)


class FinPlusHandler(BaseHTTPRequestHandler):
    server_version = "FinPlusLite/2.0"

    @property
    def store(self) -> PortfolioStore:
        return self.server.portfolio_store  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        LOGGER.info("%s - %s", self.address_string(), fmt % args)

    def _json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        path = parsed.path.rstrip("/") or "/"
        try:
            if path == "/":
                self._serve_dashboard()
            elif path == "/api/health":
                self._json(200, {
                    "status": "ok",
                    "portfolio_loaded": bool(self.store.portfolio),
                    "scoring_available": self.store.scoring_available,
                })
            elif path == "/api/filters":
                self._json(200, self.store.filter_options())
            elif path == "/api/summary":
                self._json(200, self.store.summary(params))
            elif path == "/api/charts":
                self._json(200, self.store.charts(params))
            elif path == "/api/clients":
                self._json(200, self.store.clients(params))
            elif path == "/api/client":
                client = self.store.client(params.get("id", [""])[0])
                self._json(200 if client else 404, client or {"error": "Cliente no encontrado"})
            else:
                self._json(404, {"error": "Endpoint no encontrado", "path": path})
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            LOGGER.exception("Error atendiendo %s", path)
            self._json(500, {"error": str(exc)})

    def _serve_dashboard(self) -> None:
        dashboard = APP_DIR / "dashboard.html"
        try:
            content = dashboard.read_bytes()
        except OSError as exc:
            self._json(404, {"error": f"No se pudo leer el dashboard: {exc}"})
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
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    server = create_server()
    LOGGER.info("FinPlus Lite API escuchando en http://%s:%d", HOST, PORT)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Cierre solicitado")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
