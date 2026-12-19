# FinPlus FRL-Engine

## Ejecución con Docker Compose

Levanta toda la aplicación con un solo comando. Compose construye la imagen y
comprueba el bundle de serving. Si está completo, reutiliza esos artefactos;
si falta alguno, ejecuta ETL y entrenamiento antes de iniciar la API en
`http://localhost:8000`:

```powershell
docker compose up --build
```

Para forzar una regeneración de los artefactos, aunque ya exista un bundle:

```powershell
docker compose run --rm -e FINPLUS_FORCE_PIPELINE=1 pipeline
```

También se pueden ejecutar las fases por separado:

```powershell
docker compose run --rm pipeline python jobs/01_spark_etl.py
docker compose run --rm pipeline python jobs/02_ml_pipeline.py
```

Ejecuta las pruebas:

```powershell
docker compose run --rm pipeline pytest -q tests
```

Para iniciar solo la API, Compose también ejecutará antes el pipeline si aún
no ha finalizado correctamente:

```powershell
docker compose up web
```

Los datos de entrada se montan desde `data/raw/` en modo de solo lectura y
los resultados se guardan en `artifacts/`. El ONNX incluido es un modelo
estático, pero por sí solo no contiene los resultados puntuales de la cartera:
la API reutiliza el bundle de `artifacts/serving/` generado por la Capa 2.
`docker compose down` detiene los servicios.

## API de la Capa 3

El servicio REST escucha en `http://localhost:8000` y expone:

- `GET /api/health`
- `GET /api/filters`
- `GET /api/summary`
- `GET /api/charts`
- `GET /api/clients`
- `POST /api/simulate`

Los filtros globales aceptados son `product`/`NAME_PRODUCT_TYPE`,
`occupation`/`OCCUPATION`, `digital`/`DIGITAL_CLIENT` y
`cohort` (`with_card` o `without_card`). `/api/clients` admite `limit`.
Si no existe `scored_portfolio.json`, el dashboard usa los datos observados de
`data/raw/CLIENTS.csv` para exploración, filtros y segmentos; no muestra esos
resultados como predicciones. La simulación y las métricas que requieren un
modelo permanecen desactivadas/no disponibles hasta generar el bundle de
scoring con `docker compose up --build`.

Ejemplo de simulación:

```json
{
  "client_id": "C1",
  "utilization_delta": 0.10,
  "atm_ratio_delta": 0.05,
  "payment_coverage_delta": 0.10,
  "amount_delta": 0
}
```