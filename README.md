# FinPlus FRL-Engine

## Ejecución con Docker Compose

Construye la imagen:

```powershell
docker compose build
```

Ejecuta ETL y entrenamiento en secuencia:

```powershell
docker compose run --rm pipeline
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

Inicia el servidor web:

```powershell
docker compose up web
```

Los datos de entrada se montan desde `data/raw/` en modo de solo lectura y
los resultados se guardan en `artifacts/`.