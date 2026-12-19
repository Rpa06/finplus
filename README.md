# FinPlus · riesgo contractual

FinPlus es un panel exploratorio de cartera que ayuda a entender dónde se
observa incumplimiento contractual y qué características tiene cada cohorte.
La etiqueta `NON_COMPLIANT_CONTRACT` no equivale por sí sola a mora futura,
pérdida esperada, causalidad ni propensión de compra.

## Requisitos externos

- Docker Desktop instalado y en ejecución, con Docker Compose v2 (`docker compose`).
  Python y Java ya vienen dentro de la imagen; no hace falta instalarlos en el
  equipo anfitrión si se usa Docker.
- Los datos fuente, que no se distribuyen en este repositorio:
  - `data/raw/CLIENTS.csv` (obligatorio).
  - `data/raw/BEHAVIOURAL.csv` (obligatorio).
  - `data/raw/Data_Dictionary.xlsx` (referencia opcional; el pipeline no lo lee
    durante la ejecución).
- Conexión a Internet durante la primera construcción para descargar la imagen
  base y las dependencias Python. El navegador también necesita acceder a
  `cdn.jsdelivr.net` para cargar Chart.js.

Los dos CSV deben conservar esos nombres y contener las columnas esperadas por
los esquemas explícitos del ETL. Colócalos en `data/raw/` antes de iniciar la
aplicación. Compose monta esa carpeta en el contenedor en modo solo lectura.
No subas datos identificables de clientes a GitHub.

El checkpoint
`artifacts/models/finplus_lite_multitask_v2.pt` tampoco está en GitHub. Es
opcional: si falta, el pipeline entrena el modelo al primer arranque. Si se
aporta para evitar ese entrenamiento, debe corresponder a esta arquitectura y
sus variables. Los ficheros Gold y de serving bajo `artifacts/` se generan
localmente; están excluidos de Git y se conservan en esa carpeta entre
ejecuciones.

No se necesitan credenciales ni claves de API externas.

## Puesta en marcha

Desde la raíz del proyecto, con Docker Desktop en ejecución y los CSV preparados:

```powershell
docker compose up --build
```

La aplicación queda disponible en `http://localhost:8000`. Compose ejecuta
primero el servicio `pipeline` y solo inicia la web si el pipeline termina bien.
En el primer arranque, si no hay artefactos Gold válidos, ejecuta la ETL PySpark;
si falta el checkpoint, entrena el modelo. En siguientes arranques reutiliza
los artefactos vigentes y no vuelve a entrenar. Para detenerla, pulsa `Ctrl+C`
y ejecuta:

```powershell
docker compose down
```

Para regenerar Gold y serving a partir de los CSV, reutilizando un checkpoint
compatible si existe:

```powershell
docker compose run --rm -e FINPLUS_FORCE_PIPELINE=1 pipeline
```

Para reentrenar explícitamente con los Gold existentes:

```powershell
docker compose run --rm -e FINPLUS_RETRAIN_MODEL=1 pipeline
```

Si también cambiaron los CSV y se quiere recalcular todo, incluida la
reentrenación:

```powershell
docker compose run --rm -e FINPLUS_FORCE_PIPELINE=1 -e FINPLUS_RETRAIN_MODEL=1 pipeline
```

Las pruebas se ejecutan en el mismo entorno de contenedor:

```powershell
docker compose run --rm pipeline pytest -q tests
```

## Modelo y evaluación

El modelo compacto usa un tronco compartido pequeño y cabezas directas para:

- estimar la etiqueta histórica de incumplimiento contractual;
- estimar utilización y cobertura de pago del siguiente mes observado.

Las pérdidas conductuales se calculan solo cuando existe una observación futura
real. No se usa `BEHAVIORAL_SCORING`, identificado como variable a posteriori.
El modelo usa semilla fija 2026 y una partición estratificada aleatoria de
train/validación/test. El panel compara PR-AUC y Brier con un baseline de
prevalencia e incluye lift del decil superior. La evaluación no es temporal ni
prueba causalidad; las métricas no justifican decisiones automáticas de crédito.

## Panel ejecutivo

El dashboard presenta volumen, tasa y casos de incumplimiento observados,
importes contractuales asociados (no pérdida esperada), cobertura conductual y
segmentación por producto, ocupación, edad, importe, canal digital y cohorte de
tarjeta. Incluye la participación de cada segmento en el total de
incumplimientos, una serie histórica de señales conductuales y de la etiqueta
contractual observada, evaluación del modelo y consulta de características de
un cliente. La tasa histórica no representa eventos mensuales de mora. Los
filtros de cartera se aplican de forma conjunta.

## API

- `GET /api/health`
- `GET /api/filters`
- `GET /api/summary`
- `GET /api/charts`
- `GET /api/clients?limit=100`
- `GET /api/client?id=<CLIENT_ID>`

Los endpoints de resumen, gráficos y clientes aceptan los filtros `product`,
`occupation`, `digital` y `cohort`. Si aún no existe scoring, la API permite
explorar los datos observados del CSV y no los presenta como predicciones.
