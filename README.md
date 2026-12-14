# Taller MLflow + Docker: del dato al modelo desplegado

Basado en "Machine learning model serving for newbies with MLflow" (M. Patterson).
Solo la exploración de datos es local; todo MLflow corre en Docker.

## 0. Exploración local 
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r explore/requirements.txt
    python explore/explore.py

## 1. Ruta sin registry 
    docker compose -f docker-compose-no-registry.yml up --build
    ./predict.sh test.csv          # en otra terminal
    docker compose -f docker-compose-no-registry.yml down
Qué pasó: `clf-train.py` entrenó un RandomForest y guardó el modelo en `./clf-model`;
`mlflow models serve` lo expuso en `:1234/invocations`.

## 2. Ruta con registry 
    docker compose up --build
    ./predict.sh test.csv
UI de MLflow: http://localhost:8000 (Experiments -> breast-cancer; Models -> clf-model).
`clf-train-registry.py` registra parámetros, métricas y el modelo, y asigna el alias `Staging`;
`serve` usa `models:/clf-model@Staging`.

### Ejercicio: versionar y promover
    docker compose run --rm train python clf-train-registry.py clf-model http://mlflow:8000 --nEstimators 10 --maxDepth 2
Compara las versiones en la UI. Cambia el alias `Staging` a la v2 desde la UI,
reinicia `serve` (`docker compose restart serve`) y compara las predicciones.

Limpieza: `docker compose down` (agrega `-v` para borrar el registry).

## Notas de versión
- El servidor usa `--allowed-hosts` porque MLflow reciente bloquea hosts desconocidos (`mlflow:8000`).
- Se guarda con `serialization_format="cloudpickle"` porque el formato por defecto (skops) rechaza árboles sklearn.

## Data lifecycle vs. ciclo de vida del modelo
Etapas del data lifecycle vistas: **ingesta, montaje, limpieza, análisis y visualización, archivado**.

| Etapa del data lifecycle | Equivalente en el ciclo del modelo | Dónde en el taller |
|---|---|---|
| 1. Ingesta de datos | Carga del dataset | `load_breast_cancer()` |
| 2. Montaje de datos | Armado de X/y y split train/test | `train_test_split` |
| 3. Limpieza de datos | Validación de calidad (nulos, tipos, balance de clases) | `explore/explore.py` |
| 4. Análisis y visualización | Exploración, entrenamiento y evaluación (métricas) | `explore.py`, `fit`, accuracy/f1, UI de MLflow |
| 5. Archivado de datos | Registro y versionado de artefactos, métricas y modelo | SQLite + artifacts, Model Registry, `@Staging` |

Lo que **se amplía** al pasar de datos a modelos (más allá del data lifecycle):
- Despliegue: `mlflow models serve` en Docker.
- Consumo/inferencia vía API: `predict.sh` -> `/invocations`.
- Reproducibilidad: params, métricas y run id en la UI de tracking.
