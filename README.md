# Taller MLflow + Docker: del dato al modelo desplegado

Basado en "Machine learning model serving for newbies with MLflow" (M. Patterson).
Solo la exploración de datos es local; todo MLflow corre en Docker.

## 0. Exploración local (~15 min)
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r explore/requirements.txt
    python explore/explore.py

## 1. Ruta sin registry (~25 min)
    docker compose -f docker-compose-no-registry.yml up --build
    ./predict.sh test.csv          # en otra terminal
    docker compose -f docker-compose-no-registry.yml down
Qué pasó: `clf-train.py` entrenó un RandomForest y guardó el modelo en `./clf-model`;
`mlflow models serve` lo expuso en `:1234/invocations`.

## 2. Ruta con registry (~40 min)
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
| Data lifecycle | Ciclo del modelo | Dónde en el taller |
|---|---|---|
| Ingestión | Carga del dataset | `load_breast_cancer()` |
| Transformación | Split train/test, features | `train_test_split` |
| Almacenamiento | Artefactos + metadatos | SQLite + artifacts de MLflow |
| Consumo | Inferencia vía API | `predict.sh` -> `/invocations` |
| (se mantiene) calidad y linaje | Reproducibilidad: params, métricas, run id | UI de tracking |
| (nuevo) | Entrenamiento y validación | `fit`, accuracy/f1 |
| (nuevo) | Registro, versionado, alias | Model Registry, `@Staging` |
| (nuevo) | Despliegue | `mlflow models serve` en Docker |
Preguntas para discusión: ¿qué es el "dato versionado" ahora? ¿Qué pasa si el modelo
se entrena con un sklearn distinto al de serving? ¿Qué equivale a un schema en el modelo (la *signature*)?
