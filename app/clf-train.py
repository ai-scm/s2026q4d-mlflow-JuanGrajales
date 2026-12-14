"""Ruta 1 (sin registry): entrena y guarda el modelo en disco con mlflow."""
import argparse
import shutil
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

p = argparse.ArgumentParser()
p.add_argument("modelPath")
p.add_argument("--outputTestData")
a = p.parse_args()

X, y = load_breast_cancer(return_X_y=True, as_frame=True)          # ingestión
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)  # transformación
if a.outputTestData:
    X_te.to_csv(a.outputTestData, index=False)

clf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr)   # entrenamiento
print("accuracy:", clf.score(X_te, y_te))                                          # validación
shutil.rmtree(a.modelPath, ignore_errors=True)  # permite re-ejecutar sobre un modelo ya guardado
mlflow.sklearn.save_model(clf, a.modelPath, serialization_format="cloudpickle", signature=infer_signature(X_te, clf.predict_proba(X_te)))
