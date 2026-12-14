"""Ruta 2 (con registry): tracking + registro; asigna Staging solo a la primera versión."""
import argparse
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

p = argparse.ArgumentParser()
p.add_argument("modelName")
p.add_argument("trackingUri")
p.add_argument("--outputTestData")
p.add_argument("--nEstimators", type=int, default=100)
p.add_argument("--maxDepth", type=int, default=None)
a = p.parse_args()

mlflow.set_tracking_uri(a.trackingUri)
mlflow.set_experiment("breast-cancer")

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
if a.outputTestData:
    X_te.to_csv(a.outputTestData, index=False)

with mlflow.start_run():
    clf = RandomForestClassifier(n_estimators=a.nEstimators, max_depth=a.maxDepth, random_state=42).fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    mlflow.log_params({"n_estimators": a.nEstimators, "max_depth": a.maxDepth})
    mlflow.log_metrics({"accuracy": accuracy_score(y_te, pred), "f1": f1_score(y_te, pred)})
    info = mlflow.sklearn.log_model(
        clf, name="model", registered_model_name=a.modelName, serialization_format="cloudpickle",
        signature=infer_signature(X_te, clf.predict_proba(X_te)),
    )

client = mlflow.MlflowClient()
version = max(int(v.version) for v in client.search_model_versions(f"name='{a.modelName}'"))
try:
    current = client.get_model_version_by_alias(a.modelName, "Staging").version
    print(f"{a.modelName} v{version} registrada; Staging sigue en v{current} (promueve a mano)")
except mlflow.exceptions.MlflowException:
    client.set_registered_model_alias(a.modelName, "Staging", version)
    print(f"{a.modelName} v{version} -> alias Staging")
