import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    RocCurveDisplay, ConfusionMatrixDisplay,
)

from preprocessing import load_and_preprocess_data

mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"
mlflow.set_experiment(EXPERIMENT_NAME)

MODEL_NAME = "telco-churn-best-model"
SEED = 42


def get_best_trials(client):
    # meilleur trial (f1 sur la validation) de chaque étude
    exp = client.get_experiment_by_name(EXPERIMENT_NAME)
    best = {}
    for model_type in ["RandomForest", "LogisticRegression"]:
        runs = client.search_runs(
            [exp.experiment_id],
            filter_string=(
                f"tags.mlflow.runName LIKE 'trial_%' and tags.model_type = '{model_type}' "
                "and attributes.status = 'FINISHED'"
            ),
            order_by=["metrics.f1 DESC"],
            max_results=1,
        )
        if not runs:
            raise RuntimeError(f"pas de trial terminé pour {model_type}, il faut lancer son script avant")
        best[model_type] = runs[0]
    return best


def convert_params(params):
    # mlflow stocke tout en texte, on remet les bons types
    out = {}
    for k, v in params.items():
        if v == "None":
            out[k] = None
        elif k in ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_iter"]:
            out[k] = int(v)
        elif k == "C":
            out[k] = float(v)
        else:
            out[k] = v
    return out


def build_model(model_type, params):
    if model_type == "RandomForest":
        return RandomForestClassifier(**params, random_state=SEED, n_jobs=-1)
    return LogisticRegression(**params, random_state=SEED)


def log_figures(y_true, y_pred, y_proba):
    with tempfile.TemporaryDirectory() as tmp:
        RocCurveDisplay.from_predictions(y_true, y_proba)
        plt.title("Courbe ROC (test)")
        roc_path = os.path.join(tmp, "roc_curve_test.png")
        plt.savefig(roc_path)
        plt.close()

        ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=["No", "Yes"])
        plt.title("Matrice de confusion (test)")
        cm_path = os.path.join(tmp, "confusion_matrix_test.png")
        plt.savefig(cm_path)
        plt.close()

        mlflow.log_artifact(roc_path, artifact_path="plots")
        mlflow.log_artifact(cm_path, artifact_path="plots")


if __name__ == "__main__":
    client = MlflowClient()
    best = get_best_trials(client)

    # petit tableau de comparaison des deux meilleurs trials (validation)
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    comparaison = pd.DataFrame(
        {m: {c: r.data.metrics.get(c) for c in cols} for m, r in best.items()}
    ).T
    print("meilleurs trials sur la validation :")
    print(comparaison.round(4))

    # on garde celui qui a le meilleur f1 (métrique principale du TP)
    model_type = comparaison["f1"].idxmax()
    best_run = best[model_type]
    params = convert_params(best_run.data.params)
    print(f"\nmodèle retenu : {model_type} ({best_run.data.tags['mlflow.runName']}), params : {params}")

    # réentraînement sur train + validation, évaluation sur le test jamais utilisé avant
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess_data()
    X_full = pd.concat([X_train, X_val])
    y_full = pd.concat([y_train, y_val])

    with mlflow.start_run(run_name="final_model") as run:
        model = build_model(model_type, params)
        model.fit(X_full, y_full)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metriques = {
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred),
            "test_recall": recall_score(y_test, y_pred),
            "test_f1": f1_score(y_test, y_pred),
            "test_roc_auc": roc_auc_score(y_test, y_proba),
        }

        mlflow.set_tag("model_type", model_type)
        mlflow.set_tag("source_trial", best_run.info.run_id)
        mlflow.log_params(params)
        mlflow.log_metrics(metriques)
        # tableau de comparaison des deux études, pour le rapport
        mlflow.log_text(comparaison.round(4).to_csv(), "comparaison.csv")
        log_figures(y_test, y_pred, y_proba)
        # mlflow sérialise avec skops, il faut déclarer le type des arbres pour le random forest
        trusted = ["sklearn.tree._tree.Tree"] if model_type == "RandomForest" else None
        model_info = mlflow.sklearn.log_model(
            model, name="model", input_example=X_test.head(3), skops_trusted_types=trusted
        )

        # enregistrement dans le registry
        mv = mlflow.register_model(model_uri=model_info.model_uri, name=MODEL_NAME)

    print("\nrésultats sur le test :")
    for k, v in metriques.items():
        print(f"  {k} = {v:.4f}")
    print(f"\nmodèle enregistré : {MODEL_NAME} version {mv.version}")
