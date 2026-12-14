import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    RocCurveDisplay, ConfusionMatrixDisplay,
)

from preprocessing import load_and_preprocess_data

# Configuration MLflow imposée par le sujet
mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")

SEED = 42

X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess_data()


def log_figures(y_true, y_pred, y_proba):
    # courbe ROC + matrice de confusion, sauvegardées en png puis envoyées dans mlflow
    with tempfile.TemporaryDirectory() as tmp:
        RocCurveDisplay.from_predictions(y_true, y_proba)
        plt.title("Courbe ROC (validation)")
        roc_path = os.path.join(tmp, "roc_curve.png")
        plt.savefig(roc_path)
        plt.close()

        ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=["No", "Yes"])
        plt.title("Matrice de confusion (validation)")
        cm_path = os.path.join(tmp, "confusion_matrix.png")
        plt.savefig(cm_path)
        plt.close()

        mlflow.log_artifact(roc_path, artifact_path="plots")
        mlflow.log_artifact(cm_path, artifact_path="plots")


def objective(trial):
    # hyperparamètres du sujet (C en log car l'intervalle va de 0.001 à 100)
    params = {
        "C": trial.suggest_float("C", 1e-3, 100, log=True),
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "penalty": "l2",
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "max_iter": 1000,
    }

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        model = LogisticRegression(**params, random_state=SEED)
        model.fit(X_train, y_train)

        # évaluation sur la validation, le test est gardé pour la fin
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        metriques = {
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred),
            "recall": recall_score(y_val, y_pred),
            "f1": f1_score(y_val, y_pred),
            "roc_auc": roc_auc_score(y_val, y_proba),
        }

        mlflow.log_params(params)
        mlflow.log_metrics(metriques)
        mlflow.set_tag("model_type", "LogisticRegression")
        mlflow.sklearn.log_model(model, name="model", input_example=X_val.head(3))
        log_figures(y_val, y_pred, y_proba)

    return metriques["f1"]


if __name__ == "__main__":
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=30)
    print("meilleur f1 :", study.best_value)
    print("meilleurs params :", study.best_params)
