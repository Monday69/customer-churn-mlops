import mlflow
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from preprocessing import load_and_preprocess_data

# Configuration MLflow imposee par le sujet
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")

# Donnees et split communs aux deux membres du binome
X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess_data()


def objective(trial):
    # Espace de recherche impose pour la random forest
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }

    # un child run par trial, rattache au parent study_RandomForest
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)

        # evaluation sur la validation, le test reste de cote
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "recall": recall_score(y_val, y_pred),
            "f1": f1_score(y_val, y_pred),
            "roc_auc": roc_auc_score(y_val, y_proba),
        }

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

    return metrics["f1"]


if __name__ == "__main__":
    # une etude optuna = un parent run mlflow
    with mlflow.start_run(run_name="study_RandomForest"):
        study = optuna.create_study(
            study_name="study_RandomForest", direction="maximize"
        )
        study.optimize(objective, n_trials=30)

        print(f"meilleur f1 (validation) : {study.best_value:.4f}")
