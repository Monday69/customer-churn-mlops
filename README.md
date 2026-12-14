# telco customer churn - mlops

tp en binome. prediction du churn client (dataset kaggle telco customer churn) avec git, optuna et mlflow.

## structure

data/  dataset (7043 clients, cible churn)
src/  scripts python
mlflow.db et mlartifacts/  crees par le serveur mlflow, non versionnes

## installation

conda create -n mlflow-env python=3.12 -y
conda activate mlflow-env
pip install -r requirements.txt
