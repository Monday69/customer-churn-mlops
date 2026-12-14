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

## serveur mlflow

a lancer depuis la racine du projet, dans un terminal a part :

mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db

le backend sqlite est obligatoire ici : avec le backend fichier par defaut (./mlruns) le model registry n'est pas disponible. la base mlflow.db et le dossier mlartifacts/ sont ignores par git.

## execution

serveur mlflow deja lance, dans l'ordre :

python src/train_rf.py
python src/train_lr.py
python src/evaluate_best.py

train_rf.py : etude optuna random forest, 30 trials, parent run study_RandomForest, un child run par trial (params, 5 metriques, roc_curve.png, confusion_matrix.png, modele).
train_lr.py : etude optuna logistic regression, 30 trials, parent run study_LogisticRegression, meme log.
evaluate_best.py : compare les deux etudes, reentraine la meilleure config sur train + validation, evalue sur le test, enregistre le modele dans le model registry.

## resultats dans l'interface

http://127.0.0.1:5000

experiment Telco_Customer_Churn_Optuna : tous les runs
parent study_RandomForest / study_LogisticRegression : best_f1 et meilleurs params
child trial_N : params, metriques (accuracy, precision, recall, f1, roc_auc), artefacts, modele
onglet models : versions enregistrees par evaluate_best.py

## reproductibilite

seeds fixees a 42 : split train / validation / test, random_state des modeles, sampler tpe d'optuna.
meme csv et meme fonction load_and_preprocess_data pour les deux membres du binome, donc split identique.

## scores

random forest, meilleur f1 validation : 0.6516
params du meilleur trial : n_estimators 201, max_depth 18, min_samples_split 14, min_samples_leaf 7, max_features sqrt, class_weight balanced
logistic regression : a completer
test final : a completer
