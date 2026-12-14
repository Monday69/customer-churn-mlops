# telco customer churn - mlops

tp en binome. prediction du churn client (dataset kaggle telco customer churn) avec git, optuna et mlflow.

## structure

```
data/                 dataset (7043 clients, cible churn)
notebooks/eda.ipynb   analyse exploratoire
src/preprocessing.py  pretraitement et split commun aux deux membres du binome
src/train_rf.py       etude optuna random forest (etudiant A)
src/train_lr.py       etude optuna logistic regression (etudiant B)
src/evaluate_best.py  choix du meilleur modele, evaluation sur le test, model registry
```

mlflow.db et mlartifacts/ sont crees par le serveur mlflow et ne sont pas versionnes.

## installation

```bash
conda create -n mlflow-env python=3.12 -y
conda activate mlflow-env
pip install -r requirements.txt
```

attention a la version de scikit-learn : elle est figee a 1.7.2 car a partir de 1.8 le parametre penalty de LogisticRegression est supprime.

## serveur mlflow

a lancer depuis la racine du projet, dans un terminal a part :

```bash
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db
```

le backend sqlite est obligatoire ici : avec le backend fichier par defaut (./mlruns) le model registry n'est pas disponible.

les scripts se connectent avec `mlflow.set_tracking_uri("http://127.0.0.1:5000")` et utilisent l'experiment `Telco_Customer_Churn_Optuna`.

## execution

serveur mlflow deja lance, depuis la racine, dans l'ordre :

```bash
python src/train_rf.py
python src/train_lr.py
python src/evaluate_best.py
```

- train_rf.py : etude optuna random forest, 30 trials, parent run study_RandomForest, un child run trial_N par trial (params, 5 metriques, roc_curve.png, confusion_matrix.png, modele)
- train_lr.py : pareil pour la logistic regression, parent run study_LogisticRegression (+ courbe du f1 au fil des trials sur le parent)
- evaluate_best.py : prend le meilleur trial (f1 validation) de chaque etude, garde le meilleur des deux, le reentraine sur train + validation, l'evalue sur le test et l'enregistre dans le registry sous `telco-churn-best-model`

## resultats dans l'interface

http://127.0.0.1:5000

- experiment Telco_Customer_Churn_Optuna : tous les runs
- parent study_RandomForest / study_LogisticRegression : best_f1 et meilleurs params
- child trial_N : params, metriques (accuracy, precision, recall, f1, roc_auc), artefacts, modele
- run final_model : metriques test_*, roc et matrice de confusion sur le test, comparaison.csv
- onglet models : telco-churn-best-model

## reproduire le meilleur modele

seeds fixees a 42 : split train / validation / test, random_state des modeles, sampler tpe d'optuna. avec les versions du requirements on retrouve exactement les memes trials et les memes scores.

1. lancer le serveur mlflow sur une base vide (supprimer mlflow.db et mlartifacts/ si besoin)
2. lancer les 3 scripts dans l'ordre ci-dessus
3. le modele est ensuite rechargeable depuis le registry :

```python
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
model = mlflow.sklearn.load_model("models:/telco-churn-best-model/1")
```

## scores

meilleur trial de chaque etude, sur la validation :

| modele | trial | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|---|
| random forest | 14 | 0.764 | 0.536 | 0.821 | **0.649** | 0.847 |
| logistic regression | 24 | 0.743 | 0.510 | 0.814 | 0.627 | 0.844 |

- rf : n_estimators 96, max_depth 10, min_samples_split 14, min_samples_leaf 8, max_features log2, class_weight balanced
- lr : C 0.125, solver liblinear, penalty l2, class_weight balanced

modele final (random forest reentraine sur train + validation), sur le test :

| accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|
| 0.775 | 0.557 | 0.747 | 0.638 | 0.845 |

on garde la random forest : meilleur f1 sur la validation (+0.02), qui est la metrique qu'on optimise vu le desequilibre des classes (26.5 % de churn). le roc_auc des deux est quasi le meme donc l'ecart vient surtout du seuil, la rf trouve un meilleur compromis precision / recall. sur le test le f1 reste a 0.638, proche de la validation, donc pas de sur-apprentissage sur le choix des hyperparametres. dans les deux etudes class_weight=balanced gagne, ce qui confirme que le desequilibre est le point important sur ce dataset.
