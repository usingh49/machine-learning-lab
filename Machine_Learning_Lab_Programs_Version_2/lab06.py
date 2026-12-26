import pandas as pd
from loan_data import loans
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (BaggingClassifier,
        RandomForestClassifier, GradientBoostingClassifier)
from sklearn.metrics import accuracy_score, roc_auc_score

d = loans(3000, seed=9)
X = pd.get_dummies(d.drop(columns="approved"))
y = d["approved"]
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=1)

tree = DecisionTreeClassifier(random_state=1)
models = {"One tree": tree,
  "Bagging": BaggingClassifier(tree, 200, random_state=1),
  "Random Forest": RandomForestClassifier(200,
                      oob_score=True, random_state=1),
  "Boosting": GradientBoostingClassifier(random_state=1)}
print("Model          Train  Test   AUC")
for name, m in models.items():
    m.fit(Xtr, ytr)
    a = accuracy_score(ytr, m.predict(Xtr))
    b = accuracy_score(yte, m.predict(Xte))
    c = roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
    print(f"{name:14s}{a:6.3f}{b:7.3f}{c:7.3f}")

rf = models["Random Forest"]
print("OOB accuracy:", round(rf.oob_score_, 3))
imp = pd.Series(rf.feature_importances_, X.columns)
print(imp.sort_values(ascending=False).head(5)
         .round(3).to_string())
