from scipy.stats import loguniform
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (train_test_split,
     cross_val_score, GridSearchCV, RandomizedSearchCV)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, roc_auc_score

X, y = load_breast_cancer(return_X_y=True)   # 0 = malignant
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=1)

logit = make_pipeline(StandardScaler(), LogisticRegression())
svm = make_pipeline(StandardScaler(), SVC())
for name, m in (("Logistic", logit), ("SVM", svm)):
    s = cross_val_score(m, Xtr, ytr, cv=5, scoring="roc_auc")
    print(f"{name:9}AUC {s.mean():.4f} SD {s.std(ddof=1):.4f}")

grid = GridSearchCV(svm, {"svc__C": [0.1, 1, 10, 100],
        "svc__gamma": [0.001, 0.01, 0.03, 0.1]},
        cv=5, scoring="roc_auc").fit(Xtr, ytr)
print("Grid  :", grid.best_params_, round(grid.best_score_, 4))
table = grid.cv_results_["mean_test_score"].reshape(4, 4)
print(table.round(3))              # row = C, column = gamma
rand = RandomizedSearchCV(svm, {
        "svc__C": loguniform(0.01, 100),
        "svc__gamma": loguniform(0.0001, 1)}, n_iter=16,
        cv=5, scoring="roc_auc", random_state=0)
b = rand.fit(Xtr, ytr).best_params_
print(f"Random: C = {b['svc__C']:.2f}, gamma = "
      f"{b['svc__gamma']:.3f}, {rand.best_score_:.4f}")

best = grid.best_estimator_                     # final test
p, score = best.predict(Xte), best.decision_function(Xte)
print("Confusion matrix:", confusion_matrix(yte, p).tolist())
print("Test AUC:", round(roc_auc_score(yte, score), 4))
k = (p != yte).nonzero()[0]                    # error analysis
print("Wrong cases:", k.tolist(), " real:", yte[k].tolist())
print("Their scores:", score[k].round(2).tolist())
print("Scores from -1 to 1:", (abs(score) < 1).sum(), "cases")
