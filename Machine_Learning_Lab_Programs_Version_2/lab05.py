from loan_data import loans              # program given above
from sklearn.model_selection import train_test_split
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (OneHotEncoder,
                                   StandardScaler)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (precision_score, recall_score,
                             f1_score, confusion_matrix)

d = loans()
X, y = d.drop(columns="approved"), d["approved"]
print("Shape:", X.shape, " approved:", round(y.mean(), 3))
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=1)

prep = make_column_transformer(
    (StandardScaler(), ["income", "loan", "age"]),
    (OneHotEncoder(), ["history", "job"]))

models = {"Logistic Regr.": LogisticRegression(),
          "Naive Bayes": GaussianNB(), "SVM": SVC(C=2)}
print("Model          Precision  Recall   F1    TN FP FN TP")
for name, m in models.items():
    p = make_pipeline(prep, m).fit(Xtr, ytr).predict(Xte)
    print(f"{name:15s}{precision_score(yte, p):8.3f}"
          f"{recall_score(yte, p):9.3f}"
          f"{f1_score(yte, p):7.3f}  ",
          *confusion_matrix(yte, p).ravel())
