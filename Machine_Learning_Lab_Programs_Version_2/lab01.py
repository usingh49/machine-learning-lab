import numpy as np, pandas as pd
import matplotlib, sklearn
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

for tool in (np, pd, matplotlib, sklearn):      # check setup
    print(tool.__name__, tool.__version__, end="  ")
print()

iris = load_iris(as_frame=True)                 # load data
df = iris.frame
df.columns = ["sep_len", "sep_wid", "pet_len", "pet_wid",
              "species"]
print("Rows, columns:", df.shape)               # explore
print(df.head(3).to_string())
print("Missing values:", int(df.isna().sum().sum()))
print("Class counts:", df["species"].value_counts().tolist())
plt.scatter(df["pet_len"], df["pet_wid"], c=df["species"])
plt.savefig("lab01.png")                        # picture

X, y = iris.data, iris.target                   # split
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=1)
print("Training:", len(Xtr), " Test:", len(Xte))

base = DummyClassifier().fit(Xtr, ytr)          # baseline
model = LogisticRegression(max_iter=500).fit(Xtr, ytr)
for name, m in (("Baseline", base), ("Model   ", model)):
    p = m.predict(Xte)
    print(name, "accuracy:", round(accuracy_score(yte, p), 3))
print("Confusion matrix:", confusion_matrix(yte, p).tolist())
