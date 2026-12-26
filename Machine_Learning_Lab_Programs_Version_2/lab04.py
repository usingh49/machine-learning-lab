import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (PolynomialFeatures,
                                   StandardScaler)
from sklearn.linear_model import (LinearRegression,
                                  Ridge, Lasso)
from sklearn.metrics import (mean_absolute_error,
                             mean_squared_error, r2_score)

rng = np.random.default_rng(3)       # advertising data (made)
tv, radio, paper = rng.uniform(0, 100, (3, 120))
sales = (5 + 0.12*tv + 0.10*radio + 0.0015*tv*radio
         + rng.normal(0, 1.5, 120))
X = np.c_[tv, radio, paper]
Xtr, Xte, ytr, yte = train_test_split(
    X, sales, test_size=0.25, random_state=1)

def poly(model, d):
    return make_pipeline(PolynomialFeatures(d,
           include_bias=False), StandardScaler(), model)

models = {"Linear": LinearRegression(),
          "Polynomial 2": poly(LinearRegression(), 2),
          "Polynomial 5": poly(LinearRegression(), 5),
          "Ridge, degree 5": poly(Ridge(1.0), 5),
          "Lasso, degree 5": poly(Lasso(0.05,
                                  max_iter=100000), 5)}
print("                Training       Test data")
print("Model              MSE     MAE    MSE     R2")
for name, m in models.items():
    t = m.fit(Xtr, ytr).predict(Xtr)
    p = m.predict(Xte)
    print(f"{name:16s}{mean_squared_error(ytr, t):6.2f}"
          f"{mean_absolute_error(yte, p):8.2f}"
          f"{mean_squared_error(yte, p):7.2f}"
          f"{r2_score(yte, p):7.3f}")
w = models["Lasso, degree 5"][-1].coef_
print("Weights:", len(w), " Zero after Lasso:", sum(w == 0))
