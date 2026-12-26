import numpy as np, pandas as pd

def loans(n=1200, seed=5):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({
        "income":  r.gamma(4, 2, n).round(1),      # lakh
        "loan":    r.gamma(3, 2, n).round(1),      # lakh
        "age":     r.integers(21, 60, n),
        "history": r.choice(["good", "none", "bad"], n,
                            p=[0.55, 0.30, 0.15]),
        "job":     r.choice(["salary", "business", "other"],
                            n, p=[0.6, 0.3, 0.1])})
    s = (0.45*d.income - 0.50*d.loan + 0.02*(d.age - 40)
         + d.history.map({"good": 1.2, "none": 0, "bad": -2.2})
         + r.logistic(0, 0.8, n))
    d["approved"] = (s > 0).astype(int)
    return d
