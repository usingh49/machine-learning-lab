import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (StandardScaler,
        MinMaxScaler, FunctionTransformer)

df = pd.DataFrame({                 # small house price table
    "area":  [650, 800, np.nan, 1200, 1500, 800, 950, 9500],
    "rooms": [1, 2, 2, 3, np.nan, 2, 2, 3],
    "price": [32, 41, 45, 66, 80, 41, 50, 71]})
print("Missing:", df.isna().sum().to_dict())
print("Duplicate rows:", int(df.duplicated().sum()))
df = df.drop_duplicates()

q1, q3 = df["area"].quantile([0.25, 0.75])      # IQR rule
low, high = q1 - 1.5*(q3 - q1), q3 + 1.5*(q3 - q1)
bad = (df["area"] < low) | (df["area"] > high)
print("Limits:", round(low), round(high),
      " Outliers:", df.loc[bad, "area"].tolist())
df.loc[bad, "area"] = np.nan        # mark as missing

fill = SimpleImputer(strategy="median")
clean = fill.fit_transform(df[["area", "rooms"]])
print("Filled area:", clean[:, 0].astype(int).tolist())

mm = MinMaxScaler().fit_transform(clean)
st = StandardScaler().fit_transform(clean)
print("Min-max :", mm[:, 0].round(2).tolist())
print("Standard:", st[:, 0].round(2).tolist())

pipe = make_pipeline(SimpleImputer(strategy="median"),
                     FunctionTransformer(np.log1p),
                     StandardScaler())
Z = pipe.fit_transform(df[["area", "rooms"]])
print("Pipeline: mean", (Z.mean(0).round(2) + 0).tolist(),
      " SD", Z.std(0).round(2).tolist())
new = pd.DataFrame({"area": [1000], "rooms": [np.nan]})
print("New flat:", pipe.transform(new).round(2).tolist())
