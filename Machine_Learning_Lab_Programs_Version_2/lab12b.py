import numpy as np, keras
import matplotlib.pyplot as plt
from keras import layers
from sklearn.datasets import load_digits

keras.utils.set_random_seed(1)
X = load_digits().data / 16.0            # 64 values, 0 to 1
Xtr, Xte = X[:1500], X[1500:]
enc = keras.Sequential([layers.Input((64,)),
        layers.Dense(32, activation="relu"), layers.Dense(8)])
dec = keras.Sequential([layers.Input((8,)),
        layers.Dense(32, activation="relu"),
        layers.Dense(64, activation="sigmoid")])
ae = keras.Sequential([enc, dec])
ae.compile("adam", "mse")
ae.fit(Xtr, Xtr, epochs=60, batch_size=32, verbose=0)
print("Copy error (MSE):", round(ae.evaluate(Xte, Xte,
                                 verbose=0), 4))
print("Error of the mean image:",
      round(float(np.mean((Xte - Xtr.mean(0))**2)), 4))
code = enc.predict(Xte[:1], verbose=0)
print("Code:", code[0].astype(float).round(1).tolist())

copy = dec.predict(code, verbose=0)[0]
fig, ax = plt.subplots(1, 2)             # digit and copy
ax[0].imshow(Xte[0].reshape(8, 8), cmap="gray_r")
ax[1].imshow(copy.reshape(8, 8), cmap="gray_r")
plt.savefig("lab12b.png")
