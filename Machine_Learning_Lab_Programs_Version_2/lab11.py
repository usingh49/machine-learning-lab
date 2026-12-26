import numpy as np, keras
from keras import layers

keras.utils.set_random_seed(1)
rng = np.random.default_rng(1)
day = np.arange(1500)                    # daily temperature
temp = (25 + 8*np.sin(2*np.pi*day/365)
        + 2*np.sin(2*np.pi*day/7)
        + rng.normal(0, 0.7, 1500))
mean, sd = temp[:1200].mean(), temp[:1200].std()
z = (temp - mean) / sd            # scale with training part

w = 14                                   # window of 14 days
X = np.stack([z[i:i+w] for i in range(len(z) - w)])[..., None]
y = z[w:]
Xtr, ytr, Xte, yte = X[:1186], y[:1186], X[1186:], y[1186:]
print("Training:", Xtr.shape, " Test:", Xte.shape)

rmse = lambda a, b: float(np.sqrt(np.mean((a - b)**2)) * sd)
print("Same as yesterday: RMSE",
      round(rmse(Xte[:, -1, 0], yte), 2), "degrees")
print("Network    Weights  RMSE, 25 epochs  100 epochs")
for layer in (layers.SimpleRNN, layers.LSTM, layers.GRU):
    m = keras.Sequential([layers.Input((w, 1)), layer(24),
                          layers.Dense(1)])
    m.compile("adam", "mse")
    print(f"{layer.__name__:9s}{m.count_params():8d}", end="")
    for epochs in (25, 75):               # 25, then 75 more
        m.fit(Xtr, ytr, epochs=epochs, verbose=0)
        p = m.predict(Xte, verbose=0)[:, 0]
        print(f"{rmse(p, yte):14.2f}", end="")
    print()
