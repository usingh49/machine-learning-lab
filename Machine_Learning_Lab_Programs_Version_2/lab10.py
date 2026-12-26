import numpy as np, keras
from keras import layers
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

keras.utils.set_random_seed(1)
d = load_digits()
X = d.images[..., None] / 16.0             # pixels 0 to 1
X = np.array(keras.ops.image.resize(X, (16, 16)))
relu = dict(activation="relu")
print("Images:", X.shape)

def cnn(classes):
    return keras.Sequential([
        layers.Input((16, 16, 1)),
        layers.RandomTranslation(0.06, 0.06),  # augmentation
        layers.Conv2D(16, 3, padding="same", **relu),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, padding="same", **relu),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(64, **relu),
        layers.Dense(classes, activation="softmax")])

def train(m, X, y, size=32):
    m.compile("adam", "sparse_categorical_crossentropy",
              metrics=["accuracy"])
    m.fit(X, y, epochs=15, batch_size=size, verbose=0)

score = lambda m, X, y: m.evaluate(X, y, verbose=0)[1]
Xtr, Xte, ytr, yte = train_test_split(X, d.target,
    test_size=0.2, stratify=d.target, random_state=1)
full = cnn(10)
train(full, Xtr, ytr)
print("CNN, 10 digits: parameters", full.count_params(),
      " accuracy", round(score(full, Xte, yte), 3))

old, new = ytr < 5, ytr >= 5       # old task 0-4, new task 5-9
base = cnn(5)
train(base, Xtr[old], ytr[old])
body = keras.Sequential(base.layers[:-2])   # convolution part
body.trainable = False                      # freeze
Xt, yt = Xte[yte >= 5], yte[yte >= 5] - 5
print("Images  from scratch  transfer")
for n in (15, 25, 50, 100):
    Xs, ys = Xtr[new][:n], ytr[new][:n] - 5
    a = cnn(5)
    b = keras.Sequential([layers.Input((16, 16, 1)), body,
          layers.Dense(64, **relu),
          layers.Dense(5, activation="softmax")])
    train(a, Xs, ys, 8)
    train(b, Xs, ys, 8)
    print(f"{n:4d}{score(a, Xt, yt):12.3f}"
          f"{score(b, Xt, yt):12.3f}")
