import keras
import matplotlib.pyplot as plt
from keras import layers
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

keras.utils.set_random_seed(1)
X, y = load_digits(return_X_y=True)      # 8 x 8 images, flat
X = X / 16.0                             # values 0 to 1
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=1)
print("Training:", Xtr.shape, " Test:", Xte.shape)

def ann(act, drop=False):
    m = keras.Sequential([layers.Input((64,))])
    for units in (128, 64):
        m.add(layers.Dense(units))
        if drop: m.add(layers.BatchNormalization())
        m.add(layers.Activation(act))
        if drop: m.add(layers.Dropout(0.3))
    m.add(layers.Dense(10, activation="softmax"))
    m.compile("adam", "sparse_categorical_crossentropy",
              metrics=["accuracy"])
    return m

print("Training loss after 1, 5 and 20 epochs, then the test:")
print("Network            Weights   ep.1  ep.5 ep.20"
      "   loss    acc")
for name, m in [("sigmoid", ann("sigmoid")),
                ("ReLU", ann("relu")),
                ("ReLU + BN + dropout", ann("relu", True))]:
    h = m.fit(Xtr, ytr, epochs=20, batch_size=32, verbose=0)
    L = h.history["loss"]
    loss, acc = m.evaluate(Xte, yte, verbose=0)
    print(f"{name:20s}{m.count_params():6d}{L[0]:7.2f}"
          f"{L[4]:6.2f}{L[19]:6.2f}{loss:7.3f}{acc:7.3f}")
    plt.plot(L, label=name)
plt.legend(); plt.savefig("lab09.png")
p = m.predict(Xte[:5], verbose=0).argmax(1)
print("Predicted:", p.tolist(), " Actual:", yte[:5].tolist())
