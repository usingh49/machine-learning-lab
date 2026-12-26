import numpy as np
from sklearn.datasets import load_iris, make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import (KMeans, DBSCAN,
                             AgglomerativeClustering)
from sklearn.metrics import (silhouette_score,
                             adjusted_rand_score)

iris = load_iris()                       # labels to compare
X = StandardScaler().fit_transform(iris.data)
pca = PCA(2).fit(X)                      # 4 columns -> 2
print("Variance kept by 2 components:",
      pca.explained_variance_ratio_.sum().round(3))
print("K   WCSS   silhouette")
for k in range(2, 7):
    km = KMeans(k, n_init=10, random_state=1).fit(X)
    print(k, f"{km.inertia_:7.1f}",
          f"{silhouette_score(X, km.labels_):8.3f}")

def report(name, data, groups, real):
    print(f"{name:14s}{silhouette_score(data, groups):7.3f}"
          f"{adjusted_rand_score(real, groups):11.3f}   ",
          np.unique(groups, return_counts=True)[1].tolist())

print("Method     silhouette  agreement   sizes")
km = KMeans(3, n_init=10, random_state=1)
ward = AgglomerativeClustering(3, linkage="ward")
report("Iris K-Means", X, km.fit_predict(X), iris.target)
report("Iris Ward", X, ward.fit_predict(X), iris.target)

M, t = make_moons(300, noise=0.06, random_state=1)
km = KMeans(2, n_init=10, random_state=1)
db = DBSCAN(eps=0.2, min_samples=5).fit(M)
report("Moons K-Means", M, km.fit_predict(M), t)
report("Moons DBSCAN", M, db.labels_, t)
print("Noise points of DBSCAN:", (db.labels_ == -1).sum())
