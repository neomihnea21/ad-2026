import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from scipy.io import loadmat
from pyod.models.pca import PCA
from pyod.models.kpca import KPCA

d = loadmat("shuttle.mat")
X, y = d['X'], d['y']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.6, random_state=122)

print(X.shape[1])
model = PCA(standardization=True, contamination=0.1)
# for kernel-PCA, it's mostly the same
model.fit(X_train)

y_train_hat = model.predict(X_train)
explained_var = model.detector_.explained_variance_ratio_
cum_explained_var = np.cumsum(explained_var)
k_values = np.arange(1, len(explained_var) + 1)

plt.bar(
    k_values,
    explained_var,
    alpha=0.6,
    color="steelblue",
    label="Individual explained variance",
)
plt.plot(
    k_values,
    cum_explained_var,
    marker="o",
    color="darkred",
    linewidth=2,
    label="Cumulative explained variance",
)
plt.savefig("ex2-kernel-pca.pdf")
y_hat = model.predict(X_test)

ba_test = balanced_accuracy_score(y_test, y_hat)
ba_train = balanced_accuracy_score(y_train_hat, y_train)
print(ba_test, ba_train)