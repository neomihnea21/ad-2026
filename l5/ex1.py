import numpy as np 
import matplotlib.pyplot as plt

dataset = np.random.multivariate_normal(mean = [5, 10, 2], cov = [[3, 2, 2], [2, 10, 1], [2, 1, 2]], size =  500)


# part 2: this is where handmade PCA starts
dataset -= np.mean(dataset, axis=0, keepdims=True)

covariance = dataset.T @ dataset

vals, vectors = np.linalg.eigh(covariance)
variance_ratios = vals / np.sum(vals)

explained_variance = np.cumsum(variance_ratios)
dim = np.arange(1, 4)

plt.plot(dim, explained_variance, color = 'green')
plt.bar(dim, variance_ratios, color = 'yellow')
plt.savefig("ex4-variance.pdf")
plt.clf()


# part 3: here we check who is outlying wrt component 3
vectors /= np.linalg.norm(vectors, axis=0)
representations = dataset @ vectors


relevant_feature = representations[:, 1]

low_bar, high_bar = np.quantile(relevant_feature, [0.05, 0.95])
inlier_mask = (relevant_feature >= low_bar) & (relevant_feature <= high_bar)

inlier_indices = np.where(inlier_mask)[0].tolist()
outlier_indices = np.where(~inlier_mask)[0].tolist()

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(
    dataset[inlier_indices, 0],
    dataset[inlier_indices, 1],
    dataset[inlier_indices, 2],
    c="skyblue",
    label="Inliers",
    alpha=0.7,
)

ax.scatter(
    dataset[outlier_indices, 0],
    dataset[outlier_indices, 1],
    dataset[outlier_indices, 2],
    c="red",
    label="Outliers",
    alpha=0.9,
)
plt.savefig("ex1-dimension-2.pdf")

# part 4: doing the same with distance from the mean
representations -= np.mean(representations, axis=0, keepdims= True)
norms = np.linalg.norm(representations, axis=1)

low_bar, high_bar = np.quantile(norms, [0.05, 0.95])
inlier_mask = (norms >= low_bar) & (norms <= high_bar)

inlier_indices = np.where(inlier_mask)[0].tolist()
outlier_indices = np.where(~inlier_mask)[0].tolist()

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(
    dataset[inlier_indices, 0],
    dataset[inlier_indices, 1],
    dataset[inlier_indices, 2],
    c="skyblue",
    label="Inliers",
    alpha=0.7,
)

ax.scatter(
    dataset[outlier_indices, 0],
    dataset[outlier_indices, 1],
    dataset[outlier_indices, 2],
    c="red",
    label="Outliers",
    alpha=0.9,
)
plt.savefig("ex1-anomaly-on-norms.pdf")