import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.cluster import kmeans_plusplus
from matplotlib.animation import FuncAnimation

matplotlib.use("TkAgg")

iris = load_iris()
X = iris.data

pca = PCA(n_components=2)
X = pca.fit_transform(X)


def find_elbow_by_angle(k_values, inertia_values):
    x = np.array(k_values, dtype=float)
    y = np.array(inertia_values, dtype=float)

    # 🔹 Нормализуем оси к [0, 1]. Без этого масштаб WCSS "сплющивает" углы.
    x_norm = (x - x.min()) / (x.max() - x.min())
    y_norm = (y - y.min()) / (y.max() - y.min())

    angles = []
    for i in range(1, len(k_values) - 1):
        A = np.array([x_norm[i - 1], y_norm[i - 1]])
        B = np.array([x_norm[i], y_norm[i]])
        C = np.array([x_norm[i + 1], y_norm[i + 1]])

        AB = A - B
        CB = C - B

        cos_angle = np.dot(AB, CB) / (np.linalg.norm(AB) * np.linalg.norm(CB))
        angles.append(cos_angle)

    # Максимальный косинус = минимальный угол = самый резкий изгиб
    best_index = np.argmax(angles) + 1
    return k_values[best_index]


def compute_sum_of_square_within_cluster(X, k):
    centers, indices = kmeans_plusplus(X, n_clusters=k)
    labels = np.zeros(len(X))
    for _ in range(10):
        for i, x in enumerate(X):
            labels[i] = np.argmin(np.linalg.norm(x - centers, axis=1))
        for j in range(k):
            cluster_points = X[labels == j]
            if len(cluster_points) > 0:
                centers[j] = cluster_points.mean(axis=0)

    sswc = sum(np.linalg.norm(x - centers[int(labels[i])]) ** 2 for i, x in enumerate(X))
    return sswc


def find_elbow_by_threshold(k_values, inertia_values, threshold=0.1):
    """
    Находит k, после которого относительное улучшение WCSS < threshold
    threshold=0.1 → улучшение менее 10% считаем несущественным
    """
    improvements = []
    for i in range(len(inertia_values) - 1):
        # Относительное уменьшение WCSS
        imp = (inertia_values[i] - inertia_values[i + 1]) / inertia_values[i]
        improvements.append(imp)

    # Ищем первое k, где улучшение падает ниже порога
    for i, imp in enumerate(improvements):
        if imp < threshold:
            return k_values[i]

    # Если порог не достигнут — возвращаем последнее k
    return k_values[-1]


cluster_count = range(1, 10)
sum_of_square_within_cluster = [compute_sum_of_square_within_cluster(X, k) for k in cluster_count]

plt.figure()
plt.plot(cluster_count, sum_of_square_within_cluster, marker="o")
plt.xlabel("k")
plt.ylabel("WCSS (Sum of Squares)")
plt.title("Elbow Method")
plt.grid(True, alpha=0.3)
plt.show()

k = find_elbow_by_threshold(list(cluster_count), sum_of_square_within_cluster, threshold=0.50)

print(f" Метод локтя определил k = {k}")

centroids, _ = kmeans_plusplus(X, n_clusters=k)
steps_centroids = []
steps_labels = []

for iteration in range(15):
    labels = np.zeros(len(X))
    for i, x in enumerate(X):
        labels[i] = np.argmin(np.linalg.norm(x - centroids, axis=1))

    steps_centroids.append(centroids.copy())
    steps_labels.append(labels.copy())

    new_centroids = np.zeros_like(centroids)
    for j in range(k):
        cluster_points = X[labels == j]
        new_centroids[j] = cluster_points.mean(axis=0) if len(cluster_points) > 0 else centroids[j]

    if np.allclose(new_centroids, centroids):
        break
    centroids = new_centroids

fig, ax = plt.subplots()
# 🔹 Динамическая палитра под любое k
cmap = matplotlib.colormaps["tab10"]
colors = cmap(np.arange(k))


def update(frame):
    ax.clear()
    labels = steps_labels[frame]
    current_centroids = steps_centroids[frame]

    for i in range(k):
        cluster = X[labels == i]
        if len(cluster) > 0:
            ax.scatter(cluster[:, 0], cluster[:, 1], color=colors[i], label=f"Cluster {i}")

    ax.scatter(current_centroids[:, 0], current_centroids[:, 1],
               color="black", marker="X", s=200, zorder=5, label="Centroids")
    ax.set_title(f"K-means iteration {frame + 1}")
    ax.legend(loc="upper right", fontsize=8)


ani = FuncAnimation(fig, update, frames=len(steps_centroids), interval=800)
ani.save("kmeans.gif", writer="pillow", fps=2)
plt.show()