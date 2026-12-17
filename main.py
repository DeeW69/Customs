"""Implémentation de K-means en Python standard."""

from math import dist, isfinite
import random


class KMeans:
    """Regroupe des observations selon leur distance euclidienne."""

    def __init__(self, n_clusters, tolerance=1e-4, max_iter=300, random_state=None):
        # Sans graine fournie, on en tire une au hasard à chaque création du modèle.
        if random_state is None:
            random_state = random.randrange(2**32)
        self.random_state = random_state
        print(self.random_state)
        
        print(f"random state: {random_state}")
        if not isinstance(n_clusters, int) or isinstance(n_clusters, bool) or n_clusters < 1:
            raise ValueError("n_clusters doit être un entier strictement positif.")
        if not isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance doit être un nombre fini et positif ou nul.")
        if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
            raise ValueError("max_iter doit être un entier strictement positif.")

        self.n_clusters = n_clusters
        self.tolerance = tolerance
        self.max_iter = max_iter
        self.random_state = random_state
        self.centroids = []

    @staticmethod
    def _read_points(X, dimension=None):
        points = [tuple(float(value) for value in row) for row in X]
        if dimension is None:
            if not points or not points[0]:
                raise ValueError("X doit contenir au moins une observation et une variable.")
            dimension = len(points[0])
        if any(len(point) != dimension for point in points):
            raise ValueError(f"Chaque observation doit comporter {dimension} variables.")
        if any(not isfinite(value) for point in points for value in point):
            raise ValueError("Toutes les valeurs doivent être finies.")
        return points

    @staticmethod
    def _closest_centroid(point, centroids):
        return min(range(len(centroids)), key=lambda index: dist(point, centroids[index]))

    def fit(self, X):
        """Apprend les centroïdes à partir des observations de X."""
        points = self._read_points(X)
        unique_points = list(dict.fromkeys(points))
        if self.n_clusters > len(unique_points):
            raise ValueError("X doit contenir au moins n_clusters observations distinctes.")

        # Les positions initiales doivent avoir la même dimension que X.
        centroids = random.Random(self.random_state).sample(unique_points, self.n_clusters)

        for _ in range(self.max_iter):
            clusters = [[] for _ in centroids]
            for point in points:
                index = self._closest_centroid(point, centroids)
                clusters[index].append(point)

            new_centroids = []
            for centroid, cluster in zip(centroids, clusters):
                # Un groupe vide conserve sa dernière position.
                if cluster:
                    centroid = tuple(sum(column) / len(cluster) for column in zip(*cluster))
                new_centroids.append(centroid)

            movement = max(dist(old, new) for old, new in zip(centroids, new_centroids))
            centroids = new_centroids
            if movement <= self.tolerance:
                break

        self.centroids = centroids
        return self

    def predict(self, X):
        """Renvoie l'indice du centroïde le plus proche de chaque observation."""
        if not self.centroids:
            raise RuntimeError("Appelez fit() avant predict().")
        points = self._read_points(X, dimension=len(self.centroids[0]))
        return [self._closest_centroid(point, self.centroids) for point in points]
