import numpy as np
from search_algorithms import search

# Sample dataset (vectors)
dataset = [
    np.array([1, 2]),
    np.array([2, 3]),
    np.array([3, 4]),
    np.array([5, 5])
]

query = np.array([2, 2])

print("Cosine Search:")
print(search(query, dataset, method="cosine"))

print("\nEuclidean Search:")
print(search(query, dataset, method="euclidean"))

print("\nManhattan Search:")
print(search(query, dataset, method="manhattan"))