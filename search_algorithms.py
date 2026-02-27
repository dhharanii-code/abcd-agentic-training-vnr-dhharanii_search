import numpy as np

# Cosine Similarity
def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_a = np.linalg.norm(vec1)
    norm_b = np.linalg.norm(vec2)
    return dot_product / (norm_a * norm_b)

# Euclidean Distance
def euclidean_distance(vec1, vec2):
    return np.linalg.norm(vec1 - vec2)

# Manhattan Distance
def manhattan_distance(vec1, vec2):
    return np.sum(np.abs(vec1 - vec2))

# Generic Search Function
def search(query_vector, dataset, method="cosine"):
    scores = []

    for index, data_vector in enumerate(dataset):

        if method == "cosine":
            score = cosine_similarity(query_vector, data_vector)

        elif method == "euclidean":
            score = -euclidean_distance(query_vector, data_vector)

        elif method == "manhattan":
            score = -manhattan_distance(query_vector, data_vector)

        scores.append((index, score))

    # Sort results
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    return scores