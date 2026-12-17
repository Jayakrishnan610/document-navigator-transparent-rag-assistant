from sklearn.metrics.pairwise import cosine_similarity
vector_a = [[1, 0]]
vector_b = [[0.9, 0.1]]

similarity = cosine_similarity(vector_a, vector_b)
print("Cosine Similarity:", similarity[0][0])