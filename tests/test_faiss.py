import faiss
import numpy as np

vector = np.array([[1.0, 2.0],
    [2.0, 3.0],
    [5.0, 6.0]],dtype = "float32")

index = faiss.IndexFlatL2(2)

index.add(vector)

print("total vectors :",index.ntotal)

query = np.array([[1.0, 2.0]], dtype="float32")

distances, indices = index.search(query, 2)

print("Distances:", distances)
print("Indices:", indices)