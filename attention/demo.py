import numpy as np
from scaled_attention import scaled_dot_product_attention


Q = np.array([[[1, 0],
               [0, 1]]], dtype=float)

K = np.array([[[1, 0],
               [0, 1]]], dtype=float)

V = np.array([[[5, 5],
               [1, 1]]], dtype=float)

output, weights = scaled_dot_product_attention(Q, K, V)

print("Attention Output:\n", output)
print("\nAttention Weights:\n", weights)
