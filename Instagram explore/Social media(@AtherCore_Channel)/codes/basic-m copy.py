#By AetherCore
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

# Sample data
data = {
    'User': ['A', 'B', 'C', 'D'],
    'Item1': [5, 3, 0, 1],
    'Item2': [4, 0, 0, 1],
    'Item3': [1, 1, 0, 5],
    'Item4': [0, 0, 5, 4]
}

df = pd.DataFrame(data).set_index('User')

similarity = cosine_similarity(df)
sim_df = pd.DataFrame(similarity, index=df.index, columns=df.index)

# Heatmap 
plt.figure(figsize=(6, 5))
plt.title("User Similarity Heatmap")
plt.imshow(sim_df, cmap='coolwarm', interpolation='nearest')
plt.colorbar(label='Similarity')
plt.xticks(range(len(sim_df.columns)), sim_df.columns)
plt.yticks(range(len(sim_df.index)), sim_df.index)
plt.show()
