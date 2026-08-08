#By @AtherCore_Channel

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

data = {
    "user_id":  [1, 1, 1, 2, 2, 3, 3, 4, 4, 5],
    "item_id":  [10, 11, 12, 10, 13, 11, 14, 12, 14, 13],
    "rating":   [5, 4, 3, 4, 5, 5, 4, 2, 5, 4] 
}

df = pd.DataFrame(data)

user_item_matrix = df.pivot_table(
    index="user_id",
    columns="item_id",
    values="rating"
).fillna(0)

print("User-Item Matrix:")
print(user_item_matrix)

user_sim = cosine_similarity(user_item_matrix)
user_sim_df = pd.DataFrame(
    user_sim,
    index=user_item_matrix.index,
    columns=user_item_matrix.index
)

print("\nUser Similarity Matrix:")
print(user_sim_df.round(2))

def recommend_for_user(target_user_id, top_k_users=2, top_n_items=5):
    if target_user_id not in user_item_matrix.index:
        raise ValueError("User not found in matrix")

    sim_scores = user_sim_df.loc[target_user_id].drop(target_user_id)
    similar_users = sim_scores.sort_values(ascending=False).head(top_k_users)

    target_user_ratings = user_item_matrix.loc[target_user_id]
    unseen_items = target_user_ratings[target_user_ratings == 0].index

    scores = {}
    for item in unseen_items:
        num, den = 0.0, 0.0
        for u, sim in similar_users.items():
            r = user_item_matrix.loc[u, item]
            if r > 0:
                num += sim * r
                den += abs(sim)
        if den > 0:
            scores[item] = num / den

    ranked_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked_items[:top_n_items]

target_user = 1
recs = recommend_for_user(target_user)
print(f"\nRecommendations for user {target_user}:")
for item, score in recs:
    print(f"Item {item} with predicted score {score:.2f}")
