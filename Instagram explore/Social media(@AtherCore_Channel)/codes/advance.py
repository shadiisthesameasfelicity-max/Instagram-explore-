#By @AtherCore_Channel

import numpy as np
import pandas as pd

data = {
    "user_id":  [1, 1, 1, 2, 2, 3, 3, 4, 4, 5],
    "item_id":  [10, 11, 12, 10, 13, 11, 14, 12, 14, 13],
    "rating":   [5, 4, 3, 4, 5, 5, 4, 2, 5, 4]
}
df = pd.DataFrame(data)

user_ids = df["user_id"].unique()
item_ids = df["item_id"].unique()

user_to_index = {u: i for i, u in enumerate(user_ids)}
item_to_index = {it: i for i, it in enumerate(item_ids)}

num_users = len(user_ids)
num_items = len(item_ids)

R = np.zeros((num_users, num_items))
for row in df.itertuples():
    ui = user_to_index[row.user_id]
    ii = item_to_index[row.item_id]
    R[ui, ii] = row.rating

k = 3              
alpha = 0.01       
lambda_reg = 0.1  
epochs = 5000

np.random.seed(42)
U = 0.1 * np.random.randn(num_users, k)
V = 0.1 * np.random.randn(num_items, k)

samples = [
    (user_to_index[row.user_id], item_to_index[row.item_id], row.rating)
    for row in df.itertuples()
]

for epoch in range(epochs):
    np.random.shuffle(samples)
    total_loss = 0
    for u, i, r in samples:
        pred = U[u, :].dot(V[i, :].T)
        e = r - pred

        U[u, :] += alpha * (e * V[i, :] - lambda_reg * U[u, :])
        V[i, :] += alpha * (e * U[u, :] - lambda_reg * V[i, :])

        total_loss += e**2

    if (epoch + 1) % 1000 == 0:
        print(f"Epoch {epoch+1}/{epochs}, MSE: {total_loss/len(samples):.4f}")


def recommend_mf_for_user(original_user_id, top_n=5):
    if original_user_id not in user_to_index:
        raise ValueError("User not found")

    u_idx = user_to_index[original_user_id]
    user_vector = U[u_idx, :]

    preds = user_vector.dot(V.T)

    seen_items = df[df["user_id"] == original_user_id]["item_id"].unique()
    seen_indices = [item_to_index[it] for it in seen_items]

    preds_filtered = preds.copy()
    preds_filtered[seen_indices] = -np.inf

    top_indices = np.argsort(preds_filtered)[::-1][:top_n]
    index_to_item = {v: k for k, v in item_to_index.items()}

    recs = [(index_to_item[i], preds[i]) for i in top_indices]
    return recs

target_user = 1
recs_mf = recommend_mf_for_user(target_user)
print(f"\n[MF] Recommendations for user {target_user}:")
for item, score in recs_mf:
    print(f"Item {item} with predicted score {score:.2f}")
