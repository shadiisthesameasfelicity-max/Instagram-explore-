#By @AtherCore_Channel

import torch
import torch.nn as nn
import torch.optim as optim

data = [
    (1, 10, 1.0),
    (1, 11, 1.0),
    (2, 10, 1.0),
    (2, 13, 1.0),
    (3, 11, 1.0),
    (3, 14, 1.0),
    (4, 12, 1.0),
    (4, 14, 1.0),
    (5, 13, 1.0),
]

user_ids = sorted(list(set([d[0] for d in data])))
item_ids = sorted(list(set([d[1] for d in data])))

user_to_index = {u: i for i, u in enumerate(user_ids)}
item_to_index = {it: i for i, it in enumerate(item_ids)}

num_users = len(user_ids)
num_items = len(item_ids)
embedding_dim = 8


class TwoTowerModel(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.user_mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
        )

        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.item_mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
        )

    def forward(self, user_indices, item_indices):
        u_emb = self.user_embedding(user_indices)
        u_vec = self.user_mlp(u_emb)

        i_emb = self.item_embedding(item_indices)
        i_vec = self.item_mlp(i_emb)

        scores = (u_vec * i_vec).sum(dim=-1)
        return scores, u_vec, i_vec

model = TwoTowerModel(num_users, num_items, embedding_dim)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

user_tensor = torch.tensor([user_to_index[d[0]] for d in data], dtype=torch.long)
item_tensor = torch.tensor([item_to_index[d[1]] for d in data], dtype=torch.long)
rating_tensor = torch.tensor([d[2] for d in data], dtype=torch.float32)

epochs = 1000
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()

    scores, _, _ = model(user_tensor, item_tensor)
    loss = criterion(scores, rating_tensor)

    loss.backward()
    optimizer.step()

    if (epoch + 1) % 200 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

def recommend_two_tower_for_user(original_user_id, top_n=5):
    if original_user_id not in user_to_index:
        raise ValueError("User not found")

    model.eval()
    u_idx = torch.tensor([user_to_index[original_user_id]], dtype=torch.long)

    with torch.no_grad():
        _, u_vec, _ = model(u_idx, torch.tensor([0]))
        u_vec = u_vec.squeeze(0)  # [embedding_dim]

    all_items = torch.arange(num_items, dtype=torch.long)
    with torch.no_grad():
        i_emb = model.item_embedding(all_items)
        i_vec = model.item_mlp(i_emb) 

        scores = torch.matmul(i_vec, u_vec)

    seen_items = [d[1] for d in data if d[0] == original_user_id]
    seen_indices = [item_to_index[it] for it in seen_items]

    scores_filtered = scores.clone()
    scores_filtered[seen_indices] = -1e9

    top_scores, top_indices = torch.topk(scores_filtered, k=min(top_n, num_items))
    index_to_item = {v: k for k, v in item_to_index.items()}

    recs = [(index_to_item[int(i)], float(s)) for s, i in zip(top_scores, top_indices)]
    return recs


target_user = 1
recs_tt = recommend_two_tower_for_user(target_user)
print(f"\n[Two-Tower] Recommendations for user {target_user}:")
for item, score in recs_tt:
    print(f"Item {item} with score {score:.4f}")
