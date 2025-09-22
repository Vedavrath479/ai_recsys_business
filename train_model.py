import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
import joblib, os

BASE = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE, "data")
ART_DIR = os.path.join(BASE, "artifacts")
os.makedirs(ART_DIR, exist_ok=True)

inter = pd.read_csv(os.path.join(DATA_DIR, "interactions.csv"))
items = pd.read_csv(os.path.join(DATA_DIR, "items.csv"))

# Build user-item matrix (implicit)
ui = inter.pivot_table(index="user_id", columns="item_id", values="purchased", aggfunc="sum", fill_value=0)
item_vecs = ui.T.values
sim = cosine_similarity(item_vecs)
item_index = ui.columns.to_list()

# Save similarity and index
joblib.dump({"similarity": sim, "item_index": item_index}, os.path.join(ART_DIR, "item_item_sim.pkl"))
items.to_csv(os.path.join(ART_DIR, "items_meta.csv"), index=False)

# Simple offline metric: hold-out items per user and compute hit rate @5
def hit_rate_k(k=5):
    np.random.seed(0)
    hits, total = 0, 0
    for u, group in inter.groupby("user_id"):
        bought = group["item_id"].unique()
        if len(bought) < 3: 
            continue
        test_item = np.random.choice(bought)
        train_items = [i for i in bought if i != test_item]
        # Recommend by similarity to train items
        scores = np.zeros(len(item_index))
        for it in train_items:
            if it in item_index:
                j = item_index.index(it)
                scores += sim[j]
        # zero-out already bought
        for it in train_items:
            if it in item_index:
                scores[item_index.index(it)] = -1e9
        topk = np.argsort(scores)[-k:][::-1]
        rec_items = [item_index[idx] for idx in topk]
        hits += int(test_item in rec_items)
        total += 1
    return hits/total if total>0 else 0.0

print(f"Approx. Hit@5: {hit_rate_k(5):.3f}")
print("Saved artifacts to:", ART_DIR)
