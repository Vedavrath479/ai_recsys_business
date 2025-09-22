import streamlit as st
import pandas as pd, numpy as np, os, joblib
from sklearn.metrics.pairwise import cosine_similarity

BASE = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE, "data")
ART_DIR = os.path.join(BASE, "artifacts")
os.makedirs(ART_DIR, exist_ok=True)

@st.cache_data
def load_data():
    interactions = pd.read_csv(os.path.join(DATA_DIR, "interactions.csv"))
    items = pd.read_csv(os.path.join(DATA_DIR, "items.csv"))
    return interactions, items

@st.cache_resource
def load_or_build():
    pkl_path = os.path.join(ART_DIR, "item_item_sim.pkl")
    if not os.path.exists(pkl_path):
        from src.train_model import sim, item_index  # fallback build if running in dev
        joblib.dump({"similarity": sim, "item_index": item_index}, pkl_path)
    obj = joblib.load(pkl_path)
    item_meta = pd.read_csv(os.path.join(ART_DIR, "items_meta.csv")) if os.path.exists(os.path.join(ART_DIR, "items_meta.csv")) else pd.read_csv(os.path.join(DATA_DIR, "items.csv"))
    return obj["similarity"], obj["item_index"], item_meta

st.title("🧠 AI-Powered Recommendation Engine (Business-Focused)")
interactions, items = load_data()
sim, item_index, item_meta = load_or_build()

user_ids = sorted(interactions["user_id"].unique().tolist())
user_id = st.selectbox("Select a user", user_ids)

def recommend_for_user(uid, k=5):
    bought = interactions[interactions.user_id==uid]["item_id"].unique().tolist()
    if not bought:
        return []
    scores = np.zeros(len(item_index))
    for it in bought:
        if it in item_index:
            j = item_index.index(it)
            scores += sim[j]
    # don't recommend already bought
    for it in bought:
        if it in item_index:
            scores[item_index.index(it)] = -1e9
    topk_idx = np.argsort(scores)[-k:][::-1]
    recs = [item_index[idx] for idx in topk_idx]
    return recs

k = st.slider("Top-K recommendations", 1, 10, 5)
recs = recommend_for_user(user_id, k=k)
st.subheader("Recommended Items")
if recs:
    st.dataframe(item_meta[item_meta.item_id.isin(recs)].reset_index(drop=True))
else:
    st.info("No recommendations available.")

st.subheader("Business KPI Simulation")
ctr_lift = st.slider("Assumed CTR lift (%)", 0, 30, 12)
aov = st.number_input("Current Avg Order Value ($)", min_value=1.0, value=60.0, step=1.0)
base_ctr = st.slider("Base CTR (%)", 1, 20, 5)

new_ctr = base_ctr * (1 + ctr_lift/100.0)
uplift_revenue = (new_ctr - base_ctr) / 100.0 * aov * 1000  # for 1000 impressions
st.metric("Projected CTR (%)", f"{new_ctr:.2f}")
st.metric("Projected Revenue Uplift (per 1k impressions)", f"${uplift_revenue:,.2f}")
st.caption("Adjust assumptions to demonstrate business impact in interviews.")
