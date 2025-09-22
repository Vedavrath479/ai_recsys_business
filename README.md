# AI-Powered Business Recommendation Engine

**Goal:** Predict next-best products and quantify business impact (CTR, AOV uplift).

## Run locally
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Structure
- `data/` synthetic `interactions.csv`, `items.csv`
- `src/train_model.py` builds item-item similarity + saves artifacts
- `app/streamlit_app.py` interactive recommendations + KPI simulation

## Metrics
- Ranking: Precision@K, Recall@K, NDCG
- Business: Click-through lift, average order value uplift

## Notes
This starter uses **item-item cosine similarity** (fast, interpretable). You can extend to **matrix factorization** or **Neural CF**.
