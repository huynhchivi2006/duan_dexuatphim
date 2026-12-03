"""Page 3: K-Means Clustering Explorer for Movies and Amazon All_Beauty."""

from pathlib import Path
import sys
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.loader import load_domain_data, load_domain_models

st.set_page_config(page_title="Clustering Explorer", page_icon="🧩", layout="wide")
st.title("🧩 Phân Cụm K-Means Trên Không Gian Semantic Embeddings")

domain_label = st.radio(
    "Chọn miền dữ liệu",
    ["🎬 Phim (TMDB 5000)", "💄 Mỹ phẩm (Amazon All_Beauty)"],
    horizontal=True,
)
domain = "movies" if domain_label.startswith("🎬") else "amazon"
items_df, _ = load_domain_data(domain)
content_engine, _ = load_domain_models(domain)

cm = content_engine.clustering_metrics
m1, m2, m3, m4 = st.columns(4)
m1.metric("Số cụm (K)", cm.get("n_clusters", 0))
m2.metric("Silhouette Score", f"{cm.get('silhouette_score', 0.0):.4f}")
m3.metric("Davies-Bouldin Index", f"{cm.get('davies_bouldin_index', 0.0):.4f}")
m4.metric("Calinski-Harabasz", f"{cm.get('calinski_harabasz_index', 0.0):.2f}")

plot_df = pd.DataFrame({
    "PCA_1": content_engine.coords_2d[:, 0],
    "PCA_2": content_engine.coords_2d[:, 1],
    "Cluster": content_engine.kmeans_labels.astype(str),
    "Title": items_df["title"],
})
fig = px.scatter(plot_df, x="PCA_1", y="PCA_2", color="Cluster", hover_data=["Title"], opacity=0.72, height=540)
st.plotly_chart(fig, width="stretch")

sel_c = st.selectbox("Xem chi tiết cụm", sorted(set(content_engine.kmeans_labels.tolist())))
mask = content_engine.kmeans_labels == sel_c
cols_show = ["title", "genres_str", "vote_average"] if domain == "movies" else ["title", "brand", "average_rating", "price"]
st.dataframe(items_df.loc[mask, cols_show].head(30), width="stretch")
