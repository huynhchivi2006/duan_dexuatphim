"""Trang 4: Clustering Visualization - Trực quan hóa phân cụm K-Means trên không gian 2D."""

from pathlib import Path
import sys
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.loader import get_experiment_results, get_movies_df, get_recommenders

st.set_page_config(page_title="Clustering Visualization", page_icon="🧩", layout="wide")
st.title("🧩 Trực Quan Hóa Phân Cụm K-Means")

movies_df = get_movies_df()
recommenders = get_recommenders()
exp_data = get_experiment_results()
km_model = recommenders["Embeddings + K-Means"]

cm = km_model.clustering_metrics
m1, m2, m3, m4 = st.columns(4)
m1.metric("Số cụm (K)", cm.get("n_clusters", km_model.n_clusters))
m2.metric("Silhouette Score", f"{cm.get('silhouette_score', 0.0):.4f}")
m3.metric("Davies-Bouldin Index", f"{cm.get('davies_bouldin_index', 0.0):.4f}")
m4.metric("Calinski-Harabasz", f"{cm.get('calinski_harabasz_index', 0.0):.2f}")

if "kmeans" in exp_data:
    with st.expander("📈 Kết quả khảo sát tối ưu số cụm K", expanded=False):
        km_exp = exp_data["kmeans"]
        c1, c2 = st.columns(2)
        with c1:
            fig_sil = px.line(km_exp, x="n_clusters", y="silhouette_score", markers=True, title="Silhouette Score theo K")
            st.plotly_chart(fig_sil, width="stretch")
        with c2:
            fig_db = px.line(km_exp, x="n_clusters", y="davies_bouldin_index", markers=True, title="Davies-Bouldin Index theo K (Thấp hơn = Tốt hơn)")
            st.plotly_chart(fig_db, width="stretch")

st.subheader("Biểu đồ phân cụm 2D (PCA từ Sentence Embeddings 384-D)")
plot_df = pd.DataFrame({
    "PCA_1": km_model.coords_2d[:, 0],
    "PCA_2": km_model.coords_2d[:, 1],
    "Cluster": km_model.labels_.astype(str),
    "Title": movies_df["title"],
    "Genres": movies_df["genres_str"],
    "Vote": movies_df["vote_average"],
    "Year": movies_df["release_year"],
})

fig_2d = px.scatter(
    plot_df,
    x="PCA_1",
    y="PCA_2",
    color="Cluster",
    hover_data=["Title", "Genres", "Year", "Vote"],
    opacity=0.75,
    height=560,
)
st.plotly_chart(fig_2d, width="stretch")

st.divider()
st.subheader("🔎 Khám phá danh sách phim theo từng cụm")
selected_cluster = st.selectbox(
    "Chọn Cluster ID",
    sorted(set(km_model.labels_.tolist())),
)
cluster_movies = km_model.get_cluster_movies(int(selected_cluster))
st.write(f"Cụm **#{selected_cluster}** có **{len(cluster_movies)}** bộ phim (sắp xếp theo lượt bình chọn):")
st.dataframe(cluster_movies.head(30), width="stretch")
