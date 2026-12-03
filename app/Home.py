"""Trang 1: Home - Tổng quan hệ thống gợi ý phim thông minh."""

from pathlib import Path
import sys
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.loader import get_experiment_results, get_movies_df, get_recommenders
from app.ui import inject_custom_css, render_movie_grid

st.set_page_config(
    page_title="Intelligent Movie Recommender",
    page_icon="🎬",
    layout="wide",
)
inject_custom_css()

st.title("🎬 Hệ Thống Gợi Ý Phim Thông Minh")
st.markdown(
    "Khám phá và so sánh trực tiếp **5 thuật toán Recommendation System** "
    "(từ Bag-of-Words kinh điển đến Sentence Embeddings & K-Means hiện đại) trên **TMDB 5000**."
)

try:
    movies_df = get_movies_df()
    recommenders = get_recommenders()
    exp_data = get_experiment_results()
except Exception as exc:
    st.error(f"Chưa thể tải dữ liệu/mô hình: {exc}")
    st.info("Vui lòng chạy `python train.py` từ thư mục gốc để huấn luyện và lưu mô hình.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Tổng số phim", f"{len(movies_df):,}")
col2.metric("Số thuật toán", f"{len(recommenders)}")
col3.metric("Số thể loại chính", f"{movies_df['primary_genre'].nunique()}")
col4.metric("Điểm TB (Vote Avg)", f"{movies_df['vote_average'].mean():.2f} / 10")

st.divider()
st.subheader("🔥 Phim nổi bật trong Dataset")
top_popular = movies_df.sort_values("vote_count", ascending=False).head(5)
render_movie_grid(top_popular, cols_per_row=5, show_similarity=False)

st.divider()
col_left, col_right = st.columns([1.2, 1])

with col_left:
    st.subheader("🧠 Hai nhóm thuật toán được triển khai")
    st.markdown(
        """
| Nhóm | Thuật toán | Đầu vào | Cơ chế chính |
|---|---|---|---|
| **Kinh điển (Baseline)** | `CountVectorizer + Cosine` | Metadata (`bow_text`) | Đếm tần suất từ (Bag-of-Words) + Cosine Similarity |
| **Kinh điển (Baseline)** | `TF-IDF + Cosine` | Metadata (`bow_text`) | Trọng số TF-IDF giảm nhiễu từ phổ biến + Cosine Similarity |
| **Kinh điển (Baseline)** | `TF-IDF + TruncatedSVD` | Ma trận TF-IDF | Giảm chiều dữ liệu (Latent Space) + L2 Norm + Cosine |
| **Hiện đại (Advanced)** | `Sentence Embeddings` | Văn bản ngữ nghĩa (`semantic_text`) | Mã hóa ngữ nghĩa bằng `all-MiniLM-L6-v2` + Cosine |
| **Hiện đại (Advanced)** | `Embeddings + K-Means` | Embeddings 384-D | Phân cụm K-Means + Xếp hạng Cosine trong từng cụm |
"""
    )

with col_right:
    st.subheader("📊 Phân bố Top 10 thể loại phim")
    genre_counts = movies_df["primary_genre"].value_counts().head(10).reset_index()
    genre_counts.columns = ["Thể loại chính", "Số lượng phim"]
    fig = px.bar(
        genre_counts,
        x="Số lượng phim",
        y="Thể loại chính",
        orientation="h",
        color="Số lượng phim",
        color_continuous_scale="Teal",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=340, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

st.info("👉 Chọn **Movie Recommendation** ở thanh menu bên trái để tìm phim tương tự hoặc nhận gợi ý cá nhân hóa theo sở thích của bạn!")
