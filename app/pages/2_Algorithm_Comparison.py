"""Trang 3: Algorithm Comparison - So sánh hiệu suất, chất lượng và tốc độ 5 thuật toán."""

from pathlib import Path
import sys
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.loader import get_experiment_results

st.set_page_config(page_title="Algorithm Comparison", page_icon="📊", layout="wide")
st.title("📊 So Sánh Thuật Toán Gợi Ý")

exp_data = get_experiment_results()
if "comparison" not in exp_data:
    st.warning("Chưa có dữ liệu thực nghiệm. Vui lòng chạy `python train.py` trước.")
    st.stop()

comp_df = exp_data["comparison"]
top_k_choice = st.radio("Chọn mức Top-K để so sánh", sorted(comp_df["top_k"].unique().tolist()), horizontal=True)
filtered = comp_df[comp_df["top_k"] == top_k_choice].dropna(axis=1, how="all").copy()

p_col = f"precision@{top_k_choice}"
r_col = f"recall@{top_k_choice}"
f_col = f"f1@{top_k_choice}"
n_col = f"ndcg@{top_k_choice}"

st.subheader(f"1. Bảng kết quả thực nghiệm (Top-{top_k_choice})")
st.dataframe(filtered, width="stretch")

col1, col2 = st.columns(2)

with col1:
    st.subheader("2. Chỉ số chất lượng Recommendation")
    melted_q = filtered.melt(
        id_vars=["algorithm"],
        value_vars=[p_col, r_col, f_col, n_col],
        var_name="Metric",
        value_name="Score",
    )
    fig_q = px.bar(
        melted_q,
        x="algorithm",
        y="Score",
        color="Metric",
        barmode="group",
        text_auto=".3f",
    )
    fig_q.update_layout(xaxis_title="", yaxis_title="Score", height=420)
    st.plotly_chart(fig_q, width="stretch")

with col2:
    st.subheader("3. Thời gian thực thi & Đa dạng (Diversity)")
    fig_t = px.bar(
        filtered,
        x="algorithm",
        y="avg_query_latency_ms",
        color="train_time_sec",
        text_auto=".2f",
        title="Độ trễ truy vấn trung bình (ms) vs Thời gian huấn luyện (s)",
    )
    fig_t.update_layout(xaxis_title="", yaxis_title="Query Latency (ms)", height=420)
    st.plotly_chart(fig_t, width="stretch")

if "svd" in exp_data:
    st.divider()
    st.subheader("4. Thực nghiệm TruncatedSVD theo số chiều (n_components)")
    svd_df = exp_data["svd"]
    c_left, c_right = st.columns([1.4, 1])
    with c_left:
        fig_svd = px.line(
            svd_df,
            x="n_components",
            y=["precision@10", "ndcg@10", "explained_variance_ratio"],
            markers=True,
            title="Ảnh hưởng của n_components đến chất lượng & phương sai giữ lại",
        )
        st.plotly_chart(fig_svd, width="stretch")
    with c_right:
        st.dataframe(svd_df[["n_components", "explained_variance_ratio", "precision@10", "ndcg@10", "train_time_sec"]], width="stretch")

st.divider()
st.subheader("5. Phân tích ưu nhược điểm")
st.markdown(
    """
- **CountVectorizer + Cosine:** Nhanh, đơn giản, khớp chính xác từ khóa/diễn viên/đạo diễn, nhưng dễ bị nhiễu bởi từ xuất hiện nhiều.
- **TF-IDF + Cosine:** Giảm trọng số từ phổ biến, thường đạt độ chính xác từ khóa tốt hơn CountVectorizer trên không gian thưa (sparse).
- **TF-IDF + TruncatedSVD:** Nén chiều xuống không gian latent giúp giảm dung lượng lưu trữ và bắt được đồng xuất hiện ngữ nghĩa ở mức từ; tuy nhiên giảm chiều quá sâu có thể làm mất thông tin phân biệt chi tiết (do đó cần chọn `n_components` hợp lý, không mặc định SVD luôn vượt TF-IDF gốc).
- **Sentence Embeddings (`all-MiniLM-L6-v2`):** Hiểu ngữ nghĩa câu và đồng nghĩa ngay cả khi không trùng từ khóa chính xác, nhưng tốn thời gian mã hóa ban đầu hơn.
- **Embeddings + K-Means:** Thu hẹp không gian tìm kiếm vào cụm chủ đề đồng nhất rồi xếp hạng bằng semantic similarity; chất lượng phụ thuộc vào phân bố cụm (`K`).
"""
)
