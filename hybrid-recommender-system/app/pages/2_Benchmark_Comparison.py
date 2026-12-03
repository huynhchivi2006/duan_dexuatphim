"""Page 2: Real Holdout Benchmark Comparison across Movies and Amazon All_Beauty."""

from pathlib import Path
import sys
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.loader import load_benchmarks

st.set_page_config(page_title="Benchmark Comparison", page_icon="📊", layout="wide")
st.title("📊 Đánh Giá Thực Nghiệm: Content vs Collaborative vs Hybrid")
st.markdown("Đánh giá trên **tập hold-out tương tác người dùng thật** (Temporal Split: giữ lại các mục yêu thích cuối cùng của từng user để kiểm tra).")

bdata = load_benchmarks()

col1, col2 = st.columns(2)
with col1:
    st.subheader("🎬 Movies (TMDB 5000 + MovieLens Latest Small)")
    if "movies" in bdata:
        df_m = bdata["movies"]
        st.dataframe(df_m, width="stretch")
        melted_m = df_m.melt(id_vars=["algorithm"], value_vars=["precision@10", "recall@10", "hit_rate@10", "ndcg@10"], var_name="Metric", value_name="Score")
        fig_m = px.bar(melted_m, x="algorithm", y="Score", color="Metric", barmode="group", text_auto=".3f")
        st.plotly_chart(fig_m, width="stretch")

with col2:
    st.subheader("💄 Products (Amazon Reviews 2023 — All_Beauty)")
    if "amazon" in bdata:
        df_a = bdata["amazon"]
        st.dataframe(df_a, width="stretch")
        melted_a = df_a.melt(id_vars=["algorithm"], value_vars=["precision@10", "recall@10", "hit_rate@10", "ndcg@10"], var_name="Metric", value_name="Score")
        fig_a = px.bar(melted_a, x="algorithm", y="Score", color="Metric", barmode="group", text_auto=".3f")
        st.plotly_chart(fig_a, width="stretch")
