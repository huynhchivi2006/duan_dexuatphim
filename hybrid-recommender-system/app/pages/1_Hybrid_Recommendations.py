"""Page 1: Hybrid & Content Recommendations using Cinemate & 'You may also like' UI."""

from pathlib import Path
import sys
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.loader import load_domain_data, load_domain_models
from app.ui import inject_cinemate_css, render_cinemate_grid, render_shop_grid
from src.recommenders.content_models import METHODS
from src.recommenders.hybrid import HybridRecommender

st.set_page_config(page_title="Hybrid Recommendations", page_icon="🎯", layout="wide")
inject_cinemate_css()
st.title("🎯 Gợi Ý Lai Đa Miền (Hybrid Recommender)")

domain_label = st.radio(
    "Chọn miền dữ liệu",
    ["🎬 Phim (TMDB 5000 + MovieLens)", "🎧 Đồ điện tử (Amazon Electronics)", "💄 Mỹ phẩm (Amazon All_Beauty)"],
    horizontal=True,
)
domain = "movies" if domain_label.startswith("🎬") else ("electronics" if domain_label.startswith("🎧") else "amazon")
id_col = "movie_id" if domain == "movies" else "item_id"

items_df, ratings_df = load_domain_data(domain)
content_engine, cf_model = load_domain_models(domain)

tab_hybrid, tab_item = st.tabs(["👤 Gợi ý cá nhân hóa theo User (Hybrid)", "🔍 Tìm mục tương tự (Item-to-Item)"])

with tab_hybrid:
    active_users = ratings_df["user_id"].value_counts().head(100).index.tolist()
    c1, c2, c3, c4 = st.columns([1.5, 1, 1, 1])
    with c1:
        selected_user = st.selectbox("Chọn User ID", active_users)
    with c2:
        w_cf = st.slider("Trọng số CF", 0.0, 1.0, 0.50, 0.05)
    with c3:
        w_sem = st.slider("Trọng số Semantic", 0.0, 1.0, 0.40, 0.05)
    with c4:
        top_k_u = st.slider("Top-K", 4, 16, 8, 4, key="hyb_k")

    w_pop = max(0.0, 1.0 - w_cf - w_sem)
    user_hist = ratings_df[ratings_df["user_id"] == selected_user].sort_values("rating", ascending=False)
    seen_indices = [content_engine.id_to_idx[iid] for iid in user_hist[id_col] if iid in content_engine.id_to_idx]
    liked_indices = [
        content_engine.id_to_idx[iid]
        for iid in user_hist[user_hist["rating"] >= 3.5][id_col]
        if iid in content_engine.id_to_idx
    ] or seen_indices

    with st.expander(f"📜 Lịch sử đánh giá của User `{selected_user}` ({len(user_hist)} mục)", expanded=False):
        merged_hist = user_hist.merge(items_df[[id_col, "title"]], on=id_col, how="left")
        st.dataframe(merged_hist[["title", "rating"]].head(15), width="stretch")

    hybrid = HybridRecommender(
        content_engine,
        cf_model,
        cf_weight=w_cf,
        content_weight=w_sem,
        pop_weight=w_pop,
        content_method="Sentence Embeddings",
    )
    rec_idx, rec_scores = hybrid.recommend_for_user(
        selected_user, liked_item_indices=liked_indices, seen_item_indices=seen_indices, top_k=top_k_u
    )
    st.subheader(f"✨ You may also like — User `{selected_user}`")
    if domain == "movies":
        render_cinemate_grid(items_df.iloc[rec_idx], scores=rec_scores.tolist(), cols_per_row=4, key_prefix="hyb_m")
    else:
        render_shop_grid(items_df.iloc[rec_idx], scores=rec_scores.tolist(), cols_per_row=3, key_prefix="hyb_a")

with tab_item:
    titles = items_df["title"].tolist()
    ic1, ic2, ic3 = st.columns([2.5, 1.5, 1])
    with ic1:
        default_i = titles.index("Inception") if (domain == "movies" and "Inception" in titles) else 0
        sel_title = st.selectbox("Chọn phim / sản phẩm", titles, index=default_i)
    with ic2:
        method = st.selectbox("Thuật toán", METHODS, index=3)
    with ic3:
        top_k_i = st.slider("Top-K", 4, 16, 8, 4, key="item_k")

    sel_idx = titles.index(sel_title)
    rec_idx, rec_scores = content_engine.recommend_similar(sel_idx, method=method, top_k=top_k_i)
    st.subheader(f"📌 You may also like ({method})")
    if domain == "movies":
        render_cinemate_grid(items_df.iloc[rec_idx], scores=rec_scores.tolist(), cols_per_row=4, key_prefix="itm_m")
    else:
        render_shop_grid(items_df.iloc[rec_idx], scores=rec_scores.tolist(), cols_per_row=3, key_prefix="itm_a")
