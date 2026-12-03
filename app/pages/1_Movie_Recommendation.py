"""Trang 2: Movie Recommendation - Giao diện card poster thân thiện, gợi ý cá nhân hóa & đo độ tương đồng."""

from pathlib import Path
import sys
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.loader import get_movies_df, get_recommenders
from app.ui import inject_custom_css, render_hero_movie, render_movie_grid
from src.recommenders.base import MovieNotFoundError
from src.utils.posters import get_posters_batch

st.set_page_config(page_title="Movie Recommendation", page_icon="🔍", layout="wide")
inject_custom_css()
st.title("🔍 Khám Phá & Gợi Ý Phim")

movies_df = get_movies_df()
recommenders = get_recommenders()
titles_list = sorted(movies_df["title"].tolist())

tab_single, tab_personal, tab_pair = st.tabs([
    "🎬 Tìm phim tương tự",
    "👤 Gợi ý cá nhân hóa (Theo sở thích)",
    "🔗 Đo độ tương đồng 2 phim",
])

with tab_single:
    col1, col2, col3 = st.columns([2.2, 1.5, 1])
    with col1:
        input_mode = st.radio("Cách chọn phim", ["Chọn nhanh từ danh sách", "Gõ tên phim"], horizontal=True)
        if input_mode == "Chọn nhanh từ danh sách":
            default_idx = titles_list.index("Inception") if "Inception" in titles_list else 0
            selected_title = st.selectbox("Bạn vừa xem hoặc thích phim nào?", titles_list, index=default_idx)
        else:
            selected_title = st.text_input("Nhập tên phim (tiếng Anh)", value="Inception")

    with col2:
        algo_name = st.selectbox("Thuật toán gợi ý", list(recommenders.keys()))
        compare_algo = st.selectbox("So sánh thêm với (tùy chọn)", ["Không"] + list(recommenders.keys()))

    with col3:
        top_k = st.slider("Số phim hiển thị (Top-K)", min_value=5, max_value=20, value=10, step=5)
        run_btn = st.button("🚀 Tìm phim tương tự", type="primary", width="stretch")

    if run_btn or selected_title:
        rec_model = recommenders[algo_name]
        try:
            idx = rec_model.resolve_movie_index(selected_title)
            movie_info = movies_df.iloc[idx]

            st.divider()
            render_hero_movie(movie_info)

            st.divider()
            st.subheader(f"✨ Top-{top_k} phim gợi ý cho bạn ({algo_name})")
            recs_df = rec_model.recommend(movie_info["title"], top_k=top_k)
            render_movie_grid(recs_df, cols_per_row=5, show_similarity=True)

            if compare_algo != "Không" and compare_algo != algo_name:
                st.divider()
                st.subheader(f"⚖️ Đối chiếu kết quả theo `{compare_algo}`")
                comp_df = recommenders[compare_algo].recommend(movie_info["title"], top_k=top_k)
                render_movie_grid(comp_df, cols_per_row=5, show_similarity=True)

        except MovieNotFoundError as err:
            st.error(f"❌ Không tìm thấy phim `{selected_title}` trong dataset.")
            if err.suggestions:
                st.info(f"💡 Có phải bạn muốn tìm: **{', '.join(err.suggestions)}**?")

with tab_personal:
    st.markdown("Chọn **2–5 bộ phim bạn yêu thích**; hệ thống sẽ tổng hợp hồ sơ sở thích của riêng bạn và đề xuất phim phù hợp nhất.")
    default_likes = [t for t in ["Inception", "Interstellar", "The Dark Knight"] if t in titles_list]
    liked_movies = st.multiselect("Phim bạn đã thích", titles_list, default=default_likes)

    p_col1, p_col2 = st.columns([2, 1])
    with p_col1:
        personal_algo = st.selectbox("Thuật toán cá nhân hóa", list(recommenders.keys()), key="personal_algo")
    with p_col2:
        personal_k = st.slider("Số lượng gợi ý", min_value=5, max_value=20, value=10, step=5, key="personal_k")

    if liked_movies:
        pers_df = recommenders[personal_algo].recommend_for_profile(liked_movies, top_k=personal_k)
        st.subheader("🎯 Đề xuất dành riêng cho bạn")
        render_movie_grid(pers_df, cols_per_row=5, show_similarity=True)
    else:
        st.warning("Vui lòng chọn ít nhất 1 bộ phim yêu thích.")

with tab_pair:
    st.subheader("🔗 Kiểm tra độ tương đồng giữa 2 bộ phim bất kỳ")
    p1, p2, p3 = st.columns([2, 2, 1.5])
    with p1:
        movie_a = st.selectbox("Phim A", titles_list, index=titles_list.index("The Dark Knight") if "The Dark Knight" in titles_list else 0, key="sim_a")
    with p2:
        movie_b = st.selectbox("Phim B", titles_list, index=titles_list.index("Inception") if "Inception" in titles_list else 1, key="sim_b")
    with p3:
        pair_algo = st.selectbox("Thuật toán", list(recommenders.keys()), key="sim_algo")

    row_a = movies_df.iloc[recommenders[pair_algo].resolve_movie_index(movie_a)]
    row_b = movies_df.iloc[recommenders[pair_algo].resolve_movie_index(movie_b)]
    pair_posters = get_posters_batch([
        (int(row_a["movie_id"]), str(row_a["title"]), str(row_a["release_year"]), str(row_a["primary_genre"])),
        (int(row_b["movie_id"]), str(row_b["title"]), str(row_b["release_year"]), str(row_b["primary_genre"])),
    ])

    sim_val = recommenders[pair_algo].get_similarity(movie_a, movie_b)
    c_a, c_mid, c_b = st.columns([1.2, 1.4, 1.2])
    with c_a:
        st.markdown(f'<img src="{pair_posters[int(row_a["movie_id"])]}" class="hero-poster">', unsafe_allow_html=True)
        st.markdown(f"**{row_a['title']}** ({row_a['release_year']})")
        st.caption(row_a["genres_str"])
    with c_mid:
        st.metric("Cosine Similarity", f"{sim_val:.4f}", delta=f"{sim_val:.1%} tương đồng")
        st.progress(float(max(0.0, min(1.0, sim_val))))
        st.caption(f"Thuật toán: `{pair_algo}`")
    with c_b:
        st.markdown(f'<img src="{pair_posters[int(row_b["movie_id"])]}" class="hero-poster">', unsafe_allow_html=True)
        st.markdown(f"**{row_b['title']}** ({row_b['release_year']})")
        st.caption(row_b["genres_str"])
