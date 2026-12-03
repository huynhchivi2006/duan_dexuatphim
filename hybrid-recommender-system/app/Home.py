"""Home Page: Full-catalog Luxury Cinemate & Smart Shop with Pagination & Genre Recommendations."""

import math
from pathlib import Path
import sys
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.loader import get_domain_mtime, load_benchmarks, load_domain_data, load_domain_models
from app.ui import (
    inject_cinemate_css,
    render_about_page,
    render_cinemate_showcase,
    render_movie_detail,
    render_product_detail,
    render_shop_grid,
)
from src.utils.auth import authenticate_user, get_user_favorites, has_permission, init_db, register_user
from src.utils.catalog_manager import (
    add_movie,
    add_product,
    delete_movie,
    delete_product,
    update_movie,
    update_product,
)

st.set_page_config(page_title="Cinemate", page_icon="🎬", layout="wide", initial_sidebar_state="collapsed")
inject_cinemate_css()
init_db()

# Handle clickable CINEMATE home link (?home=1)
if st.query_params.get("home") == "1":
    st.session_state["selected_movie_detail"] = None
    st.session_state["selected_product_detail"] = None
    st.session_state["active_movie_title"] = None
    st.session_state["movie_page"] = 1
    st.session_state["elec_page"] = 1
    st.session_state["nav_section"] = "Phim"
    st.query_params.clear()
    st.rerun()

auth_user = st.session_state.get("auth_user")
current_role = auth_user["role"] if auth_user else "guest"

m_mtime = get_domain_mtime("movies")
e_mtime = get_domain_mtime("electronics")
movies_df, _ = load_domain_data("movies", mtime=m_mtime)
elec_items, _ = load_domain_data("electronics", mtime=e_mtime)
movie_content, _ = load_domain_models("movies", mtime=m_mtime)
elec_content, _ = load_domain_models("electronics", mtime=e_mtime)

# Top Header: Clickable Brand | Menu (RBAC-filtered) | Search | Optional Account Popover
top_left, top_mid, top_search, top_auth = st.columns([1.35, 1.85, 1.45, 0.95])
with top_left:
    st.markdown(
        '<a href="?home=1" target="_self" style="text-decoration:none;">'
        '<div class="brand-lockup"><div class="brand-main">CINEMATE</div>'
        '<div class="brand-sub">Private Screening &bull; AI Concierge</div></div></a>',
        unsafe_allow_html=True,
    )
with top_mid:
    menu_options = ["Phim", "Đồ điện tử"]
    if has_permission(current_role, "view_experiments"):
        menu_options.append("Thực nghiệm")
    if has_permission(current_role, "manage_catalog"):
        menu_options.append("Quản lý kho")
    if st.session_state.get("nav_section") not in menu_options:
        st.session_state["nav_section"] = "Phim"
    section = st.radio(
        "Menu",
        menu_options,
        horizontal=True,
        key="nav_section",
        label_visibility="collapsed",
    )
with top_search:
    search_q = st.text_input(
        "Tìm kiếm",
        placeholder="🔎 Tìm tên phim hoặc sản phẩm...",
        label_visibility="collapsed",
    )
with top_auth:
    auth_label = f"👤 {auth_user['username']}" if auth_user else "👤 Đăng nhập"
    with st.popover(auth_label, width="stretch"):
        if auth_user:
            role_vn = "Quản trị viên (Admin)" if current_role == "admin" else "Thành viên (Member)"
            st.markdown(f"**Xin chào, `{auth_user['username']}`**")
            st.caption(f"Quyền hạn: **{role_vn}**")
            if st.button("🚪 Đăng xuất", key="btn_logout", width="stretch"):
                st.session_state["auth_user"] = None
                st.session_state["fav_movies"] = []
                st.rerun()
        else:
            st.caption("Xem phim tự do không cần đăng nhập. Đăng nhập để lưu danh sách yêu thích hoặc mở quyền Admin.")
            t_in, t_reg = st.tabs(["Đăng nhập", "Đăng ký"])
            with t_in:
                u_in = st.text_input("Tên đăng nhập", key="login_u")
                p_in = st.text_input("Mật khẩu", type="password", key="login_p")
                if st.button("Đăng nhập", key="btn_login", width="stretch"):
                    user_obj = authenticate_user(u_in, p_in)
                    if user_obj:
                        st.session_state["auth_user"] = user_obj
                        st.session_state["fav_movies"] = get_user_favorites(user_obj["username"])
                        st.rerun()
                    else:
                        st.error("Sai tên đăng nhập hoặc mật khẩu.")
                st.caption("Demo: `member / member123` hoặc `admin / admin123`")
            with t_reg:
                u_reg = st.text_input("Tên đăng nhập mới", key="reg_u")
                p_reg = st.text_input("Mật khẩu mới", type="password", key="reg_p")
                if st.button("Tạo tài khoản", key="btn_reg", width="stretch"):
                    ok, msg = register_user(u_reg, p_reg, role="member")
                    if ok:
                        st.success(msg + " Hãy chuyển sang tab Đăng nhập.")
                    else:
                        st.error(msg)

if st.session_state.get("auth_warning"):
    st.warning(st.session_state.pop("auth_warning"))


def _get_current_page(total_items: int, page_size: int, state_key: str) -> tuple[int, int]:
    """Clamp and return (current_page, total_pages) before slicing."""
    total_pages = max(1, math.ceil(total_items / page_size))
    if state_key not in st.session_state:
        st.session_state[state_key] = 1
    st.session_state[state_key] = max(1, min(total_pages, int(st.session_state[state_key])))
    return st.session_state[state_key], total_pages


def _render_pagination(total_items: int, page_size: int, state_key: str, label: str = "mục") -> None:
    """Render clean pagination controls at the bottom of the grid."""
    cur, total_pages = _get_current_page(total_items, page_size, state_key)
    jump_key = f"{state_key}_jump"
    st.session_state[jump_key] = cur

    def _prev() -> None:
        st.session_state[state_key] = max(1, cur - 1)

    def _next() -> None:
        st.session_state[state_key] = min(total_pages, cur + 1)

    def _jump() -> None:
        st.session_state[state_key] = max(1, min(total_pages, int(st.session_state[jump_key])))

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    p_prev, p_info, p_jump, p_next = st.columns([1, 2.2, 1.2, 1])
    with p_prev:
        st.button("⬅️ Trang trước", key=f"{state_key}_prev", disabled=(cur <= 1), on_click=_prev, width="stretch")
    with p_info:
        st.markdown(
            f"<div style='text-align:center; padding-top:6px; color:#d1d5db; font-size:0.88rem;'>"
            f"Trang <strong style='color:#f5d061;'>{cur}</strong> / {total_pages} "
            f"<span style='opacity:0.75;'>({total_items:,} {label})</span></div>",
            unsafe_allow_html=True,
        )
    with p_jump:
        st.number_input(
            "Đến trang",
            min_value=1,
            max_value=total_pages,
            step=1,
            key=jump_key,
            on_change=_jump,
            label_visibility="collapsed",
        )
    with p_next:
        st.button("Trang sau ➡️", key=f"{state_key}_next", disabled=(cur >= total_pages), on_click=_next, width="stretch")


if section == "Phim":
    MOVIE_CATEGORIES = [
        "Tất cả",
        "🇻🇳 Phim Việt Nam",
        "🇰🇷 Phim Hàn Quốc",
        "🇨🇳 Phim Trung Quốc",
        "🇯🇵 Anime & Nhật Bản",
        "🇺🇸 Phim Âu Mỹ",
        "🇮🇳 Phim Ấn Độ",
        "💕 Phim Tình Cảm",
        "💥 Phim Hành Động",
        "👻 Phim Kinh Dị",
        "😂 Phim Hài Hước",
        "🚀 Khoa Học Viễn Tưởng",
    ]
    all_genres = sorted({g for gl in movies_df["genres_list"] for g in gl})
    m_f0, m_f1, m_f2, m_f3 = st.columns([1.4, 1.2, 1.4, 1.1])
    with m_f0:
        sel_mcat = st.selectbox("📂 Danh mục phim", MOVIE_CATEGORIES)
    with m_f1:
        sel_genre = st.selectbox("🎭 Thể loại", ["Tất cả"] + all_genres)
    with m_f2:
        rec_mode = st.selectbox(
            "✨ Gợi ý",
            ["Tất cả", "Theo phim vừa xem", "Theo phim yêu thích"],
        )
    with m_f3:
        sort_by = st.selectbox("🔽 Sắp xếp", ["Phổ biến", "Điểm cao", "Mới nhất"])

    # Reset page and exit detail view when filter/search/sort changes
    filter_sig = f"{sel_mcat}|{sel_genre}|{search_q.strip()}|{sort_by}|{rec_mode}"
    if st.session_state.get("last_movie_filter_sig") != filter_sig:
        st.session_state["last_movie_filter_sig"] = filter_sig
        st.session_state["movie_page"] = 1
        st.session_state["selected_movie_detail"] = None

    def _on_pick_movie(title: str) -> None:
        st.session_state["selected_movie_detail"] = title
        st.session_state["active_movie_title"] = title

    def _on_back_to_list() -> None:
        st.session_state["selected_movie_detail"] = None

    detail_title = st.session_state.get("selected_movie_detail")
    if detail_title and detail_title in movie_content.items_df["title"].values:
        detail_idx = int(movie_content.items_df[movie_content.items_df["title"] == detail_title].index[0])
        render_movie_detail(movies_df.iloc[detail_idx], on_back=_on_back_to_list)
        st.divider()
        st.markdown(f"#### ✨ Phim tương tự **{detail_title}**")
        rec_idx, _ = movie_content.recommend_similar(detail_idx, method="Sentence Embeddings", top_k=4)
        render_cinemate_showcase(movies_df.iloc[rec_idx], key_prefix="cine_detail_sub", featured_first_row=False, on_select_movie=_on_pick_movie)
    else:
        filtered = movies_df.copy()
        if search_q.strip():
            filtered = filtered[filtered["title"].str.contains(search_q.strip(), case=False, na=False)]
        if sel_mcat != "Tất cả":
            langs = (
                filtered["original_language"].fillna("en")
                if "original_language" in filtered.columns
                else pd.Series("en", index=filtered.index)
            )
            if sel_mcat == "🇻🇳 Phim Việt Nam":
                filtered = filtered[langs == "vi"]
            elif sel_mcat == "🇰🇷 Phim Hàn Quốc":
                filtered = filtered[langs == "ko"]
            elif sel_mcat == "🇨🇳 Phim Trung Quốc":
                filtered = filtered[langs.isin(["zh", "cn"])]
            elif sel_mcat == "🇯🇵 Anime & Nhật Bản":
                filtered = filtered[
                    (langs == "ja")
                    | (
                        filtered["genres_list"].apply(lambda gl: "Animation" in gl)
                        & filtered["keywords_str"].str.contains(r"\banime\b", case=False, regex=True, na=False)
                    )
                ]
            elif sel_mcat == "🇺🇸 Phim Âu Mỹ":
                filtered = filtered[langs.isin(["en", "fr", "de", "es", "it", "pt"])]
            elif sel_mcat == "🇮🇳 Phim Ấn Độ":
                filtered = filtered[langs == "hi"]
            elif sel_mcat == "💕 Phim Tình Cảm":
                filtered = filtered[filtered["genres_list"].apply(lambda gl: "Romance" in gl)]
            elif sel_mcat == "💥 Phim Hành Động":
                filtered = filtered[filtered["genres_list"].apply(lambda gl: "Action" in gl)]
            elif sel_mcat == "👻 Phim Kinh Dị":
                filtered = filtered[filtered["genres_list"].apply(lambda gl: "Horror" in gl)]
            elif sel_mcat == "😂 Phim Hài Hước":
                filtered = filtered[filtered["genres_list"].apply(lambda gl: "Comedy" in gl)]
            elif sel_mcat == "🚀 Khoa Học Viễn Tưởng":
                filtered = filtered[filtered["genres_list"].apply(lambda gl: "Science Fiction" in gl)]
        if sel_genre != "Tất cả":
            filtered = filtered[filtered["genres_list"].apply(lambda gl: sel_genre in gl)]

        if sort_by == "Phổ biến":
            filtered = filtered.sort_values("vote_count", ascending=False)
        elif sort_by == "Điểm cao":
            high_vote = filtered[filtered["vote_count"] >= 50]
            filtered = (high_vote if len(high_vote) >= 3 else filtered).sort_values("vote_average", ascending=False)
        else:
            filtered = filtered.sort_values("release_year", ascending=False)

        active_title = st.session_state.get("active_movie_title")
        favs = st.session_state.get("fav_movies", [])

        if rec_mode == "Theo phim vừa xem" and active_title:
            st.markdown(f"#### ✨ Gợi ý theo phim vừa xem: **{active_title}**")
            idx = movie_content.items_df[movie_content.items_df["title"] == active_title].index[0]
            rec_idx, _ = movie_content.recommend_similar(int(idx), method="Sentence Embeddings", top_k=12)
            render_cinemate_showcase(movies_df.iloc[rec_idx], key_prefix="cine_last", featured_first_row=False, on_select_movie=_on_pick_movie)

        elif rec_mode == "Theo phim yêu thích":
            if not has_permission(current_role, "save_favorites"):
                st.info("🔒 Vui lòng **Đăng nhập** hoặc **Đăng ký tài khoản** ở góc trên bên phải để lưu và xem gợi ý theo phim yêu thích.")
            elif not favs:
                st.info("❤️ Bạn chưa thích phim nào. Hãy bấm nút **♡** trên phim bạn yêu thích để hệ thống gợi ý!")
            else:
                st.markdown("#### ❤️ Gợi ý theo phim yêu thích")
                liked_idx = [movie_content.items_df[movie_content.items_df["title"] == t].index[0] for t in favs if t in movie_content.items_df["title"].values]
                sims = movie_content.similarity_vector_for_profile(liked_idx, method="Sentence Embeddings")
                sims[liked_idx] = -1.0
                top_idx = sims.argsort()[::-1][:12]
                render_cinemate_showcase(movies_df.iloc[top_idx], key_prefix="cine_fav", featured_first_row=False, on_select_movie=_on_pick_movie)

        else:
            page_size = 12
            cur_page, _ = _get_current_page(len(filtered), page_size=page_size, state_key="movie_page")

            # Centered Luxury Intro Banner directly visible on the Home Page
            if cur_page == 1 and sel_mcat == "Tất cả" and sel_genre == "Tất cả" and not search_q.strip():
                render_about_page()

            if (sel_mcat != "Tất cả" or sel_genre != "Tất cả") and len(filtered) > 0:
                genre_indices = [movie_content.id_to_idx[int(mid)] for mid in filtered["movie_id"].head(50) if int(mid) in movie_content.id_to_idx]
                if genre_indices:
                    sims = movie_content.similarity_vector_for_profile(genre_indices[:15], method="Sentence Embeddings")
                    valid_mask = np.isin(movies_df["movie_id"].to_numpy(), filtered["movie_id"].to_numpy())
                    quality = (movies_df["vote_average"].to_numpy() / 10.0) * np.log1p(movies_df["vote_count"].to_numpy()) / 10.0
                    genre_score = np.where(valid_mask, 0.55 * sims + 0.45 * quality, -np.inf)
                    rec_genre_idx = genre_score.argsort()[::-1][:4]
                    cat_label = sel_mcat if sel_mcat != "Tất cả" else sel_genre
                    st.markdown(f"#### ✨ Đề xuất nổi bật cho **{cat_label}**")
                    render_cinemate_showcase(movies_df.iloc[rec_genre_idx], key_prefix="cine_genre_rec", featured_first_row=False, on_select_movie=_on_pick_movie)
                    st.divider()

            start_i = (cur_page - 1) * page_size
            page_df = filtered.iloc[start_i : start_i + page_size]

            render_cinemate_showcase(page_df, key_prefix=f"cine_p{cur_page}", featured_first_row=False, on_select_movie=_on_pick_movie)
            _render_pagination(len(filtered), page_size=page_size, state_key="movie_page", label="phim")

elif section == "Đồ điện tử":
    PROD_CAT_RULES = {
        "Tất cả": ("", ""),
        "🎧 Tai nghe & Âm thanh": (r"\b(?:headphone|headphones|earbud|earbuds|earphone|earphones|headset|speaker|speakers|soundbar)\b", r"\b(?:case|cover|sleeve|cable|adapter|earpad|tips only)\b"),
        "🖱️ Chuột & Bàn phím": (r"\b(?:mouse|mice|keyboard|keyboards)\b", r"\b(?:keyboard cover|mouse pad|mousepad|skin|case)\b"),
        "📷 Máy ảnh & Quay phim": (r"\b(?:camera|cameras|dslr|camcorder|webcam|instax|gopro|tripod)\b", r"\b(?:cable|adapter|compatible with)\b"),
        "🔌 Cáp & Sạc": (r"\b(?:cable|cables|charger|chargers|adapter|hdmi|power bank)\b", ""),
        "💻 Laptop & Tablet": (r"\b(?:laptop|macbook|ipad|tablet|chromebook)\b", r"\b(?:cable|charger|case|cover|sleeve|backpack|bag)\b"),
    }
    e_f1, e_f2, e_f3 = st.columns([2, 1.5, 1])
    with e_f1:
        sel_pcat = st.selectbox("🛍️ Danh mục thiết bị", list(PROD_CAT_RULES.keys()))
    with e_f2:
        psort = st.selectbox("🔽 Sắp xếp", ["Phổ biến (Nhiều đánh giá)", "Đánh giá cao (★)"])
    with e_f3:
        fav_p = st.session_state.get("fav_products", [])
        st.markdown(
            f"<div style='padding-top:32px;color:#f5d061;font-size:0.86rem;font-weight:600;'>❤️ Đã lưu: {len(fav_p)} sản phẩm</div>",
            unsafe_allow_html=True,
        )

    p_sig = f"elec|{search_q.strip()}|{sel_pcat}|{psort}"
    if st.session_state.get("last_elec_sig") != p_sig:
        st.session_state["last_elec_sig"] = p_sig
        st.session_state["elec_page"] = 1
        st.session_state["selected_product_detail"] = None

    def _on_pick_item(iid: str) -> None:
        st.session_state["selected_product_detail"] = iid
        st.session_state["active_elec_item"] = iid

    def _on_back_shop() -> None:
        st.session_state["selected_product_detail"] = None

    detail_iid = st.session_state.get("selected_product_detail")
    if detail_iid and detail_iid in elec_content.id_to_idx:
        d_idx = elec_content.id_to_idx[detail_iid]
        render_product_detail(elec_items.iloc[d_idx], on_back=_on_back_shop)
        st.divider()
        st.markdown("#### ✨ You may also like (Sản phẩm tương tự)")
        rec_idx, rec_scores = elec_content.recommend_similar(d_idx, method="Sentence Embeddings", top_k=6)
        render_shop_grid(elec_items.iloc[rec_idx], scores=rec_scores.tolist(), cols_per_row=3, key_prefix="shop_det_yml", on_select_item=_on_pick_item)
    else:
        filtered_p = elec_items.copy()
        if search_q.strip():
            filtered_p = filtered_p[filtered_p["title"].str.contains(search_q.strip(), case=False, na=False)]
        inc_pat, exc_pat = PROD_CAT_RULES[sel_pcat]
        if inc_pat:
            filtered_p = filtered_p[filtered_p["title"].str.contains(inc_pat, case=False, regex=True, na=False)]
        if exc_pat:
            filtered_p = filtered_p[~filtered_p["title"].str.contains(exc_pat, case=False, regex=True, na=False)]

        if psort.startswith("Đánh giá cao"):
            filtered_p = filtered_p[filtered_p["rating_number"] >= 20].sort_values(["average_rating", "rating_number"], ascending=False)
        else:
            filtered_p = filtered_p.sort_values("rating_number", ascending=False)

        if sel_pcat != "Tất cả" and len(filtered_p) > 0:
            # Recommend strictly WITHIN the filtered category
            cat_indices = [elec_content.id_to_idx[str(iid)] for iid in filtered_p["item_id"].head(25) if str(iid) in elec_content.id_to_idx]
            if cat_indices:
                sims = elec_content.similarity_vector_for_profile(cat_indices[:10], method="Sentence Embeddings")
                valid_mask = np.isin(elec_items["item_id"].to_numpy(), filtered_p["item_id"].to_numpy())
                quality = (elec_items["average_rating"].to_numpy() / 5.0) * np.log1p(elec_items["rating_number"].to_numpy()) / 12.0
                cat_score = np.where(valid_mask, 0.65 * sims + 0.35 * quality, -np.inf)
                rec_cat_idx = cat_score.argsort()[::-1][:3]
                st.markdown(f"#### ✨ Gợi ý nổi bật cho **{sel_pcat}**")
                render_shop_grid(elec_items.iloc[rec_cat_idx], scores=sims[rec_cat_idx].tolist(), cols_per_row=3, key_prefix="shop_cat_rec", on_select_item=_on_pick_item)
                st.divider()

        cur_epage, _ = _get_current_page(len(filtered_p), page_size=9, state_key="elec_page")
        e_start = (cur_epage - 1) * 9
        page_elec = filtered_p.iloc[e_start : e_start + 9]

        render_shop_grid(page_elec, cols_per_row=3, key_prefix=f"shop_p{cur_epage}", on_select_item=_on_pick_item)
        _render_pagination(len(filtered_p), page_size=9, state_key="elec_page", label="sản phẩm")

elif section == "Thực nghiệm" and has_permission(current_role, "view_experiments"):
    import pandas as pd
    import plotly.express as px

    st.markdown("### 📊 Kết quả thực nghiệm & Phân cụm K-Means")
    bdata = load_benchmarks()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🎬 Movies (TMDB 5000 + MovieLens)")
        if "movies" in bdata:
            df_m = bdata["movies"]
            st.dataframe(df_m, width="stretch")
            melted_m = df_m.melt(id_vars=["algorithm"], value_vars=["precision@10", "recall@10", "hit_rate@10", "ndcg@10"], var_name="Metric", value_name="Score")
            st.plotly_chart(px.bar(melted_m, x="algorithm", y="Score", color="Metric", barmode="group", text_auto=".3f"), width="stretch")
    with c2:
        st.markdown("#### 💄 Amazon All_Beauty")
        if "amazon" in bdata:
            df_a = bdata["amazon"]
            st.dataframe(df_a, width="stretch")
            melted_a = df_a.melt(id_vars=["algorithm"], value_vars=["precision@10", "recall@10", "hit_rate@10", "ndcg@10"], var_name="Metric", value_name="Score")
            st.plotly_chart(px.bar(melted_a, x="algorithm", y="Score", color="Metric", barmode="group", text_auto=".3f"), width="stretch")

    st.divider()
    st.markdown("#### 🧩 Phân cụm K-Means 2D (TMDB 5000)")
    cm = movie_content.clustering_metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Số cụm (K)", cm.get("n_clusters", 0))
    m2.metric("Silhouette Score", f"{cm.get('silhouette_score', 0.0):.4f}")
    m3.metric("Davies-Bouldin Index", f"{cm.get('davies_bouldin_index', 0.0):.4f}")
    m4.metric("Calinski-Harabasz", f"{cm.get('calinski_harabasz_index', 0.0):.2f}")
    plot_df = pd.DataFrame({
        "PCA_1": movie_content.coords_2d[:, 0],
        "PCA_2": movie_content.coords_2d[:, 1],
        "Cluster": movie_content.kmeans_labels.astype(str),
        "Title": movies_df["title"],
    })
    st.plotly_chart(px.scatter(plot_df, x="PCA_1", y="PCA_2", color="Cluster", hover_data=["Title"], opacity=0.72, height=480), width="stretch")

elif section == "Quản lý kho" and has_permission(current_role, "manage_catalog"):
    st.markdown("### ⚙️ Quản lý kho Phim & Sản phẩm (Quyền Admin)")
    mgmt_domain = st.radio("Chọn kho dữ liệu", ["🎬 Quản lý Phim", "🛍️ Quản lý Sản phẩm"], horizontal=True)

    if mgmt_domain == "🎬 Quản lý Phim":
        tab_add, tab_edit, tab_del = st.tabs(["➕ Thêm phim", "✏️ Sửa phim", "🗑️ Xóa phim"])
        all_g = sorted({g for gl in movies_df["genres_list"] for g in gl})

        with tab_add:
            with st.form("add_movie_form"):
                a_title = st.text_input("Tên phim *")
                c1, c2, c3 = st.columns(3)
                a_year = c1.text_input("Năm phát hành", value="2025")
                a_vote = c2.number_input("Điểm TMDB (0–10)", 0.0, 10.0, 8.0, 0.1)
                a_dir = c3.text_input("Đạo diễn")
                a_genres = st.multiselect("Thể loại", all_g, default=["Action"] if "Action" in all_g else [])
                a_cast = st.text_input("Diễn viên chính (cách nhau bởi dấu phẩy)")
                a_kw = st.text_input("Từ khóa (cách nhau bởi dấu phẩy)")
                a_poster = st.text_input("URL Poster (tùy chọn)")
                a_ov = st.text_area("Mô tả cốt truyện *")
                if st.form_submit_button("➕ Thêm phim mới", width="stretch"):
                    if not a_title.strip() or not a_ov.strip():
                        st.error("Vui lòng nhập Tên phim và Mô tả.")
                    else:
                        new_mid = add_movie(a_title, a_genres, a_ov, a_dir, a_cast, a_kw, a_year, a_vote, a_poster)
                        st.cache_data.clear()
                        st.cache_resource.clear()
                        st.success(f"Đã thêm phim '{a_title}' (ID={new_mid})!")
                        st.rerun()

        with tab_edit:
            m_titles = movies_df["title"].tolist()
            sel_edit_m = st.selectbox("Chọn phim cần sửa", m_titles, key="edit_m_sel")
            m_row = movies_df[movies_df["title"] == sel_edit_m].iloc[0]
            with st.form("edit_movie_form"):
                e_title = st.text_input("Tên phim", value=str(m_row["title"]))
                c1, c2, c3 = st.columns(3)
                e_year = c1.text_input("Năm phát hành", value=str(m_row["release_year"]))
                e_vote = c2.number_input("Điểm TMDB", 0.0, 10.0, float(m_row["vote_average"]), 0.1)
                e_dir = c3.text_input("Đạo diễn", value=str(m_row["director"]))
                cur_g = [g for g in list(m_row["genres_list"]) if g in all_g]
                e_genres = st.multiselect("Thể loại", all_g, default=cur_g)
                e_cast = st.text_input("Diễn viên chính", value=str(m_row["cast_str"]))
                e_ov = st.text_area("Mô tả cốt truyện", value=str(m_row["overview"]))
                if st.form_submit_button("💾 Lưu thay đổi", width="stretch"):
                    update_movie(int(m_row["movie_id"]), e_title, e_genres, e_ov, e_dir, e_cast, e_year, e_vote)
                    st.cache_data.clear()
                    st.cache_resource.clear()
                    st.success(f"Đã cập nhật phim '{e_title}'!")
                    st.rerun()

        with tab_del:
            del_m = st.selectbox("Chọn phim cần xóa", movies_df["title"].tolist(), key="del_m_sel")
            d_row = movies_df[movies_df["title"] == del_m].iloc[0]
            st.warning(f"Bạn sắp xóa phim **{d_row['title']}** (ID: `{d_row['movie_id']}`).")
            if st.button("🗑️ Xác nhận xóa phim", key="btn_del_movie"):
                delete_movie(int(d_row["movie_id"]))
                st.cache_data.clear()
                st.cache_resource.clear()
                st.success(f"Đã xóa phim '{d_row['title']}'!")
                st.rerun()

    else:
        tab_padd, tab_pedit, tab_pdel = st.tabs(["➕ Thêm sản phẩm", "✏️ Sửa sản phẩm", "🗑️ Xóa sản phẩm"])

        with tab_padd:
            with st.form("add_prod_form"):
                p_title = st.text_input("Tên sản phẩm *")
                c1, c2, c3 = st.columns(3)
                p_brand = c1.text_input("Thương hiệu", value="Sony")
                p_price = c2.text_input("Giá bán", value="$49.99")
                p_rate = c3.number_input("Điểm đánh giá (0–5)", 0.0, 5.0, 4.8, 0.1)
                p_cat = st.text_input("Danh mục", value="Electronics, Headphones")
                p_img = st.text_input("URL Hình ảnh (tùy chọn)")
                p_desc = st.text_area("Mô tả sản phẩm *")
                if st.form_submit_button("➕ Thêm sản phẩm mới", width="stretch"):
                    if not p_title.strip() or not p_desc.strip():
                        st.error("Vui lòng nhập Tên sản phẩm và Mô tả.")
                    else:
                        new_pid = add_product(p_title, p_brand, p_cat, p_price, p_rate, p_desc, p_img)
                        st.cache_data.clear()
                        st.cache_resource.clear()
                        st.success(f"Đã thêm sản phẩm '{p_title}' (ID={new_pid})!")
                        st.rerun()

        with tab_pedit:
            p_titles = elec_items["title"].tolist()
            sel_edit_p = st.selectbox("Chọn sản phẩm cần sửa", p_titles, key="edit_p_sel")
            p_row = elec_items[elec_items["title"] == sel_edit_p].iloc[0]
            with st.form("edit_prod_form"):
                ep_title = st.text_input("Tên sản phẩm", value=str(p_row["title"]))
                c1, c2, c3 = st.columns(3)
                ep_brand = c1.text_input("Thương hiệu", value=str(p_row["brand"]))
                ep_price = c2.text_input("Giá bán", value=str(p_row["price"]))
                ep_rate = c3.number_input("Điểm đánh giá", 0.0, 5.0, float(p_row["average_rating"]), 0.1)
                ep_img = st.text_input("URL Hình ảnh", value=str(p_row["image_url"]))
                ep_desc = st.text_area("Mô tả sản phẩm", value=str(p_row["description"]))
                if st.form_submit_button("💾 Lưu thay đổi", width="stretch"):
                    update_product(str(p_row["item_id"]), ep_title, ep_brand, ep_price, ep_rate, ep_desc, ep_img)
                    st.cache_data.clear()
                    st.cache_resource.clear()
                    st.success(f"Đã cập nhật sản phẩm '{ep_title}'!")
                    st.rerun()

        with tab_pdel:
            del_p = st.selectbox("Chọn sản phẩm cần xóa", elec_items["title"].tolist(), key="del_p_sel")
            dp_row = elec_items[elec_items["title"] == del_p].iloc[0]
            st.warning(f"Bạn sắp xóa sản phẩm **{dp_row['title']}** (ID: `{dp_row['item_id']}`).")
            if st.button("🗑️ Xác nhận xóa sản phẩm", key="btn_del_prod"):
                delete_product(str(dp_row["item_id"]))
                st.cache_data.clear()
                st.cache_resource.clear()
                st.success(f"Đã xóa sản phẩm '{dp_row['title']}'!")
                st.rerun()
