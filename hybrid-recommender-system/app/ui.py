"""Luxury Premiere Cinema UI components (Obsidian, Champagne Gold, Playfair Display, 2:3 Posters)."""

import html
from typing import Callable, List
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.utils.auth import save_user_favorites
from src.utils.posters import get_posters_batch, make_fallback_poster_svg
from src.utils.streaming import get_full_movie_embed, get_legal_watch_links, is_public_domain
from src.utils.trailers import get_trailer_url, get_youtube_search_fallback
from src.utils.translator import translate_overviews_batch


def inject_cinemate_css() -> None:
    st.html(
        """
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,700;1,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
        <style>
        html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif; }
        .stApp {
            background:
                radial-gradient(ellipse 70% 45% at 80% 0%, rgba(212, 175, 55, 0.12), transparent 60%),
                radial-gradient(ellipse 50% 40% at 10% 95%, rgba(180, 130, 40, 0.06), transparent 55%),
                #06070b;
            color: #f3f4f6;
        }
        [data-testid="stSidebarNav"] { display: none; }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0c0f16 0%, #07090e 100%);
            border-right: 1px solid rgba(212, 175, 55, 0.16);
        }
        .block-container { padding-top: 3.2rem; padding-bottom: 2.5rem; max-width: 1420px; }
        .brand-lockup { display: flex; flex-direction: column; line-height: 1.05; }
        .brand-main {
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 1.65rem; font-weight: 700; letter-spacing: 0.14em;
            background: linear-gradient(90deg, #fef3c7 0%, #d4af37 55%, #b48a28 100%);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
        .brand-sub { font-size: 0.62rem; letter-spacing: 0.30em; color: rgba(212, 175, 55, 0.65); text-transform: uppercase; margin-top: 2px; }
        .premiere-hero {
            position: relative; border-radius: 20px; overflow: hidden;
            border: 1px solid rgba(212, 175, 55, 0.30); background: #0c0f17;
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.72); margin-bottom: 16px;
        }
        .premiere-bg {
            position: absolute; inset: 0; background-size: cover; background-position: center 25%;
            filter: blur(22px) brightness(0.32) saturate(1.25); transform: scale(1.12);
        }
        .premiere-grad {
            position: absolute; inset: 0;
            background: linear-gradient(95deg, rgba(6, 7, 11, 0.96) 28%, rgba(6, 7, 11, 0.72) 65%, rgba(6, 7, 11, 0.45) 100%);
        }
        .premiere-inner { position: relative; z-index: 2; display: flex; align-items: center; gap: 28px; padding: 26px 32px; }
        .premiere-poster {
            width: 195px; aspect-ratio: 2 / 3; object-fit: cover; border-radius: 12px;
            border: 1px solid rgba(212, 175, 55, 0.55); box-shadow: 0 18px 40px rgba(0, 0, 0, 0.75); flex-shrink: 0;
        }
        .premiere-kicker { font-size: 0.70rem; font-weight: 700; letter-spacing: 0.24em; color: #d4af37; text-transform: uppercase; margin-bottom: 8px; }
        .premiere-title { font-family: 'Playfair Display', Georgia, serif; font-size: 2.25rem; font-weight: 700; color: #ffffff; line-height: 1.12; margin-bottom: 10px; }
        .premiere-meta { font-size: 0.86rem; color: #e5e7eb; margin-bottom: 12px; }
        .premiere-meta span { color: #f5d061; font-weight: 600; }
        .premiere-desc { font-size: 0.92rem; color: #d1d5db; line-height: 1.62; max-width: 680px; }
        .cine-card {
            background: linear-gradient(165deg, rgba(20, 24, 34, 0.95), rgba(10, 12, 18, 0.98));
            border: 1px solid rgba(212, 175, 55, 0.18); border-radius: 16px; overflow: hidden;
            margin-bottom: 8px; box-shadow: 0 12px 30px rgba(0, 0, 0, 0.52);
            transition: transform 0.25s cubic-bezier(.22,1,.36,1), border-color 0.25s ease, box-shadow 0.25s ease;
        }
        .cine-card:hover { transform: translateY(-5px); border-color: rgba(245, 208, 97, 0.65); box-shadow: 0 18px 40px rgba(212, 175, 55, 0.16); }
        .cine-poster-wrap { position: relative; width: 100%; aspect-ratio: 2 / 3; overflow: hidden; background: #07090d; }
        .cine-poster-img { width: 100%; height: 100%; object-fit: cover; object-position: center top; display: block; transition: transform 0.4s ease; }
        .cine-card:hover .cine-poster-img { transform: scale(1.03); }
        .cine-vignette { position: absolute; inset: 0; background: linear-gradient(to top, rgba(10, 12, 18, 0.96) 0%, rgba(10, 12, 18, 0.20) 38%, rgba(0, 0, 0, 0.08) 100%); pointer-events: none; }
        .cine-rating-pill {
            position: absolute; right: 10px; top: 10px; background: rgba(6, 7, 11, 0.78); backdrop-filter: blur(8px);
            color: #fef3c7; padding: 4px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; border: 1px solid rgba(212, 175, 55, 0.48);
        }
        .cine-rating-pill span { color: #f5d061; }
        .cine-genre-tag {
            position: absolute; left: 10px; top: 10px; background: rgba(6, 7, 11, 0.75); backdrop-filter: blur(8px);
            color: #e5c158; padding: 3px 9px; border-radius: 999px; font-size: 0.65rem; font-weight: 700;
            letter-spacing: 0.08em; text-transform: uppercase; border: 1px solid rgba(212, 175, 55, 0.25);
        }
        .cine-body { padding: 10px 14px 12px 14px; }
        .cine-title { font-family: 'Playfair Display', Georgia, serif; font-size: 1.05rem; font-weight: 700; color: #ffffff; margin-bottom: 3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .cine-dir { font-size: 0.75rem; color: #9ca3af; margin-bottom: 6px; }
        .cine-dir span { color: #e5c158; font-weight: 600; }
        .cine-desc { font-size: 0.77rem; color: #cbd5e1; line-height: 1.45; height: 2.9em; overflow: hidden; }
        div[data-testid="stButton"] > button {
            border: 1px solid rgba(212, 175, 55, 0.42) !important;
            background: linear-gradient(135deg, rgba(212, 175, 55, 0.11), rgba(212, 175, 55, 0.02)) !important;
            color: #fef3c7 !important; border-radius: 10px !important; font-size: 0.78rem !important; font-weight: 600 !important;
            letter-spacing: 0.02em !important; transition: all 0.2s ease !important;
        }
        div[data-testid="stButton"] > button:hover {
            background: linear-gradient(135deg, rgba(212, 175, 55, 0.30), rgba(245, 208, 97, 0.14)) !important;
            border-color: #f5d061 !important; color: #ffffff !important; box-shadow: 0 4px 16px rgba(212, 175, 55, 0.25) !important;
        }
        .shop-card { background: #ffffff; color: #111827; border: 1px solid rgba(212, 175, 55, 0.35); border-radius: 18px; padding: 14px; box-shadow: 0 8px 24px rgba(0,0,0,0.22); margin-bottom: 8px; }
        .shop-img-wrap { position: relative; background: #f8fafc; border-radius: 12px; height: 210px; display: flex; align-items: center; justify-content: center; overflow: hidden; margin-bottom: 10px; }
        .shop-img { max-height: 195px; max-width: 92%; object-fit: contain; }
        .shop-badge-left { position: absolute; top: 8px; left: 8px; background: #111827; color: #f5d061; padding: 3px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; }
        .shop-badge-right { position: absolute; top: 8px; right: 8px; background: #ffffff; color: #111827; padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 700; box-shadow: 0 2px 6px rgba(0,0,0,0.12); }
        .shop-brand { font-size: 0.70rem; letter-spacing: 0.08em; text-transform: uppercase; color: #6b7280; font-weight: 700; }
        .shop-title-row { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; margin: 4px 0 8px 0; }
        .shop-title { font-size: 0.90rem; font-weight: 700; color: #111827; line-height: 1.25; height: 2.5em; overflow: hidden; }
        .shop-price { font-size: 0.88rem; font-weight: 700; color: #b45309; white-space: nowrap; }
        .shop-specs { border-top: 1px solid #f3f4f6; padding-top: 8px; display: flex; justify-content: space-between; font-size: 0.72rem; color: #4b5563; }
        </style>
        """
    )


def _toggle_favorite(title_raw: str) -> None:
    if "fav_movies" not in st.session_state:
        st.session_state["fav_movies"] = []
    if title_raw in st.session_state["fav_movies"]:
        st.session_state["fav_movies"].remove(title_raw)
    else:
        st.session_state["fav_movies"].append(title_raw)
    user = st.session_state.get("auth_user")
    if user:
        save_user_favorites(user["username"], st.session_state["fav_movies"])


def _render_premiere_hero(
    row: pd.Series,
    img_url: str,
    vi_desc: str,
    key_prefix: str,
    on_select_movie: Callable[[str], None] | None,
) -> None:
    mid = int(row["movie_id"])
    title_raw = str(row["title"])
    title_esc = html.escape(title_raw)
    director_esc = html.escape(str(row.get("director") or "Đang cập nhật"))
    genre_esc = html.escape(str(row.get("genres_str") or row.get("primary_genre") or "Cinema"))
    year_esc = html.escape(str(row.get("release_year") or ""))
    vote = float(row.get("vote_average", 0.0))
    desc_esc = html.escape(str(vi_desc)[:230] + ("..." if len(str(vi_desc)) > 230 else ""))

    hero_html = (
        f'<div class="premiere-hero">'
        f'<div class="premiere-bg" style="background-image:url(\'{img_url}\');"></div>'
        f'<div class="premiere-grad"></div>'
        f'<div class="premiere-inner">'
        f'<img src="{img_url}" class="premiere-poster" alt="{title_esc}">'
        f'<div>'
        f'<div class="premiere-kicker">✦ PREMIERE SPOTLIGHT • {genre_esc}</div>'
        f'<div class="premiere-title">{title_esc}</div>'
        f'<div class="premiere-meta">⭐ <span>{vote:.1f}/10</span> &nbsp;•&nbsp; 📅 {year_esc} &nbsp;•&nbsp; Đạo diễn: <span>{director_esc}</span></div>'
        f'<div class="premiere-desc">{desc_esc}</div>'
        f'</div></div></div>'
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    b1, b2, _ = st.columns([1.4, 0.7, 3.9])
    with b1:
        if st.button("▶ Xem chi tiết & Trailer", key=f"{key_prefix}_hero_play_{mid}", width="stretch"):
            if on_select_movie:
                on_select_movie(title_raw)
            st.rerun()
    with b2:
        is_fav = title_raw in st.session_state["fav_movies"]
        if st.button("❤️ Đã thích" if is_fav else "♡ Thích", key=f"{key_prefix}_hero_fav_{mid}", width="stretch"):
            _toggle_favorite(title_raw)
            st.rerun()
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)


def _render_single_movie_card(
    col,
    row: pd.Series,
    img_url: str,
    vi_desc: str,
    key_prefix: str,
    idx: int,
    on_select_movie: Callable[[str], None] | None,
) -> None:
    mid = int(row["movie_id"])
    title_raw = str(row["title"])
    title_esc = html.escape(title_raw)
    director_esc = html.escape(str(row.get("director") or "Đang cập nhật"))
    genre_esc = html.escape(str(row.get("primary_genre") or "Cinema"))
    desc_esc = html.escape(str(vi_desc)[:88] + "...")
    vote = float(row.get("vote_average", 0.0))

    with col:
        free_badge = (
            '<div style="position:absolute;left:10px;bottom:10px;background:rgba(16,185,129,0.92);color:#06281e;'
            'padding:3px 9px;border-radius:999px;font-size:0.65rem;font-weight:800;letter-spacing:0.06em;">▶ XEM TRỌN BỘ</div>'
            if is_public_domain(title_raw)
            else ""
        )
        card_html = (
            f'<div class="cine-card">'
            f'<div class="cine-poster-wrap">'
            f'<img src="{img_url}" class="cine-poster-img" alt="{title_esc}">'
            f'<div class="cine-vignette"></div>'
            f'<div class="cine-genre-tag">{genre_esc}</div>'
            f'<div class="cine-rating-pill"><span>★</span> {vote:.1f}</div>'
            f'{free_badge}'
            f'</div>'
            f'<div class="cine-body">'
            f'<div class="cine-title" title="{title_esc}">{title_esc}</div>'
            f'<div class="cine-dir">Đạo diễn: <span>{director_esc}</span></div>'
            f'<div class="cine-desc">{desc_esc}</div>'
            f'</div></div>'
        )
        st.markdown(card_html, unsafe_allow_html=True)

        b1, b2 = st.columns([3.5, 1])
        with b1:
            if st.button("▶ Xem chi tiết", key=f"{key_prefix}_play_{mid}_{idx}", width="stretch"):
                if on_select_movie:
                    on_select_movie(title_raw)
                st.rerun()
        with b2:
            is_fav = title_raw in st.session_state["fav_movies"]
            if st.button("❤️" if is_fav else "♡", key=f"{key_prefix}_fav_{mid}_{idx}", width="stretch"):
                _toggle_favorite(title_raw)
                st.rerun()


def render_movie_detail(
    row: pd.Series,
    on_back: Callable[[], None],
) -> None:
    """Render Luxury Movie Detail View with poster, director, cast, full Vietnamese plot, and Trailer."""
    if "fav_movies" not in st.session_state:
        st.session_state["fav_movies"] = []

    mid = int(row["movie_id"])
    title_raw = str(row["title"])
    poster_map = get_posters_batch([(mid, title_raw, str(row.get("release_year", "")), str(row.get("primary_genre", "")))])
    vi_map = translate_overviews_batch([(mid, str(row.get("overview", "")))])

    poster_url = poster_map.get(mid) or make_fallback_poster_svg(title_raw, row.get("release_year", ""), row.get("primary_genre", ""))
    vi_plot = vi_map.get(mid, str(row.get("overview", "")))

    b_back, b_fav, _ = st.columns([1.4, 1.4, 3.2])
    with b_back:
        if st.button("⬅️ Quay lại danh sách", key=f"detail_back_{mid}", width="stretch"):
            on_back()
            st.rerun()
    with b_fav:
        is_fav = title_raw in st.session_state["fav_movies"]
        if st.button("❤️ Đã thích" if is_fav else "♡ Thêm yêu thích", key=f"detail_fav_{mid}", width="stretch"):
            _toggle_favorite(title_raw)
            st.rerun()

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    col_img, col_info = st.columns([1.15, 2.5])
    with col_img:
        st.markdown(
            f'<div style="border-radius:16px;overflow:hidden;border:1px solid rgba(212,175,55,0.45);box-shadow:0 18px 44px rgba(0,0,0,0.65);">'
            f'<img src="{poster_url}" style="width:100%;display:block;object-fit:cover;" alt="{html.escape(title_raw)}"></div>',
            unsafe_allow_html=True,
        )
    with col_info:
        raw_genres = row.get("genres_list")
        genres_list = list(raw_genres) if raw_genres is not None else []
        genres_html = " ".join(
            f"<span style='display:inline-block;padding:3px 11px;margin-right:6px;border-radius:999px;font-size:0.75rem;font-weight:700;color:#f5d061;border:1px solid rgba(212,175,55,0.35);background:rgba(212,175,55,0.08);'>{html.escape(str(g))}</span>"
            for g in genres_list
        )
        director = html.escape(str(row.get("director") or "Đang cập nhật"))
        cast_str = html.escape(str(row.get("cast_str") or "Đang cập nhật"))
        keywords_str = html.escape(str(row.get("keywords_str") or ""))
        year = html.escape(str(row.get("release_year") or ""))
        vote = float(row.get("vote_average", 0.0))
        votes = int(row.get("vote_count", 0))

        kw_block = (
            f'<div style="margin-top:12px;font-size:0.82rem;color:#9ca3af;">'
            f'<strong style="color:#e5c158;">🏷️ Từ khóa:</strong> {keywords_str}</div>'
            if keywords_str
            else ""
        )

        detail_html = (
            f'<div style="background:linear-gradient(155deg,rgba(20,24,34,0.95),rgba(10,12,18,0.98));'
            f'border:1px solid rgba(212,175,55,0.28);border-radius:18px;padding:24px 28px;box-shadow:0 16px 40px rgba(0,0,0,0.5);">'
            f'<div style="font-family:\'Playfair Display\',Georgia,serif;font-size:2.1rem;font-weight:700;color:#ffffff;line-height:1.15;margin-bottom:10px;">'
            f'{html.escape(title_raw)} <span style="color:#d4af37;font-size:1.25rem;font-weight:400;">({year})</span></div>'
            f'<div style="margin-bottom:14px;">{genres_html}</div>'
            f'<div style="font-size:0.95rem;color:#fef3c7;margin-bottom:14px;">'
            f'⭐ <strong>{vote:.1f}/10</strong> <span style="color:#9ca3af;font-size:0.85rem;">({votes:,} lượt đánh giá TMDB)</span></div>'
            f'<div style="font-size:0.92rem;color:#d1d5db;margin-bottom:8px;">'
            f'<strong style="color:#e5c158;">🎬 Đạo diễn:</strong> {director}</div>'
            f'<div style="font-size:0.92rem;color:#d1d5db;margin-bottom:14px;">'
            f'<strong style="color:#e5c158;">🎭 Diễn viên chính:</strong> {cast_str}</div>'
            f'<div style="font-size:0.95rem;color:#f3f4f6;line-height:1.65;border-top:1px solid rgba(255,255,255,0.08);padding-top:12px;">'
            f'<strong style="color:#e5c158;">📖 Tóm tắt cốt truyện:</strong><br>{html.escape(vi_plot)}</div>'
            f'{kw_block}</div>'
        )
        st.markdown(detail_html, unsafe_allow_html=True)

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)
    embed_url = get_full_movie_embed(title_raw)
    trailer_url = get_trailer_url(mid, title_raw, str(row.get("release_year", "")))

    tab_watch, tab_trailer = st.tabs(["🎬 Xem Phim Trọn Bộ", "🎥 Trailer Chính Thức"])
    with tab_watch:
        if embed_url:
            st.success("🎞️ Phim thuộc **Public Domain (Miễn phí bản quyền)** — đang phát trực tiếp bản đầy đủ từ Internet Archive:")
            components.iframe(embed_url, height=520)
        else:
            st.info(
                "🔒 Bộ phim này thuộc bản quyền thương mại nên không phát lậu trực tiếp trên web. "
                "Bạn có thể xem **Trailer chính thức** bên dưới hoặc tìm nguồn chiếu bản quyền hợp pháp:"
            )
            links = get_legal_watch_links(title_raw, str(row.get("release_year", "")))
            l_cols = st.columns(len(links))
            for idx_l, (site_name, site_url) in enumerate(links.items()):
                l_cols[idx_l].markdown(f"[🌐 Xem bản quyền trên **{site_name}**]({site_url})")
            if trailer_url:
                v_col, _ = st.columns([1.8, 1])
                with v_col:
                    st.video(trailer_url)

    with tab_trailer:
        if trailer_url:
            v_col, _ = st.columns([1.8, 1])
            with v_col:
                st.video(trailer_url)
        else:
            fb_url = get_youtube_search_fallback(title_raw, str(row.get("release_year", "")))
            st.markdown(f"[🔎 Tìm trailer trên YouTube cho **{html.escape(title_raw)}**]({fb_url})")


def render_about_page(movies_count: int, products_count: int) -> None:
    """Render the Luxury 'Giới thiệu' (About & Architecture) page."""
    hero_about = (
        '<div style="background:linear-gradient(145deg,rgba(25,30,42,0.95),rgba(10,12,18,0.98));'
        'border:1px solid rgba(212,175,55,0.35);border-radius:20px;padding:30px 34px;margin-bottom:20px;'
        'box-shadow:0 20px 50px rgba(0,0,0,0.55);">'
        '<div style="font-size:0.72rem;letter-spacing:0.25em;color:#d4af37;text-transform:uppercase;font-weight:700;margin-bottom:8px;">'
        '✦ INTELLIGENT HYBRID RECOMMENDER SYSTEM</div>'
        '<div style="font-family:\'Playfair Display\',Georgia,serif;font-size:2.1rem;font-weight:700;color:#ffffff;margin-bottom:10px;">'
        'CINEMATE &amp; SMART SHOP</div>'
        '<div style="font-size:0.96rem;color:#d1d5db;line-height:1.65;max-width:860px;">'
        'Nền tảng gợi ý phim và sản phẩm công nghệ thông minh, kết hợp sức mạnh của '
        '<strong style="color:#f5d061;">Xử lý ngôn ngữ tự nhiên (Sentence Embeddings)</strong>, '
        '<strong style="color:#f5d061;">Phân cụm K-Means</strong> và '
        '<strong style="color:#f5d061;">Lọc cộng tác (SVD Matrix Factorization)</strong> '
        'trên dữ liệu thực tế từ TMDB 5000, MovieLens và Amazon Reviews 2023.'
        '</div></div>'
    )
    st.markdown(hero_about, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Kho Phim TMDB", f"{movies_count:,}")
    c2.metric("Sản phẩm Điện tử", f"{products_count:,}")
    c3.metric("Thuật toán AI", "5 + Hybrid")
    c4.metric("Phim Public Domain", "6 phim xem trọn bộ")

    st.divider()
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown(
            """
### 🧠 Các thuật toán được triển khai
1. **Nhóm kinh điển (Baseline):**
   - `CountVectorizer + Cosine Similarity`
   - `TF-IDF + Cosine Similarity`
   - `TF-IDF + TruncatedSVD` (giảm chiều không gian latent)
2. **Nhóm hiện đại (Advanced & Hybrid):**
   - `Sentence Transformers (all-MiniLM-L6-v2)` mã hóa ngữ nghĩa sâu 384 chiều
   - `K-Means Clustering` phân nhóm nội dung + xếp hạng trong cụm
   - `Collaborative Filtering (SVD)` + `Hybrid Weighted Ranking`
"""
        )
    with col_r:
        st.markdown(
            """
### 🎬 Hướng dẫn trải nghiệm nhanh
- **Xem phim trực tiếp:** Chọn **`🎞️ Phim miễn phí (Xem ngay)`** ở thanh bên (gồm các phim kinh điển Public Domain như *Night of the Living Dead*, *Metropolis*, *Charade*, *The General*, *His Girl Friday*, *Nosferatu*) rồi bấm **`▶ Xem chi tiết`** để phát trọn bộ phim ngay trên web.
- **Khám phá & Cá nhân hóa:** Bấm **`♡`** để lưu phim yêu thích, hệ thống tự động gợi ý danh sách tương tự theo ngữ nghĩa.
- **Phân quyền tài khoản:** Khách xem tự do không cần đăng nhập; tài khoản **`admin / admin123`** mở thêm tab **`Thực nghiệm`** và **`Quản lý kho`**.
"""
        )


def render_cinemate_showcase(
    df: pd.DataFrame,
    key_prefix: str = "cine",
    featured_first_row: bool = True,
    on_select_movie: Callable[[str], None] | None = None,
) -> None:
    """Render Widescreen Premiere Spotlight + 4-column 2:3 Luxury Poster Grid."""
    if df.empty:
        st.info("Không tìm thấy phim phù hợp.")
        return

    if "fav_movies" not in st.session_state:
        st.session_state["fav_movies"] = []

    poster_map = get_posters_batch([
        (int(r["movie_id"]), str(r["title"]), str(r["release_year"]), str(r["primary_genre"]))
        for _, r in df.iterrows()
    ])
    vi_map = translate_overviews_batch([
        (int(r["movie_id"]), str(r.get("overview", "")))
        for _, r in df.iterrows()
    ])

    rows = [r for _, r in df.iterrows()]
    idx_cursor = 0

    if featured_first_row and len(rows) >= 1:
        r0 = rows[0]
        mid0 = int(r0["movie_id"])
        img0 = poster_map.get(mid0) or make_fallback_poster_svg(r0["title"], r0.get("release_year", ""), r0.get("primary_genre", ""))
        _render_premiere_hero(r0, img0, vi_map.get(mid0, ""), key_prefix, on_select_movie)
        idx_cursor = 1

    while idx_cursor < len(rows):
        cols = st.columns(4)
        for c_i in range(4):
            if idx_cursor >= len(rows):
                break
            r = rows[idx_cursor]
            mid = int(r["movie_id"])
            img_url = poster_map.get(mid) or make_fallback_poster_svg(r["title"], r.get("release_year", ""), r.get("primary_genre", ""))
            _render_single_movie_card(cols[c_i], r, img_url, vi_map.get(mid, ""), key_prefix, idx_cursor, on_select_movie)
            idx_cursor += 1


def render_cinemate_grid(
    df: pd.DataFrame,
    scores: List[float] | None = None,
    cols_per_row: int = 4,
    key_prefix: str = "cine_g",
    on_select_movie: Callable[[str], None] | None = None,
) -> None:
    render_cinemate_showcase(df, key_prefix=key_prefix, featured_first_row=False, on_select_movie=on_select_movie)


def render_shop_grid(
    df: pd.DataFrame,
    scores: List[float] | None = None,
    cols_per_row: int = 3,
    key_prefix: str = "shop",
    on_select_item: Callable[[str], None] | None = None,
) -> None:
    """Render clean white e-commerce 'You may also like' product cards."""
    if df.empty:
        st.info("Không có sản phẩm nào để hiển thị.")
        return

    for start in range(0, len(df), cols_per_row):
        cols = st.columns(cols_per_row)
        chunk = df.iloc[start : start + cols_per_row]
        for idx, (_, row) in enumerate(chunk.iterrows()):
            iid = str(row["item_id"])
            title_raw = str(row["title"])
            title_esc = html.escape(title_raw)
            brand_esc = html.escape(str(row.get("brand") or "Electronics")[:24])
            rating = float(row.get("average_rating", 0.0))
            rating_num = int(row.get("rating_number", 0))
            price = str(row.get("price") or "N/A")
            price_txt = f"${price}" if price not in ("N/A", "None", "") and not price.startswith("$") else ("Popular" if price in ("N/A", "None", "") else price)
            raw_img = str(row.get("image_url") or "").strip()
            img_url = raw_img if raw_img.startswith("http") else make_fallback_poster_svg(title_raw, brand_esc)
            badge_left = f"Match {scores[start + idx]:.0%}" if scores is not None else "Featured"

            with cols[idx]:
                st.markdown(
                    f'<div class="shop-card">'
                    f'<div class="shop-img-wrap">'
                    f'<img src="{img_url}" class="shop-img" alt="{title_esc}">'
                    f'<div class="shop-badge-left">{badge_left}</div>'
                    f'<div class="shop-badge-right">★ {rating:.1f}</div>'
                    f'</div>'
                    f'<div class="shop-brand">{brand_esc}</div>'
                    f'<div class="shop-title-row">'
                    f'<div class="shop-title" title="{title_esc}">{title_esc}</div>'
                    f'<div class="shop-price">{html.escape(price_txt)}</div>'
                    f'</div>'
                    f'<div class="shop-specs">'
                    f'<span>💬 {rating_num:,} đánh giá</span>'
                    f'<span>✨ {html.escape(str(row.get("categories_str", "Electronics")).split(",")[0][:18])}</span>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
                if "fav_products" not in st.session_state:
                    st.session_state["fav_products"] = []
                b1, b2 = st.columns([3.5, 1])
                with b1:
                    if st.button("🔍 Xem chi tiết", key=f"{key_prefix}_sim_{iid}_{start}_{idx}", width="stretch"):
                        if on_select_item:
                            on_select_item(iid)
                        st.rerun()
                with b2:
                    is_fav_p = iid in st.session_state["fav_products"]
                    if st.button("❤️" if is_fav_p else "♡", key=f"{key_prefix}_pfav_{iid}_{start}_{idx}", width="stretch"):
                        if is_fav_p:
                            st.session_state["fav_products"].remove(iid)
                        else:
                            st.session_state["fav_products"].append(iid)
                        st.rerun()


def render_product_detail(row: pd.Series, on_back: Callable[[], None]) -> None:
    """Render clean Luxury Product Detail View with Vietnamese description and specs."""
    if "fav_products" not in st.session_state:
        st.session_state["fav_products"] = []

    iid = str(row["item_id"])
    title_raw = str(row["title"])
    brand = str(row.get("brand") or "Electronics")
    price = str(row.get("price") or "N/A")
    price_txt = f"${price}" if price not in ("N/A", "None", "") and not price.startswith("$") else ("Đang cập nhật" if price in ("N/A", "None", "") else price)
    rating = float(row.get("average_rating", 0.0))
    rating_num = int(row.get("rating_number", 0))
    cats = str(row.get("categories_str") or "Electronics")
    raw_img = str(row.get("image_url") or "").strip()
    img_url = raw_img if raw_img.startswith("http") else make_fallback_poster_svg(title_raw, brand)

    raw_desc = str(row.get("description") or title_raw)
    vi_map = translate_overviews_batch([(abs(hash(iid)) % 10**9, raw_desc)])
    vi_desc = vi_map.get(abs(hash(iid)) % 10**9, raw_desc)

    b_back, b_fav, _ = st.columns([1.4, 1.4, 3.2])
    with b_back:
        if st.button("⬅️ Quay lại cửa hàng", key=f"pdetail_back_{iid}", width="stretch"):
            on_back()
            st.rerun()
    with b_fav:
        is_fav = iid in st.session_state["fav_products"]
        if st.button("❤️ Đã lưu" if is_fav else "♡ Lưu sản phẩm", key=f"pdetail_fav_{iid}", width="stretch"):
            if is_fav:
                st.session_state["fav_products"].remove(iid)
            else:
                st.session_state["fav_products"].append(iid)
            st.rerun()

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    col_img, col_info = st.columns([1.15, 2.5])
    with col_img:
        st.markdown(
            f'<div style="background:#ffffff;border-radius:18px;padding:24px;border:1px solid rgba(212,175,55,0.45);'
            f'display:flex;align-items:center;justify-content:center;min-height:320px;box-shadow:0 16px 40px rgba(0,0,0,0.45);">'
            f'<img src="{img_url}" style="max-height:290px;max-width:100%;object-fit:contain;" alt="{html.escape(title_raw)}"></div>',
            unsafe_allow_html=True,
        )
    with col_info:
        detail_html = (
            f'<div style="background:linear-gradient(155deg,rgba(20,24,34,0.95),rgba(10,12,18,0.98));'
            f'border:1px solid rgba(212,175,55,0.28);border-radius:18px;padding:24px 28px;">'
            f'<div style="font-size:0.75rem;letter-spacing:0.16em;text-transform:uppercase;color:#d4af37;font-weight:700;margin-bottom:6px;">'
            f'{html.escape(brand)} &bull; {html.escape(cats)}</div>'
            f'<div style="font-family:\'Playfair Display\',Georgia,serif;font-size:1.75rem;font-weight:700;color:#ffffff;line-height:1.2;margin-bottom:12px;">'
            f'{html.escape(title_raw)}</div>'
            f'<div style="display:flex;gap:22px;align-items:center;margin-bottom:14px;">'
            f'<span style="font-size:1.35rem;font-weight:700;color:#f5d061;">{html.escape(price_txt)}</span>'
            f'<span style="font-size:0.92rem;color:#fef3c7;">⭐ <strong>{rating:.1f}/5.0</strong> '
            f'<span style="color:#9ca3af;">({rating_num:,} lượt đánh giá Amazon)</span></span></div>'
            f'<div style="font-size:0.94rem;color:#f3f4f6;line-height:1.65;border-top:1px solid rgba(255,255,255,0.08);padding-top:12px;">'
            f'<strong style="color:#e5c158;">📋 Mô tả chi tiết sản phẩm:</strong><br>{html.escape(vi_desc)}</div>'
            f'</div>'
        )
        st.markdown(detail_html, unsafe_allow_html=True)
