"""Shared CSS styling and friendly UI card components for Streamlit."""

import html
import pandas as pd
import streamlit as st

from src.utils.posters import get_posters_batch


def inject_custom_css() -> None:
    """Inject clean, modern card & badge styles."""
    st.markdown(
        """
        <style>
        .movie-card {
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 12px;
            padding: 10px;
            background: rgba(255, 255, 255, 0.03);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
            margin-bottom: 12px;
        }
        .movie-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.18);
        }
        .poster-img {
            width: 100%;
            aspect-ratio: 2 / 3;
            object-fit: cover;
            border-radius: 8px;
            display: block;
            margin-bottom: 8px;
        }
        .hero-poster {
            width: 100%;
            max-width: 220px;
            aspect-ratio: 2 / 3;
            object-fit: cover;
            border-radius: 12px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
        }
        .movie-title {
            font-weight: 700;
            font-size: 0.96rem;
            line-height: 1.25;
            margin-bottom: 4px;
            min-height: 2.4em;
            overflow: hidden;
        }
        .movie-meta {
            font-size: 0.80rem;
            opacity: 0.78;
            margin-bottom: 6px;
        }
        .genre-pill {
            display: inline-block;
            padding: 2px 8px;
            margin: 2px 4px 2px 0;
            border-radius: 999px;
            font-size: 0.74rem;
            background: rgba(59, 130, 246, 0.15);
            border: 1px solid rgba(59, 130, 246, 0.35);
        }
        .sim-badge {
            display: inline-block;
            padding: 3px 9px;
            border-radius: 6px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(16, 185, 129, 0.16);
            color: #10b981;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_genre_pills(genres_str: str) -> str:
    if not genres_str:
        return '<span class="genre-pill">Movie</span>'
    pills = [f'<span class="genre-pill">{html.escape(g.strip())}</span>' for g in str(genres_str).split(",")[:3]]
    return "".join(pills)


def render_hero_movie(movie_row: pd.Series) -> None:
    """Render selected movie hero section with poster and full metadata."""
    primary_genre = str(movie_row.get("primary_genre") or str(movie_row.get("genres_str", "")).split(",")[0]).strip()
    posters = get_posters_batch([
        (int(movie_row["movie_id"]), str(movie_row["title"]), str(movie_row["release_year"]), primary_genre)
    ])
    poster_url = posters[int(movie_row["movie_id"])]

    c_img, c_info = st.columns([1, 3.2])
    with c_img:
        st.markdown(f'<img src="{poster_url}" class="hero-poster" alt="Poster">', unsafe_allow_html=True)
    with c_info:
        st.markdown(f"### 🎞️ {movie_row['title']} ({movie_row['release_year']})")
        st.markdown(render_genre_pills(str(movie_row.get("genres_str", ""))), unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Đánh giá TMDB", f"{float(movie_row['vote_average']):.1f} ⭐")
        m2.metric("Lượt bình chọn", f"{int(movie_row['vote_count']):,}")
        m3.metric("Đạo diễn", str(movie_row.get("director") or "N/A"))
        st.markdown(f"**Diễn viên chính:** {movie_row.get('cast_str') or 'N/A'}")
        st.write(movie_row.get("overview", ""))


def render_movie_grid(df: pd.DataFrame, cols_per_row: int = 5, show_similarity: bool = True) -> None:
    """Render a responsive poster card grid for a DataFrame of movies."""
    if df.empty:
        st.info("Không có phim để hiển thị.")
        return

    batch_input = []
    for _, row in df.iterrows():
        p_genre = str(row.get("primary_genre") or str(row.get("genres_str", "")).split(",")[0]).strip()
        batch_input.append((int(row["movie_id"]), str(row["title"]), str(row["release_year"]), p_genre))
    posters = get_posters_batch(batch_input)

    for start in range(0, len(df), cols_per_row):
        cols = st.columns(cols_per_row)
        chunk = df.iloc[start : start + cols_per_row]
        for col_idx, (_, row) in enumerate(chunk.iterrows()):
            mid = int(row["movie_id"])
            poster_url = posters[mid]
            rank_num = start + col_idx + 1
            title_esc = html.escape(str(row["title"]))
            year_esc = html.escape(str(row.get("release_year", "")))
            vote = float(row.get("vote_average", 0.0))
            genres_html = render_genre_pills(str(row.get("genres_str", "")))

            sim_html = ""
            if show_similarity and "similarity_score" in row:
                sim_val = float(row["similarity_score"])
                cluster_txt = f" • Cụm #{int(row['cluster_id'])}" if "cluster_id" in row else ""
                sim_html = f'<div class="sim-badge">#{rank_num} • Match {sim_val:.1%}{cluster_txt}</div>'
            else:
                sim_html = f'<div class="sim-badge">⭐ {vote:.1f} / 10</div>'

            with cols[col_idx]:
                st.markdown(
                    f"""
                    <div class="movie-card">
                        <img src="{poster_url}" class="poster-img" alt="{title_esc}">
                        {sim_html}
                        <div class="movie-title" title="{title_esc}">{title_esc}</div>
                        <div class="movie-meta">📅 {year_esc} • ⭐ {vote:.1f}</div>
                        <div>{genres_html}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander("Xem tóm tắt"):
                    st.caption(f"**Đạo diễn:** {row.get('director') or 'N/A'}")
                    st.write(str(row.get("overview", "")))
