# Dataset Documentation: TMDB 5000 Movies Dataset

## 1. Nguồn dữ liệu
Dự án sử dụng bộ dữ liệu **TMDB 5000 Movie Dataset** (gồm 2 file: `tmdb_5000_movies.csv` và `tmdb_5000_credits.csv`), có nguồn gốc từ Kaggle / The Movie Database (TMDB).

- `tmdb_5000_movies.csv`: Chứa thông tin tổng quan, thể loại, từ khóa, điểm đánh giá, số lượt bình chọn, ngày phát hành của ~4,803 bộ phim.
- `tmdb_5000_credits.csv`: Chứa danh sách diễn viên (`cast`) và đội ngũ sản xuất (`crew`, bao gồm đạo diễn `Director`).

## 2. Schema sau khi gộp & tiền xử lý (`data/processed/movies_clean.parquet`)

| Trường | Kiểu dữ liệu | Mô tả |
|---|---|---|
| `movie_id` | `int` | ID duy nhất của phim trên TMDB |
| `title` | `str` | Tên phim |
| `genres_list` / `genres_str` | `list[str]` / `str` | Danh sách thể loại (Action, Sci-Fi, ...) |
| `primary_genre` | `str` | Thể loại chính đầu tiên |
| `overview` | `str` | Tóm tắt nội dung phim |
| `keywords_list` / `keywords_str` | `list[str]` / `str` | Top 10 từ khóa đặc trưng |
| `cast_list` / `cast_str` | `list[str]` / `str` | Top 5 diễn viên chính |
| `director` | `str` | Đạo diễn chính của phim |
| `vote_average` | `float` | Điểm đánh giá trung bình (0–10) |
| `vote_count` | `int` | Số lượng lượt đánh giá |
| `release_date` / `release_year` | `str` | Ngày và năm phát hành |
| `bow_text` | `str` | Văn bản chuẩn hóa cho CountVectorizer, TF-IDF, SVD |
| `semantic_text` | `str` | Văn bản ngữ nghĩa tự nhiên cho Sentence Transformers |

## 3. Hướng dẫn tải dữ liệu

### Cách 1: Tự động qua pipeline
Khi chạy `python train.py` hoặc gọi `src.data.loader.load_raw_data(config)`, hệ thống tự động tải `tmdb_5000_movies.csv` và `tmdb_5000_credits.csv` vào `data/raw/` nếu chưa tồn tại.

### Cách 2: Tải thủ công
1. Tải từ Kaggle: [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
2. Giải nén và đặt 2 file vào thư mục `data/raw/`:
   - `data/raw/tmdb_5000_movies.csv`
   - `data/raw/tmdb_5000_credits.csv`
