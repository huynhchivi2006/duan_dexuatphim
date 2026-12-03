"""Trang 5: About Project - Mục tiêu, công nghệ, kiến trúc và tài liệu tham khảo."""

import streamlit as st

st.set_page_config(page_title="About Project", page_icon="ℹ️", layout="wide")
st.title("ℹ️ Giới Thiệu Dự Án")

st.markdown(
    """
### 1. Mục tiêu dự án
Xây dựng hệ thống gợi ý phim thông minh (**Intelligent Movie Recommendation System**) mang tính học thuật và thực nghiệm cao, cho phép:
- Tìm kiếm và tra cứu thông tin chi tiết phim trên bộ dữ liệu **TMDB 5000**.
- Triển khai thực tế và đối chiếu **5 thuật toán gợi ý** thuộc 2 nhóm: Kinh điển (Bag-of-Words / TF-IDF / TruncatedSVD) và Hiện đại (Sentence Transformers `all-MiniLM-L6-v2` / K-Means Clustering).
- Đánh giá định lượng bằng các chỉ số chuẩn: `Precision@K`, `Recall@K`, `F1@K`, `NDCG@K`, `Intra-list Diversity`, `Silhouette Score`, `Davies-Bouldin Index`, `Calinski-Harabasz Index`, cùng thời gian thực thi và dung lượng lưu trữ.

### 2. Công nghệ sử dụng
- **Ngôn ngữ & Xử lý dữ liệu:** Python 3.11+, Pandas, NumPy, SciPy, PyYAML, PyArrow
- **Machine Learning & NLP:** Scikit-learn (`CountVectorizer`, `TfidfVectorizer`, `TruncatedSVD`, `KMeans`, `PCA`), Sentence Transformers (`all-MiniLM-L6-v2`), PyTorch, Joblib
- **Trực quan hóa & Web UI:** Streamlit, Plotly, Matplotlib, Seaborn
- **Kiểm thử:** Pytest

### 3. Kiến trúc hệ thống
- `src/data/` & `src/preprocessing/`: Tải, kiểm tra tính toàn vẹn, làm sạch và sinh 2 biểu diễn văn bản (`bow_text`, `semantic_text`).
- `src/recommenders/`: Giao diện thống nhất `BaseRecommender` với 5 lớp cài đặt độc lập, hỗ trợ lưu/tải model bằng Joblib & NumPy.
- `src/evaluation/`: Tính các chỉ số Recommendation, Clustering và Profiler tốc độ/dung lượng.
- `app/`: Giao diện Streamlit đa trang phục vụ trình diễn và phân tích.

### 4. Tài liệu & Repository tham khảo
- [abhinandmv/Movie-Recommendation-System](https://github.com/abhinandmv/Movie-Recommendation-System)
- [manishkr6/movie-recommendation-system](https://github.com/manishkr6/movie-recommendation-system)
- [niranjanblank/MovieRecommenderSystem](https://github.com/niranjanblank/MovieRecommenderSystem)
- Dataset: TMDB 5000 Movie Dataset (`tmdb_5000_movies.csv`, `tmdb_5000_credits.csv`)
- Sentence-BERT: Reimers & Gurevych (2019), *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks* (`all-MiniLM-L6-v2`).
"""
)
