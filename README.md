# Intelligent Movie Recommendation System (TMDB 5000)

Hệ thống gợi ý phim thông minh triển khai và so sánh thực nghiệm **5 thuật toán Recommendation System** thuộc hai nhóm: **Kinh điển (Baseline)** và **Hiện đại (Semantic Embeddings & Clustering)** trên bộ dữ liệu TMDB 5000, kèm giao diện web **Streamlit** 5 trang.

## 1. Các thuật toán triển khai

### Nhóm 1 – Thuật toán kinh điển (Baseline)
1. **CountVectorizer + Cosine Similarity**: Biểu diễn Bag-of-Words trên metadata (`genres`, `keywords`, `cast`, `director`, `overview`).
2. **TF-IDF + Cosine Similarity**: Giảm trọng số từ phổ biến, tập trung vào từ có tính phân biệt.
3. **TF-IDF + TruncatedSVD**: Giảm chiều không gian đặc trưng xuống không gian latent + chuẩn hóa L2 + Cosine Similarity.

### Nhóm 2 – Thuật toán hiện đại (Advanced)
4. **Sentence Transformers (`all-MiniLM-L6-v2`) + Cosine Similarity**: Mã hóa ngữ nghĩa toàn bộ mô tả phim thành vector 384 chiều.
5. **Sentence Embeddings + K-Means Clustering**: Phân cụm phim theo chủ đề ngữ nghĩa và xếp hạng Cosine Similarity trong cụm.

## 2. Cấu trúc dự án

```text
├── config.yaml                  # Cấu hình tham số, đường dẫn, random_state=42
├── train.py                     # Pipeline huấn luyện, lưu model & chạy benchmark
├── requirements.txt
├── data/                        # Raw & processed TMDB 5000 + data/README.md
├── models/                      # Lưu artifacts (.joblib, .npy, .npz)
├── src/
│   ├── data/                    # Tải & kiểm tra dữ liệu
│   ├── preprocessing/           # Làm sạch, sinh bow_text & semantic_text
│   ├── recommenders/            # BaseRecommender & 5 thuật toán
│   ├── evaluation/              # Precision@K, Recall@K, F1@K, NDCG@K, Diversity, Clustering
│   └── utils/                   # Config & Logger
├── notebooks/                   # 7 Jupyter notebooks thực nghiệm từng giai đoạn
├── experiments/                 # Bảng kết quả (.csv/.json) & biểu đồ (.png)
├── app/                         # Ứng dụng Streamlit 5 trang
└── tests/                       # Bộ kiểm thử Pytest
```

## 3. Hướng dẫn cài đặt và chạy

### Bước 1: Tạo môi trường ảo và cài đặt thư viện
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Bước 2: Huấn luyện mô hình & Chạy thực nghiệm đánh giá
Lệnh dưới đây sẽ tự động tải TMDB 5000 (nếu chưa có trong `data/raw/`), tiền xử lý dữ liệu, huấn luyện 5 mô hình, chạy khảo sát `TruncatedSVD` & `K-Means`, và xuất kết quả/biểu đồ vào `experiments/`:
```powershell
python train.py
```

### Bước 3: Khởi chạy giao diện Streamlit
```powershell
streamlit run app/Home.py
```

### Bước 4: Chạy kiểm thử tự động
```powershell
pytest -v
```

## 4. Nguồn tham khảo
- [abhinandmv/Movie-Recommendation-System](https://github.com/abhinandmv/Movie-Recommendation-System)
- [manishkr6/movie-recommendation-system](https://github.com/manishkr6/movie-recommendation-system)
- [niranjanblank/MovieRecommenderSystem](https://github.com/niranjanblank/MovieRecommenderSystem)
- TMDB 5000 Movie Dataset (`tmdb_5000_movies.csv`, `tmdb_5000_credits.csv`)
- Reimers & Gurevych (2019), *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*
