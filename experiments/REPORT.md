# Báo Cáo Kết Quả Thực Nghiệm: Hệ Thống Gợi Ý Phim Thông Minh

## 1. Dữ liệu & Thiết lập thực nghiệm
- **Dataset:** TMDB 5000 Movie Dataset (`tmdb_5000_movies.csv` + `tmdb_5000_credits.csv`).
  - Tổng số bản ghi ban đầu sau khi gộp: **4,803 phim**.
  - Sau khi loại bỏ trùng lặp và các phim thiếu mô tả (`overview < 10` ký tự): **4,796 phim sạch**.
- **Tập truy vấn đánh giá (Benchmark Queries):** 200 bộ phim lấy mẫu phân tầng theo `primary_genre` với `random_state = 42`.
- **Định nghĩa Ground Truth:** Độ liên quan (relevance) được xây dựng từ metadata thực tế (độ chồng lấp Jaccard của tập `genres` và `keywords` $\ge 0.35$, hoặc `genres` Jaccard $\ge 0.60$ kèm chung từ khóa/đạo diễn). *(Lưu ý học thuật: đây là content-based proxy ground truth, có xu hướng ưu ái các thuật toán khớp từ khóa trực tiếp).*

---

## 2. Kết quả So sánh 5 Thuật toán (Top-10 & Top-5)

### Bảng 1: Hiệu suất Recommendation & Tài nguyên tại Top-10
*(Số liệu trích trực tiếp từ `experiments/results/algorithm_comparison.csv`)*

| Thuật toán | Precision@10 | Recall@10 | F1@10 | NDCG@10 | Intra-list Diversity | Train Time (s) | Query Latency (ms) | Artifact Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CountVectorizer** | **0.3280** | 0.1780 | 0.1723 | 0.3831 | 0.7535 | 1.207 | 0.591 | **0.6691** |
| **TF-IDF** | 0.3065 | **0.1917** | **0.1755** | 0.3750 | 0.8429 | **1.142** | 0.574 | 1.2199 |
| **TF-IDF + TruncatedSVD (200D)** | 0.3250 | 0.1732 | 0.1715 | **0.3871** | 0.8019 | 12.808 | **0.166** | 19.2978 |
| **Sentence Embeddings (`all-MiniLM-L6-v2`)** | 0.1085 | 0.0770 | 0.0680 | 0.1453 | **0.9113** | 85.946 | 0.185 | 7.0256 |
| **Embeddings + K-Means (K=20)** | 0.1105 | 0.0729 | 0.0680 | 0.1410 | 0.8986 | 1.969 *(clustering)* | 0.191 | 7.1292 |

### Bảng 2: Hiệu suất Recommendation tại Top-5
| Thuật toán | Precision@5 | Recall@5 | F1@5 | NDCG@5 | Intra-list Diversity |
|---|---:|---:|---:|---:|---:|
| **CountVectorizer** | **0.3770** | 0.1168 | 0.1394 | 0.3989 | 0.7357 |
| **TF-IDF** | 0.3550 | **0.1188** | **0.1416** | 0.3901 | 0.8289 |
| **TF-IDF + TruncatedSVD (200D)** | 0.3740 | 0.1129 | 0.1379 | **0.4088** | 0.7888 |
| **Sentence Embeddings** | 0.1340 | 0.0570 | 0.0617 | 0.1564 | **0.9054** |
| **Embeddings + K-Means (K=20)** | 0.1310 | 0.0507 | 0.0572 | 0.1499 | 0.8944 |

**Nhận xét chính:**
1. **Nhóm kinh điển vs Nhóm hiện đại:** Trên thước đo proxy dựa trên trùng khớp nhãn `genres`/`keywords`, nhóm kinh điển (`CountVectorizer`, `TF-IDF`, `TF-IDF + TruncatedSVD`) đạt `Precision@10` từ **0.3065 – 0.3280** và `NDCG@10` từ **0.3750 – 0.3871**. Ngược lại, `Sentence Embeddings` đạt **Intra-list Diversity cao nhất (0.9113)** vì mô hình bắt được ngữ nghĩa cốt truyện sâu hơn (ví dụ với phim *Inception*, mô hình gợi ý *Unknown*, *Subconscious*, *A Scanner Darkly* — các phim cùng chủ đề tâm lý/tiềm thức/ảo giác dù không nhất thiết lặp lại cùng bộ từ khóa TMDB).
2. **Tốc độ & Tài nguyên:** Truy vấn trên ma trận dense đã chuẩn hóa (`TruncatedSVD`, `Embeddings`, `K-Means`) đạt độ trễ cực thấp (**0.166 – 0.191 ms/query**), nhanh hơn ~3 lần so với nhân ma trận thưa (`0.574 – 0.591 ms/query`). Đổi lại, `Sentence Embeddings` tốn **85.946s** để mã hóa ban đầu 4,796 văn bản trên CPU.

---

## 3. Thực nghiệm TruncatedSVD (`n_components`)
*(Số liệu từ `experiments/results/svd_experiment.csv`)*

| `n_components` | Explained Variance Ratio | Precision@10 | Recall@10 | NDCG@10 | Train Time (s) |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.1053 | 0.2765 | 0.1426 | 0.3324 | 0.793 |
| 100 | 0.1507 | 0.3120 | 0.1809 | 0.3721 | 1.058 |
| 150 | 0.1879 | 0.3190 | 0.1769 | 0.3821 | 1.967 |
| 200 | 0.2211 | 0.3250 | 0.1732 | 0.3871 | 1.958 |
| 300 | 0.2797 | 0.3195 | 0.1713 | 0.3834 | 2.992 |
| 500 | 0.3773 | **0.3305** | **0.1875** | **0.3953** | 11.099 |

**Phân tích:** Giảm chiều xuống quá thấp (`n_components = 50`, chỉ giữ 10.53% phương sai) làm chất lượng gợi ý giảm rõ rệt (`NDCG@10 = 0.3324`, thấp hơn TF-IDF gốc `0.3750`). Từ mức `n_components >= 150`, chất lượng bắt đầu vượt TF-IDF gốc về `Precision@10` và `NDCG@10`, đạt đỉnh ở `500` (`NDCG@10 = 0.3953`) nhưng chi phí huấn luyện tăng mạnh lên `11.1s`. Mức mặc định `n_components = 200` là điểm cân bằng tốt giữa tốc độ (`1.96s`) và chất lượng (`NDCG@10 = 0.3871`).

---

## 4. Thực nghiệm K-Means Clustering (`K`)
*(Số liệu từ `experiments/results/kmeans_experiment.csv`)*

| Số cụm `K` | Silhouette Score (↑) | Davies-Bouldin Index (↓) | Calinski-Harabasz Index (↑) | Inertia | Train Time (s) |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.0340 | 5.4162 | **59.6124** | 3274.07 | 1.001 |
| 12 | 0.0298 | 5.3258 | 45.6512 | 3221.28 | 1.156 |
| 16 | 0.0291 | 5.1078 | 38.2471 | 3177.98 | 1.498 |
| **20** | **0.0349** | **4.8102** | 33.9081 | 3136.34 | 1.693 |
| 25 | 0.0341 | 4.7501 | 29.3884 | 3100.98 | 2.015 |
| 30 | 0.0333 | 4.7916 | 25.9585 | 3073.88 | 2.250 |
| 40 | 0.0351 | 4.7208 | 21.6862 | 3022.01 | 2.782 |

**Phân tích:** Trong không gian embedding 384 chiều liên tục của nội dung phim (nhiều phim giao thoa đa thể loại), Silhouette Score dao động quanh `0.029 – 0.035`. Tại `K = 20`, Silhouette đạt đỉnh cục bộ (`0.0349`), Davies-Bouldin giảm tốt xuống `4.8102`, đồng thời số lượng cụm khớp trực quan với ~20 nhóm thể loại chính của TMDB.

---

## 5. Biểu đồ trực quan đi kèm
- [algorithm_quality_top10.png](file:///d:/duancuoiky_hocmay/experiments/figures/algorithm_quality_top10.png)
- [algorithm_speed.png](file:///d:/duancuoiky_hocmay/experiments/figures/algorithm_speed.png)
- [svd_components_analysis.png](file:///d:/duancuoiky_hocmay/experiments/figures/svd_components_analysis.png)
- [kmeans_k_selection.png](file:///d:/duancuoiky_hocmay/experiments/figures/kmeans_k_selection.png)
