# Intelligent Hybrid Recommender System — Giai đoạn 1

Dự án hệ thống gợi ý lai đa miền (Hybrid Recommender System) sử dụng 3 bộ dữ liệu thực tế:
1. **TMDB 5000 Movies & Credits** (nội dung & metadata phim)
2. **MovieLens Latest Small** (tương tác người dùng–phim `ratings.csv`, `links.csv`)
3. **Amazon Reviews 2023 — Category `All_Beauty`** (chỉ tải danh mục `All_Beauty`, không tải toàn bộ Amazon Reviews 2023)

## Yêu cầu hệ thống
- **Hệ điều hành:** Windows 10/11
- **Python:** Python 3.11+

## Hướng dẫn từng lệnh Terminal (Windows PowerShell)

### 1. Di chuyển vào thư mục dự án
```powershell
cd d:\duancuoiky_hocmay\hybrid-recommender-system
```

### 2. Tạo và kích hoạt môi trường ảo Python 3.11+
*(Nếu máy cài nhiều phiên bản Python, có thể dùng `py -3.11 -m venv .venv`)*
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Cài đặt thư viện
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Kiểm tra môi trường
```powershell
python scripts/check_env.py
```

### 5. Tải và kiểm tra 3 bộ dữ liệu
```powershell
python scripts/download_data.py
```

### 6. Chạy kiểm thử Giai đoạn 1
```powershell
pytest -v
```
