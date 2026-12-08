# Hệ thống phân tích cảm xúc bình luận tiếng Việt

Đồ án cơ sở CNTT - Trường Công nghệ thông tin Phenikaa.

Phân loại bình luận thành **tích cực / tiêu cực / trung lập**, so sánh mô hình và trực quan hóa bằng dashboard.

## Cấu trúc

```
app.py                  # Ứng dụng web Streamlit (phân tích 1 bình luận + file CSV + dashboard)
src/preprocess.py       # Tiền xử lý văn bản tiếng Việt
src/train.py            # Huấn luyện và so sánh mô hình (Naive Bayes, Logistic Regression, SVM)
src/predict.py          # Nạp mô hình và dự đoán
data/sample_comments.csv  # Dữ liệu mẫu (thay bằng dữ liệu thật)
models/                 # Mô hình đã huấn luyện (tự sinh)
reports/                # Kết quả đánh giá (tự sinh)
```

## Chạy thử

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train              # huấn luyện + so sánh mô hình
streamlit run app.py             # mở web
```

## Định dạng dữ liệu

File CSV gồm cột `text` và `label` (`positive`, `negative`, `neutral`). Có thể thêm cột `date` (YYYY-MM-DD) để vẽ xu hướng theo thời gian.

## Lộ trình

- [x] Khung dự án, mô hình cơ sở (TF-IDF + sklearn)
- [ ] Thu thập dữ liệu thật (UIT-VSFC hoặc bình luận Shopee/Tiki)
- [ ] Mở rộng tiền xử lý: teencode, emoji, tách từ (underthesea/pyvi)
- [ ] Thêm mô hình PhoBERT và so sánh
- [ ] Hoàn thiện dashboard, word cloud
- [ ] Viết báo cáo
