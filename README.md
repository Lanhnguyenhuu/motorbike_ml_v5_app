# MOTORBIKE ML – Dự đoán giá xe máy & Phát hiện bất thường

Đồ án tốt nghiệp **DL07 – K314**  
Nhóm: Hữu Lành · Hoàng Anh . Tấn Đạt

Ứng dụng Streamlit dự đoán giá bán xe máy cũ trên Chợ Tốt TP.HCM và phát hiện tin đăng bất thường (residual-based).

## Cấu trúc thư mục

```
motorbike_ml_app/
├── app.py                          # Ứng dụng Streamlit chính
├── best_price_model_bundle.joblib  # XGBoost + metadata
├── xgb_model.json                  # Native XGBoost (ưu tiên load)
├── feature_names.json              # 105 features
├── data_motobikes.xlsx             # Dữ liệu gốc (~7.2k tin)
├── df_model_clean.csv              # Dữ liệu đã làm sạch (~7.1k)
├── requirements.txt
└── README.md
```

## Chạy local (Windows / macOS / Linux)

```bash
cd motorbike_ml_app
pip install -r requirements.txt
streamlit run app.py
```

Mở trình duyệt: http://localhost:8501

## Deploy lên Streamlit Community Cloud (miễn phí)

1. Tạo repository GitHub mới (public hoặc private).
2. Upload **toàn bộ** nội dung thư mục `motorbike_ml_app` lên repo (root của repo).
3. Vào https://share.streamlit.io → **New app**
4. Chọn repo → Branch `main` → Main file path: `app.py`
5. Click **Deploy**.

Sau 1–2 phút app sẽ có URL dạng:  
`https://your-app-name.streamlit.app`

**Lưu ý Cloud:**
- Free tier giới hạn RAM ~1GB. App này (~13MB model + data) chạy ổn.
- Nếu bị timeout lần đầu, đợi model load xong rồi refresh.

## Giao diện

| Trang sidebar | Nội dung |
|---------------|----------|
| 🏠 Thách thức doanh nghiệp | Bối cảnh, số liệu tổng quan, 4 chức năng chính |
| 📊 Đánh giá & Báo cáo | Metrics MAE/R², pipeline, feature importance, anomaly stats |
| 🔮 Dự báo / Phân tích / Khuyến nghị | 3 tab: Dự đoán 1 xe · Kiểm tra anomaly · Batch CSV |

## Anomaly detection (residual)

```
resid_pct = (giá_đăng − giá_model) / giá_model × 100

≤ −35%  → QUÁ RẺ
−35 ~ −20% → Hơi rẻ
−20 ~ +25% → Bình thường
+25 ~ +50% → Hơi đắt
≥ +50%  → QUÁ ĐẮT
```

## Model

- **Thuật toán**: XGBoost Regressor (target = log1p(price))
- **MAE**: ≈ 9,21 triệu VND
- **R² (log)**: ≈ 0,75
- **Features**: 105 (age, km, desc_len, 6 text flags + one-hot brand/model/loại/dung tích/xuất xứ/quận)

## Liên hệ / Nguồn

Dữ liệu: tin đăng Chợ Tốt khu vực TP.HCM.  
Pipeline đầy đủ nằm trong folder `price_prediction/` của project gốc.
