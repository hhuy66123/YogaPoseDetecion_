# Yoga Pose Classification & Real-time Demo

Dự án này xây dựng hệ thống **nhận dạng tư thế Yoga** từ camera theo thời gian thực, sử dụng:

- **MediaPipe Pose** để trích xuất keypoints cơ thể
- **Machine Learning (Logistic Regression)** để phân loại tư thế
- Tích hợp demo realtime bằng **OpenCV**.

## Mục tiêu

- Phân loại một số tư thế Yoga cơ bản từ hình ảnh/video:
  - `Downdog`
  - `Goddess`
  - `Plank`
  - `Tree`
  - `Warrior2`
- Xây dựng pipeline đầy đủ:
  1. Chuẩn hóa dữ liệu (keypoints)
  2. Dùng mô hình đã train sẵn từ google colab
  3. Demo dự đoán realtime từ webcam

---

## 🏗 Cấu trúc thư mục

```bash
.
├── main.py                 # Script chạy demo realtime từ webcam
├── models/
│   ├── yoga_logreg_5class.pkl   # Model đã train
│   └── yoga_scaler_5class.pkl   # StandardScaler tương ứng
├── requirements.txt        # Danh sách thư viện Python cần cài
└── README.md               # File mô tả dự án (file này)
```
