# Yoga Pose Classification & Real-time Demo

This project builds a **real-time Yoga Pose Recognition System** using camera input. It leverages machine learning and computer vision techniques to detect body landmarks and classify poses instantly.

**Core Technologies:**
- **MediaPipe Pose**: For efficient body keypoint extraction.
- **Machine Learning (Logistic Regression)**: For pose classification.
- **OpenCV**: For real-time video processing and rendering.

## Objectives

- **Classify 5 fundamental Yoga poses** from images or video streams:
  - `Downdog` (Chó úp mặt)
  - `Goddess` (Nữ thần)
  - `Plank`
  - `Tree` (Cái cây)
  - `Warrior2` (Chiến binh 2)

- **Build a complete pipeline:**
  1. **Data Normalization**: Pre-process body keypoints for consistency.
  2. **Prediction**: Utilize a pre-trained model (trained on Google Colab).
  3. **Real-time Inference**: Perform predictions on live webcam feed.

---

## Project Structure

```bash
.
├── main.py                 # Script to run real-time demo via webcam
├── models/
│   ├── yoga_logreg_5class.pkl   # Pre-trained Logistic Regression model
│   └── yoga_scaler_5class.pkl   # Corresponding StandardScaler
├── requirements.txt        # List of Python dependencies
└── README.md               # Project documentation
```bash

## How to Run
1. Install dependencies: pip install -r requirements.txt
2. Run the application: python main.py
3. Result:
 <img width="724" height="536" alt="image" src="https://github.com/user-attachments/assets/b44974a6-336d-4158-97a5-ec4ed950398b" />


Developed by Group 5
