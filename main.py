import sys

import cv2
import numpy as np
import joblib
import mediapipe as mp

from absl import logging
logging.set_verbosity(logging.ERROR)
logging.set_stderrthreshold(logging.ERROR)


# Lấy ra mô hình
MODEL_PATH = "models/yoga_logreg_5class.pkl"
SCALER_PATH = "models/yoga_scaler_5class.pkl"

CLASS_NAMES = ["Downdog", "Goddess", "Plank", "Tree", "Warrior2"] # gắn nhãn

#hàm giải quyết rút xương vã vẽ lên khung xương
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# hàm chuẩn hóa tọa độ khung xương ( đưa gốc tọa đồ về tâm hông)
def landmarks_to_features(landmarks):
    """Chuyển 33 landmark -> vector feature 66 chiều đã chuẩn hoá."""
    pts = np.array([[p.x, p.y] for p in landmarks], dtype=np.float32)  # (33, 2)

    # Tâm hông
    l_hip, r_hip = pts[23], pts[24]
    center = (l_hip + r_hip) / 2.0

    # Scale theo khoảng cách vai (fallback sang hông nếu cần)
    l_sh, r_sh = pts[11], pts[12]
    scale = np.linalg.norm(l_sh - r_sh)
    if scale < 1e-6:
        scale = np.linalg.norm(l_hip - r_hip)
    if scale < 1e-6:
        return None

    pts_norm = (pts - center) / scale
    return pts_norm.flatten()  # (66,)


def load_model_and_scaler():
    #Dùng mô hình đã tranning
    clf = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return clf, scaler


def run_webcam(cam_index: int = 0):
    
    clf, scaler = load_model_and_scaler()

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"Không mở được camera {cam_index}")
        return

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:

        print("Đang mở webcam... Nhấn 'q' hoặc ESC để thoát.")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Không đọc được frame từ camera.")
                break

            
            frame = cv2.flip(frame, 1)

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image_rgb)

            label_text = "No pose"

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2),
                )

                feats = landmarks_to_features(results.pose_landmarks.landmark)
                if feats is not None:
                    X_scaled = scaler.transform(feats.reshape(1, -1))
                    pred_label = int(clf.predict(X_scaled)[0])
                    label_text = CLASS_NAMES[pred_label]

            # Vẽ nhãn lên góc trên trái
            cv2.putText(
                frame,
                label_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                lineType=cv2.LINE_AA,
            )

            cv2.imshow("Yoga Pose - Webcam", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    idx = int(sys.argv[1]) if len(sys.argv) >= 2 else 0
    run_webcam(idx)
