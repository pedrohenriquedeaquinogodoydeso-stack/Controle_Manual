import cv2
import pyautogui
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# === CONFIG ===
MODEL_PATH = "hand_landmarker.task"

# Inicializa detector
BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

landmarker = HandLandmarker.create_from_options(options)

# Webcam
cap = cv2.VideoCapture(0)

screen_w, screen_h = pyautogui.size()

prev_x, prev_y = 0, 0
alpha = 0.2  # suavização

frame_timestamp = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Converter para formato do MediaPipe
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=frame
    )

    # Inferência
    result = landmarker.detect_for_video(mp_image, frame_timestamp)
    frame_timestamp += 1

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:

            # Landmark 8 = ponta do indicador
            index_finger = hand_landmarks[8]

            cx = int(index_finger.x * w)
            cy = int(index_finger.y * h)

            # Mapear para tela
            screen_x = int(index_finger.x * screen_w)
            screen_y = int(index_finger.y * screen_h)

            # Suavização
            smooth_x = int(alpha * screen_x + (1 - alpha) * prev_x)
            smooth_y = int(alpha * screen_y + (1 - alpha) * prev_y)

            prev_x, prev_y = smooth_x, smooth_y

            pyautogui.moveTo(smooth_x, smooth_y)

            # Visual
            cv2.circle(frame, (cx, cy), 10, (0, 255, 0), -1)

    cv2.imshow("Hand Tracking (Tasks API)", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()