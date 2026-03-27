import cv2
import pyautogui
import mediapipe as mp
import os

# (opcional) remove logs chatos
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# =========================
# CONFIG
# =========================
MODEL_PATH = "hand_landmarker.task"

CLICK_THRESHOLD = 0.04
PAUSE_THRESHOLD = 0.15

alpha = 0.2

clicked = False
paused = False

prev_x, prev_y = 0, 0
frame_timestamp = 0

# =========================
# MEDIAPIPE
# =========================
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

# =========================
# WEBCAM
# =========================
cap = cv2.VideoCapture(0)

screen_w, screen_h = pyautogui.size()

# =========================
# LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=frame
    )

    result = landmarker.detect_for_video(mp_image, frame_timestamp)
    frame_timestamp += 1

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:

            index = hand_landmarks[8]
            thumb = hand_landmarks[4]
            middle = hand_landmarks[12]

            # =========================
            # 🖱️ MOVIMENTO
            # =========================
            if not paused:
                screen_x = int(index.x * screen_w)
                screen_y = int(index.y * screen_h)

                smooth_x = int(alpha * screen_x + (1 - alpha) * prev_x)
                smooth_y = int(alpha * screen_y + (1 - alpha) * prev_y)

                prev_x, prev_y = smooth_x, smooth_y
                pyautogui.moveTo(smooth_x, smooth_y)

            # =========================
            # 🤏 CLIQUE
            # =========================
            dist_thumb_index = ((thumb.x - index.x)**2 + (thumb.y - index.y)**2) ** 0.5

            if dist_thumb_index < CLICK_THRESHOLD:
                if not clicked:
                    pyautogui.mouseDown()
                    clicked = True
            else:
                clicked = False
                pyautogui.mouseUp()
            

            # =========================
            # 🎨 VISUAL
            # =========================
            cx = int(index.x * w)
            cy = int(index.y * h)

            cv2.circle(frame, (cx, cy), 10, (0, 255, 0), -1)

    cv2.imshow("Hand Tracking PRO", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()

"""pyautogui.mousedown()"""