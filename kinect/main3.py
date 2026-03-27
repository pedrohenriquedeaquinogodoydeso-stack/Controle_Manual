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
                # área ativa menor (mais controle)
                margin = 0.2

                x = (index.x - margin) / (1 - 2 * margin)
                y = (index.y - margin) / (1 - 2 * margin)

                x = max(0, min(1, x))
                y = max(0, min(1, y))

                screen_x = int(x * screen_w)
                screen_y = int(y * screen_h)

                # suavização melhor (lerp)
                smooth_x = prev_x + (screen_x - prev_x) * 0.3
                smooth_y = prev_y + (screen_y - prev_y) * 0.3

                pyautogui.moveTo(int(smooth_x), int(smooth_y))
                prev_x, prev_y = smooth_x, smooth_y
                

            # =========================
            # 🤏 CLIQUE
            # =========================
            dist_thumb_index = ((thumb.x - index.x)**2 + (thumb.y - index.y)**2) ** 0.5

            if dist_thumb_index < 0.05:
                if not clicked:
                    pyautogui.click()
                    clicked = True
            else:
                clicked = False
            
            # =========================
            # ✊ PAUSA
            # =========================
            dist_index_middle = ((index.x - middle.x)**2 + (index.y - middle.y)**2) ** 0.5

            if dist_index_middle < PAUSE_THRESHOLD:
                
                paused = True
            else:
                
                paused = False
            # =========================
            # ✊ CLOCK DIREITO
            # =========================
            dist_thumb_middle = ((thumb.x - middle.x)**2 + (thumb.y - middle.y)**2) ** 0.5

            if dist_thumb_middle < 0.05:
                pyautogui.rightClick()
            # =========================
            # ✊ SCROLL (sobe)
            # =========================
            if dist_index_middle < 0.05:
                pyautogui.scroll(50)  # sobe

            '''if dist_index_middle < 0.05:
                pyautogui.scroll(-50)  # desce'''
            

            
            # =========================
            # 🎨 VISUAL
            # =========================
            cx = int(index.x * w)
            cy = int(index.y * h)
            tx = int(thumb.x * w)
            ty = int(thumb.y * h)
            mx = int(middle.x * w)
            my = int(middle.y * h)
            cv2.circle(frame, (mx, my), 10, (0, 0, 255), -1)
            cv2.circle(frame, (tx, ty), 10, (255, 0), -1)
            cv2.circle(frame, (cx, cy), 10, (0, 255, 0), -1)

    cv2.imshow("Hand Tracking PRO", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()