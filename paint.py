import cv2
import mediapipe as mp
import numpy as np

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# camera setup
cap = cv2.VideoCapture(0)

# canvas
canvas = np.zeros((480, 640, 3), dtype=np.uint8)

# index finger
INDEX_TIP = 8

prev_x, prev_y = None, None

while True:
    success, frame = cap.read()
    if not success:
        break
    
     # mirror image
    frame = cv2.flip(frame, 1) 
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark
            h, w, _ = frame.shape
            x = int(lm[INDEX_TIP].x * w)
            y = int(lm[INDEX_TIP].y * h)

            if prev_x is not None and prev_y is not None:
                cv2.line(canvas, (prev_x, prev_y), (x, y), (255, 0, 255), 5)

            prev_x, prev_y = x, y

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    else:
        prev_x, prev_y = None, None

    combined = cv2.add(frame, canvas)
    cv2.imshow("Air Drawing", combined)

    if cv2.waitKey(1) & 0xFF == 27:  
        break

cap.release()
cv2.destroyAllWindows()
