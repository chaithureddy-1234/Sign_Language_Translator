import cv2
import mediapipe as mp
import pyttsx3
import threading
import time
from collections import deque

# --- CONFIGURATION ---
HISTORY_POINTS = 15
CONFIDENCE_THRESHOLD = 10  # Must see gesture for 10 frames to speak
COOLDOWN_TIME = 2.0        # Wait 2 seconds between speaking

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Initialize TTS
engine = pyttsx3.init()
engine.setProperty('rate', 150) # Slow down speech slightly

# Global tracking variables
position_history = deque(maxlen=HISTORY_POINTS)
gesture_counter = 0
last_detected_gesture = ""
last_speech_time = 0

def speak(text):
    engine.say(text)
    engine.runAndWait()

def get_static_gesture(landmarks):
    fingers = []
    # Thumb (Checking x-coord because thumb moves horizontally)
    if landmarks[4].x < landmarks[3].x: fingers.append(1)
    else: fingers.append(0)

    # 4 Fingers
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        if landmarks[tip].y < landmarks[pip].y: fingers.append(1)
        else: fingers.append(0)

    # Dictionary Mapping
    gestures = {
        (1, 0, 0, 0, 0): "OK",
        (0, 1, 1, 0, 0): "VICTORY",
        (1, 1, 0, 0, 1): "I LOVE YOU",
        (1, 0, 0, 0, 1): "CALL ME",
        (0, 0, 0, 0, 0): "STRENGTH"
    }
    return gestures.get(tuple(fingers), None)

def detect_motion(history):
    if len(history) < HISTORY_POINTS: return None
    
    start_x, start_y = history[0]
    end_x, end_y = history[-1]
    dx, dy = end_x - start_x, end_y - start_y
    
    if dy < -0.2: return "I HAVE A QUESTION"
    if dy > 0.2:  return "THANK YOU"
    if abs(dx) > 0.2: return "HELLO"
    return None

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, img = cap.read()
    if not success: break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    current_gesture = "Scanning..."
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # 1. Track Movement
            wrist = hand_landmarks.landmark[0]
            position_history.append((wrist.x, wrist.y))
            
            # 2. Logic: Motion takes priority, then static
            motion = detect_motion(position_history)
            static = get_static_gesture(hand_landmarks.landmark)
            
            detected = motion if motion else static
            
            if detected:
                current_gesture = detected
                # Check if this is the same gesture we were just seeing
                if current_gesture == last_detected_gesture:
                    gesture_counter += 1
                else:
                    gesture_counter = 0
                
                last_detected_gesture = current_gesture

                # 3. Trigger Speech if confidence is high and cooldown is over
                current_time = time.time()
                if gesture_counter >= CONFIDENCE_THRESHOLD:
                    if (current_time - last_speech_time) > COOLDOWN_TIME:
                        threading.Thread(target=speak, args=(current_gesture,), daemon=True).start()
                        last_speech_time = current_time
                        gesture_counter = 0 # Reset after speaking
            else:
                gesture_counter = 0
    else:
        position_history.clear()
        gesture_counter = 0

    # --- ENHANCED UI ---
    # Top Bar
    cv2.rectangle(img, (0, 0), (w, 80), (45, 45, 45), -1)
    
    # Progress Bar (visualizing confidence)
    progress_w = int((gesture_counter / CONFIDENCE_THRESHOLD) * 200)
    cv2.rectangle(img, (20, 90), (220, 105), (100, 100, 100), 2) # Border
    cv2.rectangle(img, (20, 90), (20 + progress_w, 105), (0, 255, 0), -1) # Fill

    # Status Text
    status_color = (0, 255, 0) if gesture_counter > 0 else (255, 255, 255)
    cv2.putText(img, f"DETECTED: {current_gesture}", (30, 55), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)

    cv2.imshow("Sign Language Translator", img)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()