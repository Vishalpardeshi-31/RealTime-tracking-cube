import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ursina import *
import numpy as np
from mediapipe import Image, ImageFormat

app = Ursina()
window.color = color.black

cube = Entity(model='cube', color=color.azure, scale=2)
camera.position = (0, 0, -8)

# MediaPipe - Using new 0.10+ API
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam not detected")
    exit()

previous_x = 0
previous_y = 0

def update():
    global previous_x, previous_y

    if not cap.isOpened():
        return

    ret, frame = cap.read()
    if not ret:
        return

    try:
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Convert frame to RGB and create MediaPipe Image
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=frame_rgb)
        
        # Detect hands
        results = detector.detect(mp_image)

        if results.hand_landmarks and len(results.hand_landmarks) > 0:
            hand_landmarks = results.hand_landmarks[0]
            index_tip = hand_landmarks[8]

            current_x = index_tip.x
            current_y = index_tip.y

            delta_x = current_x - previous_x
            delta_y = current_y - previous_y

            cube.rotation_y += delta_x * 500
            cube.rotation_x -= delta_y * 500

            previous_x = current_x
            previous_y = current_y
            
            # Draw hand landmarks on the frame for visualization
            h, w, _ = frame.shape
            for landmark in hand_landmarks:
                x, y = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
            
            # Highlight index tip (used for tracking) in red
            ix, iy = int(index_tip.x * w), int(index_tip.y * h)
            cv2.circle(frame, (ix, iy), 10, (0, 0, 255), -1)

        # Show webcam frame in separate window
        cv2.imshow('Webcam - Hand Tracking', frame)
        cv2.waitKey(1)

    except Exception as e:
        print("Error:", e)

app.run()

cap.release()
cv2.destroyAllWindows()
