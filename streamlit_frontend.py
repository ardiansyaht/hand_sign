import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pickle

# Inisialisasi MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# Muat model machine learning
with open('gesture_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Fungsi untuk menampilkan teks dengan latar belakang hitam
def draw_text_with_background(frame, text, position, font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=1, font_color=(0, 255, 0), bg_color=(0, 0, 0), thickness=2):
    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = position
    cv2.rectangle(frame, (x, y - text_height - 5), (x + text_width, y + 5), bg_color, -1)  # Kotak hitam
    cv2.putText(frame, text, position, font, font_scale, font_color, thickness)

# Fungsi untuk deteksi gesture menggunakan model
def detect_gesture(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    gesture_label = "Tidak ada tangan"

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Ekstrak fitur dari landmark tangan
            landmark_positions = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()
            landmark_positions = landmark_positions.reshape(1, -1)  # Ubah bentuk menjadi 2D

            # Prediksi gesture dengan model
            gesture_label = model.predict(landmark_positions)[0]  # Ambil hasil prediksi pertama

    # Tampilkan teks gesture di atas frame dengan latar belakang hitam
    draw_text_with_background(frame, f'Gesture: {gesture_label}', (10, 50))

    return frame

# Streamlit front-end
st.title("Hand Gesture Detection")
st.write("Penerapan algoritma Random forest untuk deteksi gesture tangan menggunakan MediaPipe.")

# Input dari webcam
run = st.checkbox("Mulai Kamera")
FRAME_WINDOW = st.image([])
camera = cv2.VideoCapture(0)

if run:
    while True:
        ret, frame = camera.read()
        if not ret:
            st.write("Kamera tidak tersedia.")
            break

        # Deteksi gesture dan tampilkan teks di frame
        frame = detect_gesture(frame)

        # Tampilkan hasil di Streamlit
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        FRAME_WINDOW.image(frame, channels="RGB")
else:
    camera.release()
    st.write("Kamera dimatikan.")
