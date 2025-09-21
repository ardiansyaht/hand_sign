import csv
import mediapipe as mp
import cv2

# Inisialisasi MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Fungsi untuk menyimpan landmark ke CSV
def save_landmarks(label, hand_landmarks):
    with open('gesture_dataset.csv', 'a', newline='') as file:
        writer = csv.writer(file)
        row = [label]
        for landmark in hand_landmarks.landmark:
            row.extend([landmark.x, landmark.y, landmark.z])
        writer.writerow(row)
        print(f"Gesture '{label}' berhasil disimpan.")

# Membuka kamera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Kamera tidak dapat dibuka.")
    exit()

# Instruksi gesture yang dapat direkam
print("Tekan tombol:")
print("'p' untuk menyimpan gesture 'peace'")
print("'t' untuk menyimpan gesture 'thumbs up'")
print("'i' untuk menyimpan gesture 'I Love You'")
print("'o' untuk menyimpan gesture 'OK'")
print("'s' untuk menyimpan gesture 'sign penyelam'")
print("'x' untuk menyimpan gesture 'sign silang'")
print("'f' untuk menyimpan gesture 'five hand'")
print("'q' untuk keluar.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame dari kamera.")
        break

    # Proses frame dengan MediaPipe
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    # Tampilkan frame
    cv2.putText(frame, "Tekan 'p'=Peace, 't'=Thumbs Up, 'i'=I Love You, 'o'=OK, 's'=Sign Penyelam, 'x'=Sign Silang, 'f'=Five Hand, 'q'=Keluar", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    cv2.imshow('Rekam Gesture', frame)

    # Jika landmark tangan terdeteksi, proses dan tampilkan
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Deteksi input keyboard untuk label gesture
            key = cv2.waitKey(1) & 0xFF
            if key == ord('p'):  # Peace
                save_landmarks('peace', hand_landmarks)
            elif key == ord('t'):  # Thumbs Up
                save_landmarks('thumbs_up', hand_landmarks)
            elif key == ord('i'):  # I Love You
                save_landmarks('i_love_you', hand_landmarks)
            elif key == ord('o'):  # OK
                save_landmarks('ok', hand_landmarks)
            elif key == ord('s'):  # Sign Penyelam
                save_landmarks('sign_penyelam', hand_landmarks)
            elif key == ord('x'):  # Sign Silang
                save_landmarks('sign_silang', hand_landmarks)
            elif key == ord('f'):  # Five Hand
                save_landmarks('five_hand', hand_landmarks)
            elif key == ord('q'):  # Keluar
                cap.release()
                cv2.destroyAllWindows()
                exit()

    # Tetap proses input keyboard meskipun tidak ada tangan
    else:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):  # Keluar
            cap.release()
            cv2.destroyAllWindows()
            exit()

cap.release()
cv2.destroyAllWindows()
