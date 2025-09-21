import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pickle

# Tentukan direktori script saat ini
current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, 'gesture_model.pkl')

# Load dataset
data_path = os.path.join(current_dir, 'gesture_dataset.csv')
data = pd.read_csv(data_path)

# Pisahkan fitur (X) dan label (y)
X = data.iloc[:, 1:].values  # Landmark tangan
y = data.iloc[:, 0].values  # Label gesture

# Periksa jumlah data
if len(X) < 2:
    raise ValueError("Dataset terlalu kecil. Tambahkan lebih banyak data untuk melatih model.")

# Bagi dataset menjadi data latih dan data uji
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Latih model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Evaluasi model
accuracy = model.score(X_test, y_test)
print(f"Akurasi model: {accuracy * 100:.2f}%")

# Simpan model ke file
with open(model_path, 'wb') as f:
    pickle.dump(model, f)
print(f"Model berhasil disimpan di {model_path}")
