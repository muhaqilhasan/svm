import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder

base_dir = 'tugas7'

if not os.path.exists(base_dir):
    os.makedirs(base_dir)

input_path = os.path.join(base_dir, 'data.csv')
output_txt = os.path.join(base_dir, 'hasil_analisis.txt')
output_img = os.path.join(base_dir, 'svm_visualization.png')

print("Memuat data...")
try:
    df = pd.read_csv(input_path)
except FileNotFoundError:
    print(f"[ERROR] File tidak ditemukan di: {input_path}")
    print("Pastikan file 'data.csv' sudah ada di dalam folder 'tugas7'.")
    exit()

df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

total_data = len(df)
print(f"Total data ditemukan: {total_data} baris")

X = df.drop(columns=['id', 'diagnosis'])
y = df['diagnosis']

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=560, random_state=0)

print(f"Data Training: {len(X_train)}")
print(f"Data Testing : {len(X_test)}")


print("Melatih model SVM...")

svc = LinearSVC(random_state=0, max_iter=10000)
svc.fit(X_train, y_train)


y_pred = svc.predict(X_test)


tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
total_pred = tn + fp + fn + tp
accuracy = (tn + tp) / total_pred if total_pred > 0 else 0

output_content = [
    "=== HASIL ANALISIS SVM ===",
    f"Total Data Asli : {total_data}",
    f"Data Training   : {len(X_train)}",
    f"Data Testing    : {len(X_test)}",
    "",
    f"Akurasi Model   : {accuracy:.4f} ({accuracy*100:.2f}%)",
    "",
    "--- Confusion Matrix ---",
    f"True Negative (TN) : {tn}",
    f"False Positive (FP): {fp}",
    f"False Negative (FN): {fn}",
    f"True Positive (TP) : {tp}",
    "",
    "--- Prediksi Data Test ---",
    str(list(y_pred))
]

with open(output_txt, 'w') as f:
    f.write('\n'.join(output_content))
print(f"[SUKSES] Hasil teks disimpan ke: {output_txt}")

print("Membuat grafik visualisasi...")
X_vis = df[['radius_mean', 'texture_mean']].values
le = LabelEncoder()
y_encoded = le.fit_transform(df['diagnosis'])

X_vis_train, X_vis_test, y_vis_train, y_vis_test = train_test_split(
    X_vis, y_encoded, train_size=560, random_state=0
)

svc_vis = LinearSVC(random_state=0, max_iter=10000)
svc_vis.fit(X_vis_train, y_vis_train)

x_min, x_max = X_vis[:, 0].min() - 1, X_vis[:, 0].max() + 1
y_min, y_max = X_vis[:, 1].min() - 1, X_vis[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05),
                     np.arange(y_min, y_max, 0.05))

Z = svc_vis.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)


plt.figure(figsize=(10, 6))
plt.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.3)
scatter = plt.scatter(X_vis[:, 0], X_vis[:, 1], c=y_encoded, cmap=plt.cm.coolwarm, edgecolors='k', s=20)
plt.xlabel('Radius Mean')
plt.ylabel('Texture Mean')
plt.title(f'Visualisasi SVM (Training Data: {len(X_train)})')
plt.legend(handles=scatter.legend_elements()[0], labels=['Benign (Jinak)', 'Malignant (Ganas)'])

plt.savefig(output_img)
print(f"[SUKSES] Grafik disimpan ke: {output_img}")
