import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

# --- 1. Load & Preprocessing (Poin 3a) ---
print("=== SOAL 3: KLASTERING ===")
try:
    df = pd.read_csv('credit_card.csv')
except FileNotFoundError:
    print("Error: File 'credit_card.csv' tidak ditemukan.")
    exit()

# Buang Customer ID (Poin 3a)
if 'CUST_ID' in df.columns:
    df_clean = df.drop('CUST_ID', axis=1)
else:
    df_clean = df.copy()

# Imputasi & Scaling
imputer = SimpleImputer(strategy='median')
df_imputed = imputer.fit_transform(df_clean)

scaler = StandardScaler()
df_scaled = scaler.fit_transform(df_imputed)

# --- 2. Mencari K Terbaik (Poin 3b) ---
print("\nMencari K terbaik (Silhouette Score)...")
silhouette_scores = []
K_range = range(2, 7) # K=2 sampai 6

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(df_scaled)
    score = silhouette_score(df_scaled, labels)
    silhouette_scores.append(score)
    print(f"k={k}, Silhouette Score={score:.4f}")

best_k = K_range[np.argmax(silhouette_scores)]
print(f"K terbaik dipilih: {best_k}")

# --- 3. Klastering Final & Profiling (Poin 3c) ---
final_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
clusters = final_kmeans.fit_predict(df_scaled)

# Tambahkan label ke dataframe asli untuk interpretasi
df['Cluster'] = clusters

print(f"\n=== Profil Cluster (Rata-rata Fitur Utama) ===")
# Menampilkan 5 fitur utama sesuai instruksi
main_features = ['BALANCE', 'PURCHASES', 'PAYMENTS', 'CREDIT_LIMIT', 'PRC_FULL_PAYMENT']
# Pastikan kolom ada sebelum group by
cols_to_show = [c for c in main_features if c in df.columns] + ['Cluster']
print(df[cols_to_show].groupby('Cluster').mean())

# --- 4. Visualisasi dengan PCA (Poin 3d) ---
print("\nMembuat Visualisasi PCA...")
pca = PCA(n_components=2)
principal_components = pca.fit_transform(df_scaled)

plt.figure(figsize=(10, 6))
# Scatter plot dengan warna berbeda tiap cluster
scatter = plt.scatter(principal_components[:, 0], principal_components[:, 1], 
                      c=clusters, cmap='viridis', alpha=0.6)
plt.title(f'Visualisasi Klastering Credit Card (PCA 2 Dimensi) - K={best_k}')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.colorbar(scatter, label='Cluster')
plt.grid(True)

# Simpan plot ke file (opsional, agar bisa dilihat)
plt.savefig('hasil_klastering_pca.png')
print("Grafik visualisasi disimpan sebagai 'hasil_klastering_pca.png'.")
plt.show()

print("\n--- Interpretasi Singkat (Poin 3e) ---")
print("Lihat output 'Profil Cluster' di atas.")
print("- Cluster dengan 'BALANCE' tinggi & 'PAYMENTS' rendah = Berisiko.")
print("- Cluster dengan 'PURCHASES' tinggi & 'CREDIT_LIMIT' tinggi = Menguntungkan (Potensial).")