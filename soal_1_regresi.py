import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")

# --- 1. Load Data & Cleaning ---
print("=== SOAL 1: REGRESI (REVISI LENGKAP) ===")
print("Memuat dataset...")
try:
    df = pd.read_csv('Womens_Shoe_Prices.csv')
except FileNotFoundError:
    # Fallback untuk testing jika file tidak ada di direktori yang sama
    print("Error: File 'Womens_Shoe_Prices.csv' tidak ditemukan.")
    exit()

# Membersihkan kolom yang tidak informatif [cite: 13]
uninformative_cols = ['id', 'upc', 'ean', 'asins', 'keys', 'manufacturer', 'imageURLs', 'sourceURLs']
df = df.drop(columns=[c for c in uninformative_cols if c in df.columns], errors='ignore')

# Target cleaning
target_col = 'prices.amountMin'
df[target_col] = pd.to_numeric(df[target_col], errors='coerce') 
df = df.dropna(subset=[target_col])

# Feature Engineering: Panjang Teks [cite: 20]
text_cols = ['descriptions', 'features', 'name']
df['text_length'] = 0
for col in text_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).fillna("")
        df['text_length'] += df[col].apply(len)

# Encoding Kategorikal [cite: 19]
categorical_cols = df.select_dtypes(exclude=[np.number]).columns
le = LabelEncoder()
for col in categorical_cols:
    df[col] = df[col].astype(str)
    df[col] = le.fit_transform(df[col])

# Handle missing values
df = df.fillna(0)

# --- 2. EDA: Korelasi (PENTING: Diminta di Soal 1b) ---
print("\n--- Analisis Korelasi (Soal 1b) ---")
# Menghitung korelasi terhadap target
correlations = df.corr()[target_col].sort_values(ascending=False)
print("5 Fitur dengan Korelasi Tertinggi (Positif/Negatif):")
# Mengambil top 6 (karena index 0 adalah target itu sendiri)
print(correlations.head(6))
print("\nCatat hasil di atas untuk jawaban tertulis Anda.")

# --- 3. Splitting Data ---
X = df.drop(target_col, axis=1)
y = df[target_col]

# Safety Net Imputer
if X.isna().sum().sum() > 0:
    imputer = SimpleImputer(strategy='constant', fill_value=0)
    X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 4. Modelling: Linear Regression (Diminta di Soal 1e) ---
print("\n--- Melatih Model 1: Linear Regression ---")
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
r2_lr = r2_score(y_test, y_pred_lr)
print(f"Linear Regression -> RMSE: {rmse_lr:.2f} | R2 Score: {r2_lr:.4f}")

# --- 5. Modelling: Random Forest (Diminta di Soal 1e) ---
print("\n--- Melatih Model 2: Random Forest Regressor ---")
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)
print(f"Random Forest     -> RMSE: {rmse_rf:.2f} | R2 Score: {r2_rf:.4f}")

# Kesimpulan Otomatis
best_model = "Random Forest" if r2_rf > r2_lr else "Linear Regression"
print(f"\nKesimpulan Sementara: Model terbaik berdasarkan R2 adalah {best_model}")

# --- 6. Visualisasi ---
print("\nMenampilkan Grafik...")
plt.figure(figsize=(14, 6))

# Plot Feature Importance (Hanya untuk Random Forest)
plt.subplot(1, 2, 1)
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1][:10]
sns.barplot(x=importances[indices], y=X.columns[indices], palette="viridis")
plt.title('Top 10 Fitur Paling Berpengaruh (RF)')
plt.xlabel('Nilai Importance')

# Plot Actual vs Predicted (Random Forest)
plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred_rf, alpha=0.5, color='blue', label='Prediksi RF')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Fit')
plt.xlabel('Harga Asli')
plt.ylabel('Prediksi')
plt.title(f'Actual vs Predicted (RF) - R2: {r2_rf:.2f}')
plt.legend()

plt.tight_layout()
plt.show()
print("Selesai.")