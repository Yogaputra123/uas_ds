import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, f1_score

# --- 1. Load Data ---
print("=== SOAL 2: KLASIFIKASI (REVISI LENGKAP) ===")
try:
    df = pd.read_csv('academic_success.csv')
except FileNotFoundError:
    print("Error: File 'academic_success.csv' tidak ditemukan.")
    exit()

# Tentukan Target (biasanya kolom terakhir 'Target')
if 'stroke' in df.columns:
    target_col = 'stroke'
elif 'Target' in df.columns:
    target_col = 'Target'
else:
    target_col = df.columns[-1]

X = df.drop(target_col, axis=1)
y = df[target_col]

# Encoding Label Target
le_target = LabelEncoder()
y = le_target.fit_transform(y)
target_names = [str(c) for c in le_target.classes_]

# Encoding Fitur Kategorikal
categorical_cols = X.select_dtypes(include=['object']).columns
for col in categorical_cols:
    X[col] = X[col].astype(str)
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])

# Handle missing values
X = X.fillna(X.median())

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 2. Standardisasi (PENTING untuk Logistic Regression - Poin 2c) ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 3. Model 1: Logistic Regression (Diminta di Soal 2b) ---
print("\n--- Melatih Model 1: Logistic Regression ---")
# Tuning sederhana parameter C (Poin 2c)
params_lr = {'C': [0.1, 1, 10]} 
grid_lr = GridSearchCV(LogisticRegression(max_iter=1000, random_state=42), params_lr, cv=3)
grid_lr.fit(X_train_scaled, y_train)

best_lr = grid_lr.best_estimator_
y_pred_lr = best_lr.predict(X_test_scaled)
print(f"Best Param Logistic Regression: {grid_lr.best_params_}")
print("Classification Report (Logistic Regression):")
print(classification_report(y_test, y_pred_lr, target_names=target_names, zero_division=0))

# --- 4. Model 2: Random Forest (Diminta di Soal 2b) ---
print("\n--- Melatih Model 2: Random Forest Classifier ---")
# Tuning sederhana n_estimators dan max_depth (Poin 2c)
params_rf = {'n_estimators': [50, 100], 'max_depth': [10, 20]}
grid_rf = GridSearchCV(RandomForestClassifier(random_state=42, class_weight='balanced'), params_rf, cv=3)
grid_rf.fit(X_train, y_train) # RF tidak wajib pakai data scaled, tapi boleh saja

best_rf = grid_rf.best_estimator_
y_pred_rf = best_rf.predict(X_test)
print(f"Best Param Random Forest: {grid_rf.best_params_}")
print("Classification Report (Random Forest):")
print(classification_report(y_test, y_pred_rf, target_names=target_names, zero_division=0))

# --- 5. Perbandingan Singkat ---
f1_lr = f1_score(y_test, y_pred_lr, average='macro')
f1_rf = f1_score(y_test, y_pred_rf, average='macro')
print(f"\nPerbandingan Macro F1-Score:")
print(f"Logistic Regression: {f1_lr:.4f}")
print(f"Random Forest      : {f1_rf:.4f}")

# --- 6. Visualisasi ---
print("\nMenampilkan Grafik...")
plt.figure(figsize=(14, 6))

# Confusion Matrix Heatmap (Random Forest - Model yang biasanya lebih kompleks)
plt.subplot(1, 2, 1)
cm = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.title('Confusion Matrix (Random Forest)')
plt.xlabel('Prediksi')
plt.ylabel('Aktual')

# Feature Importance Plot (Random Forest - Poin 2e)
plt.subplot(1, 2, 2)
importances = best_rf.feature_importances_
indices = np.argsort(importances)[::-1][:10] # Top 10
sns.barplot(x=importances[indices], y=X.columns[indices], palette="magma")
plt.title('Top 10 Fitur Paling Penting (RF)')
plt.xlabel('Nilai Importance')

plt.tight_layout()
plt.show()
print("Selesai.")




