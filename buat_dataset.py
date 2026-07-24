import pandas as pd
import numpy as np

# --- 1. Buat Dummy Dataset Soal 1 (Womens Shoe Prices) ---
print("Membuat dataset sepatu...")
n_rows = 500
df1 = pd.DataFrame({
    'id': range(n_rows),
    'brand': np.random.choice(['Nike', 'Adidas', 'Puma', 'Gucci', 'Zara'], n_rows),
    'categories': np.random.choice(['Heels', 'Sneakers', 'Sandals', 'Boots'], n_rows),
    'prices.amountMin': np.random.uniform(20, 500, n_rows), # Harga acak
    'descriptions': ['Sepatu bagus nyaman dipakai'] * n_rows
})
df1.to_csv('Womens_Shoe_Prices.csv', index=False)
print("-> File 'Womens_Shoe_Prices.csv' berhasil dibuat.")

# --- 2. Buat Dummy Dataset Soal 2 (Academic Success) ---
print("Membuat dataset akademik...")
df2 = pd.DataFrame({
    'Marital status': np.random.choice([1, 2], n_rows),
    'Application mode': np.random.choice([1, 8, 12], n_rows),
    'Application order': np.random.randint(0, 9, n_rows),
    'Course': np.random.randint(1, 15, n_rows),
    'Daytime/evening attendance': np.random.choice([0, 1], n_rows),
    'Previous qualification': np.random.randint(1, 6, n_rows),
    'Nacionality': np.random.choice([1, 2], n_rows),
    'Mother\'s qualification': np.random.randint(1, 30, n_rows),
    'Father\'s qualification': np.random.randint(1, 30, n_rows),
    'Mother\'s occupation': np.random.randint(1, 10, n_rows),
    'Father\'s occupation': np.random.randint(1, 10, n_rows),
    'Displaced': np.random.choice([0, 1], n_rows),
    'Educational special needs': np.random.choice([0, 1], n_rows),
    'Debtor': np.random.choice([0, 1], n_rows),
    'Tuition fees up to date': np.random.choice([0, 1], n_rows),
    'Gender': np.random.choice([0, 1], n_rows),
    'Scholarship holder': np.random.choice([0, 1], n_rows),
    'Age at enrollment': np.random.randint(18, 50, n_rows),
    'Curricular units 1st sem (credited)': np.random.randint(0, 10, n_rows),
    'Curricular units 1st sem (enrolled)': np.random.randint(0, 10, n_rows),
    'Curricular units 1st sem (evaluations)': np.random.randint(0, 10, n_rows),
    'Curricular units 1st sem (approved)': np.random.randint(0, 10, n_rows),
    'Curricular units 1st sem (grade)': np.random.uniform(10, 20, n_rows),
    'Target': np.random.choice(['Graduate', 'Dropout', 'Enrolled'], n_rows)
})
df2.to_csv('academic_success.csv', index=False)
print("-> File 'academic_success.csv' berhasil dibuat.")

# --- 3. Buat Dummy Dataset Soal 3 (Credit Card) ---
print("Membuat dataset kartu kredit...")
df3 = pd.DataFrame({
    'CUST_ID': range(n_rows),
    'BALANCE': np.random.uniform(0, 10000, n_rows),
    'BALANCE_FREQUENCY': np.random.uniform(0, 1, n_rows),
    'PURCHASES': np.random.uniform(0, 5000, n_rows),
    'ONEOFF_PURCHASES': np.random.uniform(0, 3000, n_rows),
    'INSTALLMENTS_PURCHASES': np.random.uniform(0, 2000, n_rows),
    'CASH_ADVANCE': np.random.uniform(0, 4000, n_rows),
    'PURCHASES_FREQUENCY': np.random.uniform(0, 1, n_rows),
    'ONEOFF_PURCHASES_FREQUENCY': np.random.uniform(0, 1, n_rows),
    'PURCHASES_INSTALLMENTS_FREQUENCY': np.random.uniform(0, 1, n_rows),
    'CASH_ADVANCE_FREQUENCY': np.random.uniform(0, 1, n_rows),
    'CASH_ADVANCE_TRX': np.random.randint(0, 20, n_rows),
    'PURCHASES_TRX': np.random.randint(0, 50, n_rows),
    'CREDIT_LIMIT': np.random.uniform(1000, 15000, n_rows),
    'PAYMENTS': np.random.uniform(0, 10000, n_rows),
    'MINIMUM_PAYMENTS': np.random.uniform(0, 5000, n_rows),
    'PRC_FULL_PAYMENT': np.random.uniform(0, 1, n_rows),
    'TENURE': np.random.choice([6, 12], n_rows)
})
df3.to_csv('credit_card.csv', index=False)
print("-> File 'credit_card.csv' berhasil dibuat.")
print("\nSELESAI. Sekarang Anda bisa menjalankan kode solusi soal 1, 2, dan 3.")