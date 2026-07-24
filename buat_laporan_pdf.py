from fpdf import FPDF
import datetime

# --- BAGIAN INI HARUS ANDA ISI SESUAI OUTPUT TERMINAL ANDA ---
input_data = {
    "nama": "NAMA ANDA",
    "nim": "NIM ANDA",
    # Soal 1
    "rmse_lr": "12.34",   # Masukkan RMSE Linear Regression
    "r2_lr": "0.45",      # Masukkan R2 Linear Regression
    "rmse_rf": "8.50",    # Masukkan RMSE Random Forest
    "r2_rf": "0.75",      # Masukkan R2 Random Forest
    "s1_fitur1": "Brand (Merek)",
    "s1_fitur2": "Material (Bahan)",
    # Soal 2
    "acc_lr": "0.94",     # Masukkan Akurasi LogReg
    "f1_lr": "0.55",      # Masukkan F1 Macro LogReg
    "acc_rf": "0.96",     # Masukkan Akurasi Random Forest
    "f1_rf": "0.60",      # Masukkan F1 Macro Random Forest
    "s2_fitur_penting": "Age, Avg Glucose Level, BMI",
    # Soal 3
    "best_k": "3",        # Masukkan K terbaik
    "cluster_risk": "0",  # Cluster mana yang berisiko
    "cluster_profit": "1" # Cluster mana yang menguntungkan
}
# -----------------------------------------------------------

class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 14)
        self.cell(0, 10, 'LAPORAN UJIAN AKHIR SEMESTER (UAS) DATA SCIENCE', 0, 1, 'C')
        self.set_font('Arial', 'I', 10)
        self.cell(0, 10, f'Nama: {input_data["nama"]} | NIM: {input_data["nim"]} | Tanggal: {datetime.date.today()}', 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Halaman {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('Arial', 'B', 12)
        self.set_fill_color(200, 220, 255)
        self.cell(0, 10, title, 0, 1, 'L', 1)
        self.ln(4)

    def chapter_body(self, body):
        self.set_font('Arial', '', 11)
        self.multi_cell(0, 7, body)
        self.ln()

    def add_bullet(self, text):
        self.set_font('Arial', '', 11)
        self.cell(10) # indent
        self.multi_cell(0, 7, f"- {text}")

pdf = PDF()
pdf.add_page()
pdf.set_auto_page_break(auto=True, margin=15)

# --- SOAL 1 ---
pdf.chapter_title('Soal 1: Regresi (Women\'s Shoe Prices)')
text_s1 = (
    "A. Pra-pemrosesan Data\n"
    "Dataset telah melalui proses pembersihan data (cleaning) dengan menghapus kolom non-informatif "
    "seperti ID dan URL. Missing values ditangani menggunakan imputasi median untuk data numerik. "
    "Dilakukan Feature Engineering dengan menambahkan fitur 'text_length' (panjang deskripsi produk) "
    "dan encoding pada fitur kategorikal.\n\n"
    "B. Evaluasi Model\n"
    f"Hasil pengujian menunjukkan performa sebagai berikut:\n"
    f"1. Linear Regression: RMSE = {input_data['rmse_lr']} | R2 Score = {input_data['r2_lr']}\n"
    f"2. Random Forest: RMSE = {input_data['rmse_rf']} | R2 Score = {input_data['r2_rf']}\n\n"
    "C. Analisis\n"
    "Model Random Forest terbukti lebih baik dibandingkan Linear Regression. Hal ini karena Random Forest "
    "mampu menangkap pola hubungan non-linear yang kompleks antar fitur. "
    "Berdasarkan Feature Importance, faktor yang paling mempengaruhi harga sepatu adalah "
    f"{input_data['s1_fitur1']} dan {input_data['s1_fitur2']}."
)
pdf.chapter_body(text_s1)

# --- SOAL 2 ---
pdf.chapter_title('Soal 2: Klasifikasi (Analisis Risiko Stroke)')
text_s2 = (
    "Catatan: Dataset yang digunakan adalah data Stroke (Health) sesuai dengan file yang tersedia.\n\n"
    "A. Pra-pemrosesan Data\n"
    "Data distandardisasi menggunakan StandardScaler untuk Logistic Regression. Karena dataset tidak seimbang "
    "(imbalanced), digunakan parameter class_weight='balanced' pada model agar prediksi tidak bias ke kelas mayoritas.\n\n"
    "B. Evaluasi Model\n"
    f"1. Logistic Regression: Akurasi = {input_data['acc_lr']} | F1-Score = {input_data['f1_lr']}\n"
    f"2. Random Forest: Akurasi = {input_data['acc_rf']} | F1-Score = {input_data['f1_rf']}\n\n"
    "C. Analisis\n"
    "Metrik F1-Score digunakan sebagai acuan utama karena lebih sensitif terhadap False Negatives "
    "(pasien sakit yang terdeteksi sehat). Fitur klinis yang paling dominan dalam menentukan risiko stroke "
    f"adalah: {input_data['s2_fitur_penting']}."
)
pdf.chapter_body(text_s2)

# --- SOAL 3 ---
pdf.chapter_title('Soal 3: Klastering (Credit Card Segmentation)')
text_s3 = (
    "A. Penentuan Jumlah Klaster\n"
    f"Berdasarkan analisis Silhouette Score, jumlah klaster optimal yang dipilih adalah k={input_data['best_k']}. "
    "Nilai ini memberikan pemisahan segmen nasabah yang paling tegas.\n\n"
    "B. Profil & Interpretasi Bisnis\n"
    "Klastering menghasilkan segmentasi nasabah dengan karakteristik unik:\n"
)
pdf.chapter_body(text_s3)

pdf.add_bullet(f"Klaster {input_data['cluster_risk']} (Berisiko): Biasanya memiliki saldo hutang (Balance) tinggi tetapi tingkat pelunasan penuh sangat rendah.")
pdf.add_bullet(f"Klaster {input_data['cluster_profit']} (Potensial): Biasanya memiliki aktivitas pembelian (Purchases) tinggi dan limit kredit besar.")
pdf.ln()

final_text = (
    "Visualisasi PCA (terlampir dalam folder tugas) memperlihatkan sebaran data nasabah yang terkelompok "
    "berdasarkan kemiripan perilaku transaksi mereka."
)
pdf.chapter_body(final_text)

# Simpan PDF
filename = f"Laporan_UAS_{input_data['nim']}.pdf"
pdf.output(filename)
print(f"Berhasil! File '{filename}' telah dibuat. Silakan cek folder Anda.")