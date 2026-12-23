# Tugas P10B — Fraud Detection Menggunakan MLP dari Nol (Python)

- **Nama: Raihan Muhammad Faqih**
- **NIM:251552010051**
- **Mata Kuliah: Machine Learning — Pertemuan 10 (Bagian B)**

---

## 1. Konfigurasi Model (Lembar Parameter NIM)

| Parameter | Nilai |
| :--- | :--- |
| Arsitektur Jaringan | `19 -> 32 -> 1` (1 hidden layer, 32 neuron) |
| Total Parameter | 673 (`(19*32 + 32) + (32*1 + 1)`) |
| Aktivasi Hidden Layer | `tanh` |
| Aktivasi Output | `sigmoid` |
| Loss Function | Weighted Binary Cross-Entropy (`w_neg = 0.5276`, `w_pos = 9.5628`) |
| Learning Rate ($\eta$) | `0.01` |
| Momentum ($\beta$) | `0.95` (pembanding: `0.0`) |
| Optimizer | Mini-batch SGD dengan momentum |
| Mini-batch Size | `64` |
| Maksimal Epoch | `100` (early stopping `patience = 10` pada validation loss) |
| Split Data | Stratified 70% latih / 15% validasi / 15% uji (`seed = 42`) |

---

## 2. Praproses & Validasi Kode

1. Kolom `transaction_id` dibuang karena hanya berupa pengenal unik.
2. Transformasi `log(1 + x)` diterapkan pada `amount_idr` untuk meredam kemiringan (*skewness*) data.
3. Kolom kategorikal (`merchant_category` dan `channel`) diubah menggunakan *one-hot encoding*.
4. Pembagian data dilakukan secara *stratified* 70/15/15 dengan `seed = 42`.
5. `StandardScaler` di-*fit* **hanya pada data latih** dan hanya untuk 7 fitur numerik (kolom biner `0/1` dibiarkan tetap).
6. Ketidakseimbangan kelas (~5,23% *fraud*) ditangani dengan **class weight seimbang** pada fungsi *loss* (bukan *oversampling*), sehingga ukuran data latih tetap 7.000 baris.
7. Ambang keputusan (*threshold*) dipilih pada **data validasi** dengan memaksimalkan F1-score, bukan pada data uji.
8. **Gradient checking numerik** pada jaringan kecil menghasilkan selisih relatif **`[SALIN dari gradient_check_rel_error di hasil/metrik.json]`** (jauh di bawah batas $10^{-5}$).

*(Seluruh forward pass, backpropagation, dan pembaruan SGD dengan momentum ditulis sendiri menggunakan NumPy tanpa PyTorch, TensorFlow/Keras, JAX, atau `sklearn.neural_network`.)*

---

## 3. Cara Menjalankan

1. Letakkan dataset `transaksi_fraud.csv` di folder akar proyek (tidak ikut di-*commit* ke repositori).
2. Pasang dependensi:
   ```bash
   pip install -r requirements.txt