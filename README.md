# Analisis Sentimen Ulasan Aplikasi Tokopedia

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20SVM-F7931E?logo=scikitlearn&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Bahasa%20Indonesia-16a34a)

Pipeline NLP end-to-end untuk mengklasifikasikan sentimen (**positif / netral / negatif**) pada **10.000 ulasan aplikasi Tokopedia** di Google Play Store: scraping, pelabelan, preprocessing teks Bahasa Indonesia, hingga perbandingan tiga model klasifikasi.

## Alur Kerja

1. **Scraping** (`scraping.ipynb`): mengambil 10.000 ulasan `com.tokopedia.tkpd` (bahasa `id`) dengan `google-play-scraper`.
2. **Pelabelan**: rating 1-2 = negatif, rating 5 = positif, sedangkan rating 3-4 ditentukan skor **leksikon InSet** (dengan penanganan negasi).
3. **Preprocessing**: case folding, normalisasi kata slang (`gk`, `bgt`, `udh`, ...), penghapusan stopword dan *stemming* memakai **Sastrawi**.
4. **Ekstraksi fitur**: TF-IDF (unigram + bigram).
5. **Pemodelan** (`model_training.ipynb`): 3 skema dengan `GridSearchCV` (5-fold stratified), split 80/20.

## Dataset

| Label | Jumlah |
|---|---:|
| negatif | 7.402 |
| positif | 2.234 |
| netral | 364 |

Setelah pembersihan (ulasan < 3 kata dan duplikat dibuang) tersisa **9.984** baris: 7.987 data latih dan 1.997 data uji.

## Hasil

| Model | Train | Validasi (CV 5-fold) | Test | Macro F1 |
|---|---:|---:|---:|---:|
| **Linear SVM** | 93,30% | **85,93%** | **86,88%** | 0,566 |
| Logistic Regression | 99,99% | 85,74% | 86,53% | 0,553 |
| Complement Naive Bayes | 91,25% | 85,33% | 86,58% | 0,571 |

Model terbaik dipilih berdasarkan **akurasi validasi (CV)**, bukan akurasi test, supaya tidak bocor ke data uji.

### Catatan dan keterbatasan

- Dataset **sangat tidak seimbang**: menebak "negatif" untuk semua ulasan sudah menghasilkan akurasi **74,11%**. Karena itu **macro F1** dilaporkan bersama akurasi.
- Kelas **netral** hanya 3,6% data sehingga recall-nya hampir 0. Ini kelemahan utama model saat ini.
- Label berasal dari kombinasi rating dan leksikon (*weak labeling*), bukan anotasi manual.
- Ide pengembangan: penanganan imbalance (SMOTE / class weight lebih agresif), anotasi manual untuk kelas netral, dan model berbasis transformer seperti IndoBERT.

## Cara Menjalankan

```bash
git clone https://github.com/rabbanyrayyan96-hub/sentiment-analysis-tokopedia.git
cd sentiment-analysis-tokopedia
pip install -r requirements.txt
jupyter notebook
```

Dataset hasil scraping (`dataset_sentimen.csv`) sudah disertakan, jadi `model_training.ipynb` bisa langsung dijalankan tanpa scraping ulang.

## Struktur

```text
.
├── scraping.ipynb          # scraping + pelabelan
├── model_training.ipynb    # preprocessing, training, evaluasi, inference
├── dataset_sentimen.csv    # 10.000 ulasan berlabel
└── requirements.txt
```

## Penulis

**Rayyan Rabbani Basith**: dikerjakan sebagai bagian dari program Asah (Dicoding).
