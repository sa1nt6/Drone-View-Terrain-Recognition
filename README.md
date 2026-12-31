Machine Learning Laboratory Final Exam<br>
NAMA : M. Fahri Aulia Rahman<br>
NIM : 202510370110005

Berikut link streamlit yang dapat digunakan:<br>
https://drone-view-terrain-recognition.streamlit.app/

# **Drone-View Terrain Recognition: Evaluating MobileNetV2 and ResNet50 on Aerial Imagery**

# **Latar Belakang**

Perkembangan teknologi drone atau Unmanned Aerial Vehicle (UAV) di sektor pemetaan, pengawasan wilayah, dan navigasi meningkat pesat. Seiring pertumbuhan tersebut, kebutuhan pengolahan citra udara pun semakin kompleks. Saat ini, klasifikasi medan secara manual dari ribuan citra memakan waktu lama dan rentan terhadap kesalahan manusia (human error).  
Pemanfaatan machine learning khususnya *transfer learning* menjadi solusi efektif untuk mengotomasi klasifikasi medan udara. Namun, penerapan pada drone menghadapi tantangan utama, yaitu menyeimbangkan akurasi klasifikasi yang tinggi dengan keterbatasan sumber daya komputasi perangkat. Proyek ini membandingkan dua arsitektur pretrained populer, yaitu MobileNetV2 dan ResNet50, untuk mengevaluasi trade-off antara akurasi, ukuran model, dan kecepatan inferensi.

# **Deskripsi Proyek**

Proyek ini bertujuan mengklasifikasikan citra udara (aerial imagery) ke dalam 15 kategori medan secara otomatis menggunakan pendekatan transfer learning pada model MobileNetV2 dan ResNet50. Hasil pelatihan dan perbandingan kedua model disajikan dalam sebuah dashboard interaktif berbasis Streamlit yang mendukung unggah gambar baru, pengujian gambar sampel, serta visualisasi metrik evaluasi dan Confusion Matrix.

# **Dataset**

- Nama Dataset: SkyView – An Aerial Landscape Dataset (Kaggle)  
- Sumber: [ankit1743/skyview-an-aerial-landscape-dataset](https://www.kaggle.com/datasets/ankit1743/skyview-an-aerial-landscape-dataset)  
- Total Data: 12.000 gambar (15 kategori, masing-masing 800 gambar)


Daftar 15 kategori medan:

1. Agriculture  
2. Airport  
3. Beach  
4. City  
5. Desert  
6. Forest  
7. Grassland  
8. Highway  
9. Lake  
10. Mountain  
11. Parking  
12. Port  
13. Railway  
14. Residential  
15. River  
    

## **Pembagian Data (Data Splitting)**

Dataset dibagi menggunakan image\_dataset\_from\_directory dengan validation\_split=0.2 dan seed=42, lalu porsi validasi 20% dibagi dua menjadi validation dan test (batch\_size=32):

- Training set: 9.600 gambar (80%)  
- Validation set: 1.216 gambar (\~10%, 38 batch)  
- Test set: 1.184 gambar (\~10%, 37 batch)


# **Preprocessing & Augmentasi Data**

Seluruh gambar diproses sebelum masuk ke backbone model:

- Resize: Menyesuaikan seluruh citra ke resolusi 224 × 224 piksel (RGB, 3 channel).  
- Data Augmentation (hanya aktif saat training):  
  - RandomFlip('horizontal\_and\_vertical') — sesuai karakteristik citra udara yang bebas orientasi.  
  - RandomRotation(0.2)  
  - RandomZoom(0.1)  
- Normalisasi Khusus Arsitektur (built-in inside model):  
  - MobileNetV2: tf.keras.applications.mobilenet\_v2.preprocess\_input (menskalakan piksel ke rentang \[-1, 1\]).  
  - ResNet50: tf.keras.applications.resnet50.preprocess\_input (konversi RGB ke BGR dan zero-centering ImageNet).  
  - Menempatkan preprocess\_input di dalam arsitektur model membuat proses inferensi pada dashboard lebih aman dan konsisten.  
- Optimasi Pipeline: Menggunakan .prefetch(tf.data.AUTOTUNE) untuk mempercepat aliran data ke GPU.


# **Model yang Digunakan**

Kedua model dilatih dengan pendekatan Transfer Learning (Feature Extraction) di Google Colab menggunakan GPU Tesla T4.

## 1\. MobileNetV2

- Arsitektur ringan berbasis Depthwise Separable Convolution dan Inverted Residual Block dengan linear bottleneck untuk efisiensi komputasi tinggi (\~3,5 juta parameter).  
- Dirancang khusus untuk perangkat dengan keterbatasan memori dan daya komputasi.  
- Pelatihan berhenti otomatis melalui *EarlyStopping* pada epoch 9\.


## 2\. ResNet50

- Arsitektur jaringan dalam (50 layer) berbasis Residual Block dengan Skip Connection yang mencegah masalah vanishing gradient (\~25,6 juta parameter).  
- Sangat kuat dalam mengekstrak pola dan tekstur spasial kompleks pada citra udara.  
- Pelatihan berhenti otomatis melalui *EarlyStopping* pada epoch 14\.  
  


## Konfigurasi Pelatihan

- Pretrained weights: imagenet (include\_top=False, base\_model.trainable \= False)  
- Classification head: GlobalAveragePooling2D \-\> Dropout(0.3) \-\> Dense(15, activation='softmax')  
- Optimizer: Adam (learning\_rate=1e-3)  
- Loss function: sparse\_categorical\_crossentropy  
- Epochs maksimum: 15 dengan callback ModelCheckpoint(save\_best\_only=True, monitor='val\_accuracy') dan EarlyStopping(patience=4, restore\_best\_weights=True)


# **Hasil Evaluasi & Perbandingan Model**

Evaluasi dilakukan pada test set (1.184 gambar) dengan metrik berikut:

| Metrik | ResNet50 | MobileNetV2 |
| :---- | :---- | :---- |
| Test Accuracy | 96,03% | 92,82% |
| Test Loss | 0,1534 | 0,2356 |
| Macro Avg F1-Score | 0,96 | 0,93 |
| Ukuran File Model | 90,98 MB | 9,41 MB (\~9,7x lebih ringan) |
| Waktu Training | 718,0 detik (\~12 menit) | 275,3 detik (\~4,6 menit) |
| Waktu Prediksi | 5,75 ms / gambar | 2,74 ms / gambar (\~2,1x lebih cepat) |

## 

## **Ringkasan Analisis Confusion Matrix**

- ResNet50: Mencapai F1-score 0,99 pada kelas Forest, Parking, dan Port, serta 0,98 pada Residential. Kesalahan terbesar berupa beberapa prediksi yang mengarah ke Railway (City \-\> Railway: 5 gambar, Airport \-\> Railway: 3 gambar, Highway \-\> Railway: 3 gambar).  
- MobileNetV2: Sangat kuat pada Parking (F1 0,98), Residential (0,97), serta Forest dan Port (0,96). Pola salah tebak paling menonjol terjadi pada kelas berstruktur garis lurus atau warna serupa (Airport \-\> Railway: 8 gambar, Forest \-\> Grassland: 6 gambar, Highway \-\> Railway: 5 gambar, Desert \-\> Beach: 5 gambar, Desert \-\> Mountain: 5 gambar).

Catatan: Perbedaan kecil nilai support antar kedua laporan disebabkan val\_raw memakai shuffle=True saat pembagian batch iterasi.

# **Kesimpulan & Rekomendasi Deployment**

- Pilih ResNet50 apabila prioritas utama adalah akurasi maksimal (96,03%) dan sistem dijalankan pada server atau ground station dengan kapasitas komputasi memadai.  
- Pilih MobileNetV2 apabila prioritas utama adalah efisiensi memori dan kecepatan inferensi (hampir 10x lebih ringan dan lebih dari 2x lebih cepat) dengan selisih akurasi sekitar 3,2%, sehingga lebih cocok untuk perangkat terbatas (edge device atau drone).


# **Fitur Dashboard (Streamlit)**

16. Halaman Klasifikasi Gambar:  
    1. Mendukung unggah gambar baru (.jpg, .jpeg, .png) dan pemilihan 5 gambar sampel dari src/samples/.  
    2. Mode perbandingan berdampingan (ResNet50 vs MobileNetV2) maupun mode satu model.  
    3. Menampilkan label prediksi, confidence (%), waktu prediksi (ms), peringatan otomatis jika confidence \< 50%, dan grafik probabilitas Top-5.  
17. Halaman Evaluasi Model:  
    1. Tabel dan grafik perbandingan akurasi serta ukuran model.  
    2. Tampilan gambar Confusion Matrix kedua model.  
    3. Detail Classification Report untuk 15 kategori medan.  
       

# **Struktur Direktori**

```
src/
├── models/
│   ├── class_names.json
│   ├── cm_mobilenetv2.png
│   ├── cm_resnet50.png
│   ├── evaluation_metrics.json
│   ├── mobilenetv2_best.keras
│   └── resnet50_best.keras
├── samples/
│   ├── 011.jpg
│   ├── 017.jpg
│   ├── 046.jpg
│   ├── 053.jpg
│   └── 073.jpg
└── dashboard.py
```

