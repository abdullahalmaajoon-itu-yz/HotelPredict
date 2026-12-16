# HotelPredict — Otel Rezervasyon İptal Tahmini (FET445)

Bu depo, **Veri Madenciliği (FET445)** dersi final projesi kapsamında **Hotel Booking Demand** veri seti üzerinde otel rezervasyon iptallerini (`is_canceled`) tahmin etmek amacıyla geliştirilen makine öğrenmesi sınıflandırma modellerini içermektedir.

## Ekip Üyeleri ve Görev Dağılımı
* **Abdullah Almaajoon (22040301108):** Veri hazırlığı, veri sızıntısını (data leakage) önleyen ön işleme pipeline yapısı, temel model (Dummy Classifier), Lojistik Regresyon, nihai test seti değerlendirmesi ve alt grup adalet analizi (`_1.ipynb`).
* **Hamza Alrakad (22040301200):** Keşifsel veri analizi (EDA) ve Karar Ağacı (Decision Tree) sınıflandırıcısı (`_2.ipynb`).
* **Ragad Alhamdo (23040301131):** k-En Yakın Komşu (k-NN) modellemesi ve hiperparametre optimizasyonu (`_3.ipynb`).

---

## Proje Dizin Yapısı
```text
HotelPredict/
├── data/
│   └── hotel_bookings.csv            # Ham veri seti (119.390 satır, 32 sütun)
├── models/
│   ├── best_lr_pipeline.joblib       # Eğitilmiş Lojistik Regresyon modeli
│   ├── best_dt_pipeline.joblib       # Eğitilmiş Karar Ağacı modeli
│   └── best_knn_pipeline.joblib      # Eğitilmiş k-NN modeli
├── results/
│   ├── cv_part1_abdullah.csv         # Temel model ve Lojistik Regresyon CV sonuçları
│   ├── cv_part2_hamza.csv            # Karar Ağacı CV sonuçları
│   └── cv_part3_ragad.csv            # k-NN CV sonuçları
├── _1.ipynb                          # Bölüm 1: Ön İşleme, Lojistik Regresyon & Final Değerlendirme
├── _2.ipynb                          # Bölüm 2: EDA & Karar Ağacı Sınıflandırıcısı
├── _3.ipynb                          # Bölüm 3: k-NN Sınıflandırıcısı
└── README.md                         # Proje dokümantasyonu