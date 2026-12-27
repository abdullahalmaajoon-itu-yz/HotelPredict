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



## Bölüm 2 — Özellik Seçimi ve Model Karşılaştırması (Hamza)

Bu bölümde, veri sızıntısını önlemek için `reservation_status`, `reservation_status_date`, `agent` ve `company` sütunları çıkarıldıktan sonra tek bir katmanlı `%80 / %20` bölme (`random_state=42`) ve 5-katlı `StratifiedKFold` çapraz doğrulama protokolü kullanılmıştır.

### Kullanılan Yöntem
- **Ön İşleme (`ColumnTransformer`):** Sayısal sütunlar için medyan doldurma + `StandardScaler`, kategorik sütunlar için en sık değer doldurma + `OneHotEncoder(handle_unknown="ignore")`.
- **Özellik Seçimi:** CV katları içinde gömülü (embedded) yöntem olarak L1 düzenli `LogisticRegression` tabanlı `SelectFromModel` (`threshold="median"`).
- **Model Zinciri:** `DummyClassifier` → Temel Modeller (`LogisticRegression`, `DecisionTreeClassifier`) → Topluluk Modelleri (`HistGradientBoostingClassifier`, `RandomForestClassifier`).

### 5-Fold CV Sonuçları
| Model | Özellik Kümesi | CV Macro-F1 (ort ± std) | CV ROC-AUC | CV PR-AUC | Overfit Farkı (Train - CV) | Süre (sn) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Dummy_MostFreq | - | 0.3863 ± 0.0000 | 0.5000 | 0.3704 | 0.0000 | 4.30 |
| LogReg_Baseline | L1-selected | 0.7970 ± 0.0028 | 0.8977 | 0.8593 | 0.0009 | 41.97 |
| DecisionTree_Baseline | L1-selected | 0.8307 ± 0.0047 | 0.9201 | 0.8818 | 0.0092 | 40.79 |
| HistGB_Ensemble | L1-selected | 0.8525 ± 0.0045 | 0.9406 | 0.9149 | 0.0070 | 46.13 |
| RandomForest_Ensemble | L1-selected | 0.8755 ± 0.0028 | 0.9534 | 0.9350 | 0.1207 | 62.79 |

### Nihai Test (`X_test`) ve Adalet (Fairness) Kontrolü
- **En İyi Model (`RandomForest_Ensemble`):** Test Macro-F1 `0.8769`, ROC-AUC `0.9532`, PR-AUC `0.9346`, Dengeli Doğruluk `0.8710`.
- **Otel Türüne Göre Performans:**
  - `City Hotel` (`n=15,745`): Macro-F1 `0.8749`, ROC-AUC `0.9500`
  - `Resort Hotel` (`n=8,133`): Macro-F1 `0.8722`, ROC-AUC `0.9563`
- **Not:** `RandomForest_Ensemble` en yüksek CV ve test başarısını vermiştir; ancak eğitim-CV farkı (`0.1207`) daha yüksektir. Daha düşük overfit farkına (`0.0070`) sahip `HistGradientBoostingClassifier` güçlü bir alternatif olarak raporlanmıştır.

### Eklenen / Güncellenen Dosyalar (Bölüm 2)
- `results/cv_part2_hamza.csv`
- `results/test_part2_hamza.csv`
- `models/best_part2_hamza_pipeline.joblib`

### Veri Seti
`hotel_bookings.csv` dosyası boyut nedeniyle bu pakete/depoya eklenmemiştir. Çalıştırmak için veri setini `data/hotel_bookings.csv` konumuna yerleştiriniz.