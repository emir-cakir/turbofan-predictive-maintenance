# Predictive Maintenance — NASA CMAPSS RUL Prediction

Jet motoru sensör verilerinden **Remaining Useful Life (RUL)** — motorun arızaya kadar kaç döngü ömrü kaldığının tahmini. NASA'nın CMAPSS FD001 veri setiyle klasik makine öğrenmesi (Linear Regression, XGBoost) ve derin öğrenme (LSTM) yaklaşımları karşılaştırılıp, tahminlerin ne kadar "erken" ya da "geç" olduğunu ölçen bir güvenlik payı analizi yapılmıştır.

## İçindekiler

- [Veri Seti](#veri-seti)
- [Yöntem](#yöntem)
- [Sonuçlar](#sonuçlar)
- [Kurulum](#kurulum)
- [Proje Yapısı](#proje-yapısı)
- [Notlar ve Geliştirme Fikirleri](#notlar-ve-geliştirme-fikirleri)

## Veri Seti

[NASA C-MAPSS Turbofan Engine Degradation Simulation](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) veri setinin FD001 alt kümesi kullanılmıştır.

- 100 motor, her biri farklı bir başlangıç aşınma/üretim varyasyonuyla simüle edilmiş
- 21 sensör ölçümü + 3 operasyonel ayar, döngü (cycle) bazında
- Motorlar arızaya kadar çalıştırılmış; `RUL_FD001.txt` test setindeki her motor için gerçek kalan ömrü veriyor

Veri seti bu repoya **dahil değildir** (boyut/lisans nedeniyle). Kullanmak için:

1. Veri setini [NASA PCoE repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) üzerinden indirin
2. `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` dosyalarını proje kökünde `data/` klasörüne koyun

```
turbofan-predictive-maintenance/
├── data/
│   ├── train_FD001.txt
│   ├── test_FD001.txt
│   └── RUL_FD001.txt
```

## Yöntem

1. **EDA** — motor ömür dağılımı, sensör bazlı degradasyon eğrileri
2. **RUL etiketleme** — piecewise-linear RUL (üst sınır: 125 döngü), literatürde yaygın kullanılan bir yaklaşım
3. **Sensör seçimi** — standart sapması ~0'a yakın (bilgi taşımayan) sensörler elenmiştir
4. **Feature engineering** — rolling mean/std (5 ve 10 pencere), lag(1), diff(1)
5. **Modeller**
   - Linear Regression (baseline)
   - XGBoost (tüm özellikler + sadece rolling-mean özellikleriyle sadeleştirilmiş versiyon)
   - LSTM (2 katmanlı, dropout'lu) — sensörlerin zaman içindeki değişimini yakalamak için 30 döngülük pencerelerle
6. **Değerlendirme** — RMSE, R², ve NASA PHM08 skor fonksiyonu (geç tahminleri erken tahminlerden daha ağır cezalandıran asimetrik skor). Ayrıca farklı "güvenlik payı" (tahminden çıkarılan tampon döngü) senaryoları karşılaştırılarak erken/geç tahmin oranı analiz edilmiştir.

## Sonuçlar

FD001 test seti üzerinde:

| Model               | RMSE  | R²     | Özellik Sayısı |
|---------------------|------:|-------:|---------------:|
| Linear Regression    | 19.14 | 0.5183 | 98              |
| XGBoost (tüm özellikler) | 16.81 | 0.6287 | 98              |
| XGBoost (sadece rolling-mean) | 16.66 | 0.6349 | 28              |
| **LSTM**             | **14.82** | **0.7527** | 28 (30 döngülük pencere) |

LSTM, zaman serisindeki degradasyon eğilimini yakalayarak en iyi performansı vermiştir. İlginç bir bulgu: sadece rolling-mean özellikleriyle eğitilen sade XGBoost modeli, tüm özelliklerle eğitilen versiyona çok yakın (hatta biraz daha iyi) sonuç vermiştir — bu da lag/diff gibi ek özelliklerin bu problemde marjinal katkısının sınırlı olduğunu gösteriyor.

*(Sağlık indeksi ve hata dağılımı grafiklerinden bir-iki ekran görüntüsü eklemek burayı görsel olarak güçlendirir — `notebook`'taki "Grafik Analizi" bölümünden alınabilir.)*

## Kurulum

```bash
git clone https://github.com/emir-cakir/turbofan-predictive-maintenance.git
cd turbofan-predictive-maintenance
pip install -r requirements.txt
```

Veri setini yukarıdaki [Veri Seti](#veri-seti) bölümündeki gibi `data/` klasörüne yerleştirdikten sonra `rul_prediction.ipynb` notebook'unu baştan sona çalıştırabilirsiniz.

## Proje Yapısı

```
turbofan-predictive-maintenance/
├── data/                  # NASA CMAPSS verisi (repoya dahil değil, bkz. Veri Seti)
├── rul_prediction.ipynb              # Ana notebook: EDA → feature engineering → modeller → değerlendirme
├── scaler.pkl             # Eğitilmiş StandardScaler
├── xgb_model.pkl          # Eğitilmiş XGBoost modeli
├── lstm_model.pt          # Eğitilmiş LSTM ağırlıkları (PyTorch state_dict)
├── requirements.txt
└── README.md
```
