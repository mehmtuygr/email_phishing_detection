# DistilBERT ve Stilometri ile Email Phishing Tespiti

Bu proje, e-posta metinlerinden phishing / kimlik avı tespiti yapmak için geliştirilmiş supervised bir makine öğrenmesi çalışmasıdır.

Sistem, e-posta içeriğini hem anlamsal hem de yazım tarzı açısından değerlendirir. Bunun için **DistilBERT embedding** ile metnin anlamsal temsili çıkarılır, **stilometrik özellikler** ile yazım karakteristiği analiz edilir ve bu özellikler birleştirilerek sınıflandırma yapılır.

Modelin amacı, verilen bir e-postayı iki sınıftan birine ayırmaktır:

- `0`: Legitimate / güvenli e-posta
- `1`: Phishing / kimlik avı e-postası

## Projede Yapılanlar

Projede temel olarak şu adımlar uygulanmıştır:

1. Ham e-posta metinleri temizlenmiştir.
2. URL, e-posta adresi, HTML etiketi ve gereksiz karakterler ön işleme aşamasında düzenlenmiştir.
3. DistilBERT kullanılarak e-posta metinlerinden anlamsal vektörler çıkarılmıştır.
4. Metinlerden uzunluk, noktalama kullanımı, büyük harf oranı, kelime ve karakter dağılımı gibi stilometrik özellikler elde edilmiştir.
5. DistilBERT özellikleri ile stilometrik özellikler tek bir özellik vektöründe birleştirilmiştir.
6. Logistic Regression, HistGradientBoosting ve ExtraTrees gibi supervised sınıflandırıcılarla eğitim yapılmıştır.
7. Eğitilen model ile tek bir e-postanın phishing olup olmadığını tahmin eden inference akışı hazırlanmıştır.

## Kullanılan Veri Seti

Projede Kaggle üzerinde yayınlanan **Phishing Email Dataset** kullanılmıştır:

https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset

Veri seti, phishing ve legitimate e-postalardan oluşmaktadır. Büyük boyutlu CSV dosyaları GitHub reposuna eklenmemiştir. Bu nedenle veri seti Kaggle üzerinden indirilip `data/` klasörüne yerleştirilmelidir.

Beklenen veri formatı:

```text
text,label
"Email body text...",0
"Verify your account now...",1
```

## Proje Yapısı

```text
phishing_detection/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── .gitkeep
└── src/
    ├── preprocessing.py
    ├── stylometric_features.py
    ├── distilbert_features.py
    ├── feature_fusion.py
    ├── pipeline.py
    ├── prepare_dataset.py
    ├── train_supervised.py
    ├── evaluate_supervised.py
    └── inference.py
```

## Kurulum

Python 3.10 veya üzeri önerilir.

Gerekli kütüphaneleri yüklemek için:

```bash
pip install -r requirements.txt
```

## Veri Setini Hazırlama

Kaggle’dan indirilen CSV dosyaları `data/` klasörüne eklenmelidir.

Veri seti doğrudan `text,label` formatında değilse, dönüştürme işlemi için aşağıdaki dosya kullanılabilir:

```bash
python src/prepare_dataset.py
```

## Model Eğitimi

Örnek eğitim komutu:

```bash
python src/train_supervised.py --data data/emails.csv --classifier logreg
```

Kullanılabilecek sınıflandırıcılar:

- `logreg`
- `hgb`
- `extratrees`

## Model Değerlendirme

```bash
python src/evaluate_supervised.py \
  --model src/models_supervised/classifier.joblib \
  --fusion src/models_supervised/fusion.joblib \
  --config src/models_supervised/config.json \
  --data data/emails.csv
```

## Tek E-posta Tahmini

```bash
python src/inference.py \
  --model src/models_supervised/classifier.joblib \
  --fusion src/models_supervised/fusion.joblib \
  --config src/models_supervised/config.json \
  --text "Click here to verify your account"
```

## Elde Edilen Sonuçlar

| Metrik | Değer |
|---|---:|
| Accuracy | 0.9749 |
| Precision | 0.9752 |
| Recall | 0.9765 |
| F1-score | 0.9758 |
| ROC-AUC | 0.9960 |

Bu sonuçlara göre model, test verisi üzerinde yaklaşık **%97.5 doğruluk** elde etmiştir. ROC-AUC değerinin **0.9960** olması, modelin phishing ve legitimate e-postaları ayırt etmede oldukça başarılı olduğunu göstermektedir.
