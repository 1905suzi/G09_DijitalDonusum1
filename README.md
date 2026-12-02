# G09 - Ülkelerin Dijital Dönüşüm Haritası

World Bank (WDI & WGI, 2015–2024) verileriyle 189 ülkenin dijital dönüşüm profillerini inceleyen, K-Means & Ward kümeleme, Ridge/RandomForest regresyon, SHAP analizi, Türkiye odak analizi ve **İmza: Ülke İkizi Bulucu** özelliklerini içeren interaktif Streamlit uygulaması.

## Başka Bir Cihazda Hızlı Çalıştırma

Hazır veri (`data/`) ve analiz çıktıları (`outputs/`) depoda yer aldığı için doğrudan arayüzü başlatabilirsiniz:

```bash
git clone https://github.com/1905suzi/G09-Dijital-Donusum-Haritasi.git
cd G09-Dijital-Donusum-Haritasi
pip install -r requirements.txt
streamlit run app.py
```

Windows'ta kurulum sonrasında `baslat.bat` dosyasına çift tıklayarak da uygulamayı doğrudan açabilirsiniz.

## Tüm Pipeline'ı Baştan Çalıştırma (İsteğe Bağlı)

```bash
python 01_veri_cekme.py
python 02_temizleme.py
python 03_kesif.py
python 04_model.py
streamlit run app.py
```
