# 0D/1D Dinamik İklim Modeli (EBM)

Bu proje, Osborn tarafından geliştirilen *simple_climate_model_ver03.xls* tabanlı enerji dengesi modelinin (EBM) nesne yönelimli Python ortamına uyarlanmış halidir. Yeryüzü karışım katmanı ve derin okyanus arasındaki dikey ısı difüzyonunu ve dış radyatif zorlamalara (sera gazı, sülfat, volkanik, solar) karşı iklimin verdiği sıcaklık tepkilerini (anomalileri) simüle eder.

## Mimari

UNIX felsefesine uygun olarak girdi, işlem ve çıktı birimleri birbirinden tamamen izole edilmiştir:
- **Konfigürasyon:** `config/config.yaml` (Model parametreleri ve fiziksel sabitler)
- **Girdi Verisi:** `data/` (Tarihsel ve sentetik zorlama verileri)
- **Fizik Motoru:** `src/climate_model.py` (Deterministik durum makinesi ve termodinamik çözücü)
- **Çıktı:** `output/` (Zaman serileri ve NetCDF meta verileri)

## Kurulum

Proje bağımlılıklarını izole bir sanal ortamda çalıştırmanız önerilir.

```bash
git clone https://github.com/mhmmdlsubasi/osborn-ebm.git
cd osborn-ebm

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Kullanım

Model, varsayılan olarak `config.yaml` dosyasını okur ve kök dizinden çalıştırılır:

```bash
python3 src/climate_model.py
```

### Senaryo Testleri (CLI Overrides)

Farklı senaryoları test etmek için YAML dosyasını değiştirmeden terminal argümanları ile parametreleri ezebilirsiniz:

```bash
# Sadece doğal zorlamalar (Sera gazı ve sülfat kirliliği kapatılmış)
python3 src/climate_model.py --ghg 0.0 --sulphate 0.0 -o output/dogal_zorlamalar

# Yüksek iklim duyarlılığı (s = 4.5 K)
python3 src/climate_model.py --sens 4.5 -o output/yuksek_duyarlilik

# Sentetik sinüzoidal zorlama ve stokastik gürültü testi
python3 src/climate_model.py --sinusoid_factor 1.0 --sinusoid_period 30 --noise 1.0 -o output/sentetik_test
```

Mevcut tüm parametre argümanlarını listelemek için:
```bash
python3 src/climate_model.py --help
```

## Dokümantasyon

Modelin matematiksel altyapısını (diferansiyel denklemler), termodinamik kısıtlamalarını (Euler entegrasyonu, faz gecikmesi) ve nicel hata analizlerini (RMSE, Monte Carlo) içeren teknik rapor ve sunum dosyaları `docs/` dizini altında PDF formatında yer almaktadır.
