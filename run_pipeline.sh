#!/bin/sh
set -e

mkdir -p output plots

echo "[1/8] S1 Frekans Yanıtı ve Faz Kayması..."
python3 src/climate_model.py -c config/config.yaml --volcanic 0.0 --solar 0.0 --ghg 0.0 --sulphate 0.0 --sinusoid_factor 1.0 --sinusoid_period 5.0 -o output/exp1_sin_5yr -f csv >/dev/null
python3 src/climate_model.py -c config/config.yaml --volcanic 0.0 --solar 0.0 --ghg 0.0 --sulphate 0.0 --sinusoid_factor 1.0 --sinusoid_period 30.0 -o output/exp1_sin_30yr -f csv >/dev/null
python3 src/climate_model.py -c config/config.yaml --volcanic 0.0 --solar 0.0 --ghg 0.0 --sulphate 0.0 --sinusoid_factor 1.0 --sinusoid_period 100.0 -o output/exp1_sin_100yr -f csv >/dev/null

echo "[2/8] S2 Termal Kapasite ve Alçak Geçiren Filtre..."
python3 src/climate_model.py -c config/config.yaml --volcanic 0.0 --solar 0.0 --ghg 0.0 --sulphate 0.0 --noise 1.0 --hmix 20.0 -o output/exp2_noise_shallow -f csv >/dev/null
python3 src/climate_model.py -c config/config.yaml --volcanic 0.0 --solar 0.0 --ghg 0.0 --sulphate 0.0 --noise 1.0 --hmix 200.0 -o output/exp2_noise_deep -f csv >/dev/null

echo "[3/8] S3 & S4 Parametre Dejenerasyonu..."
python3 src/climate_model.py -c config/config.yaml --sens 2.2 -o output/exp3_best_fit -f csv >/dev/null
python3 src/climate_model.py -c config/config.yaml --sens 1.5 --sulphate 0.7 --volcanic 1.2 -o output/exp4_low_sens -f csv >/dev/null
python3 src/climate_model.py -c config/config.yaml --sens 4.5 --sulphate 1.2 --solar 0.3 --ghg 0.95 --volcanic 0.8 -o output/exp4_high_sens -f csv >/dev/null

echo "[4/8] S5 İklimsel Atıf (Attribution)..."
python3 src/climate_model.py -c config/config.yaml --ghg 0.0 --sulphate 0.0 --noise 1.0 --sens 3.0 -o output/exp5_natural_only -f csv >/dev/null

echo "[5/8] S6 Yalıtılmış Dış Zorlamalar..."
python3 src/climate_model.py -c config/config.yaml --volcanic 0.0 --solar 0.0 --sulphate 0.0 -o output/exp6_ghg_only -f csv >/dev/null
python3 src/climate_model.py -c config/config.yaml --volcanic 0.0 --solar 0.0 --ghg 0.0 -o output/exp6_sulphate_only -f csv >/dev/null
python3 src/climate_model.py -c config/config.yaml --solar 0.0 --ghg 0.0 --sulphate 0.0 -o output/exp6_volcanic_only -f csv >/dev/null
python3 src/climate_model.py -c config/config.yaml --volcanic 0.0 --ghg 0.0 --sulphate 0.0 -o output/exp6_solar_only -f csv >/dev/null

echo "[6/8] S7 Geri Besleme (Feedback) Şiddeti..."
python3 src/climate_model.py -c config/config.yaml --volcanic 0.0 --solar 0.0 --sulphate 0.0 --sens 1.5 -o output/exp7_ghg_s15 -f csv >/dev/null
python3 src/climate_model.py -c config/config.yaml --volcanic 0.0 --solar 0.0 --sulphate 0.0 --sens 4.5 -o output/exp7_ghg_s45 -f csv >/dev/null

echo "[7/8] S8 Dikey Isı Difüzyonu..."
python3 src/climate_model.py -c config/config.yaml --kappa 0.0 -o output/exp8_kappa_0 -f csv >/dev/null
python3 src/climate_model.py -c config/config.yaml --kappa 2.0 -o output/exp8_kappa_2 -f csv >/dev/null

echo "[8/8] Analiz ve Görselleştirme modülleri başlatılıyor..."
python3 src/plot_core.py
python3 src/plot_advanced.py

echo "LaTeX belgeleri derleniyor..."
cd docs
latexmk -xelatex rapor.tex >/dev/null
latexmk -xelatex sunum.tex >/dev/null
cd ..

echo "Tüm süreç tamamlandı."