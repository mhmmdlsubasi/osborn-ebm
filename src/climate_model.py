import pandas as pd
import numpy as np
import yaml
import xarray as xr
import argparse
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Literal, Tuple
from functools import reduce
from scipy.ndimage import gaussian_filter1d

# ==========================================
# TERMINAL YARDIMCI FONKSİYONLARI (ANSI COLORS)
# ==========================================
class Log:
    """CLI arayüzü için standart standart çıktı (stdout/stderr) formatlayıcı."""
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

    @staticmethod
    def info(msg: str):
        print(f"{Log.OKCYAN}[INFO]{Log.ENDC} {msg}")

    @staticmethod
    def success(msg: str):
        print(f"{Log.OKGREEN}[BAŞARILI]{Log.ENDC} {msg}")

    @staticmethod
    def warning(msg: str):
        print(f"{Log.WARNING}[UYARI]{Log.ENDC} {msg}", file=sys.stderr)

    @staticmethod
    def error(msg: str):
        print(f"{Log.FAIL}[HATA]{Log.ENDC} {msg}", file=sys.stderr)
        sys.exit(1)


# ==========================================
# 1. KONFİGÜRASYON VE VERİ YAPILARI
# ==========================================

@dataclass
class EBMParameters:
    """
    Sistemin fiziksel sabitlerini ve termodinamik katsayılarını tanımlar.
    Belirtilen aralıklar (Suggested ranges) fiziksel tutarlılığın korunduğu çalışma sınırlarıdır.
    """
    # Evrensel Sabitler (Değiştirilmesi fiziksel modeli bozar)
    phi: float = 0.7                         # Dünyanın okyanusla kaplı alan fraksiyonu (Boyutsuz)
    Cv: float = 3997500.0                    # Deniz suyunun hacimsel ısı kapasitesi (J/K/m^3)
    spy: float = 60 * 60 * 24 * 365.25       # Saniyedeki Jülyen yılı (s/yr)
    Q2xCO2: float = 3.708                    # CO2 iki katına çıktığındaki net radyatif zorlama (W/m^2)

    # Dinamik Parametreler (Duyarlılık analizi için ayarlanabilir)
    Hmix: float = 60.0                       # Okyanus karışım katmanı derinliği (m). Önerilen aralık: 40.0 ile 100.0
    T0: float = -0.1                         # Karışım katmanı 1765 başlangıç sıcaklık anomalisi (K). Önerilen aralık: -0.5 ile +0.5
    s: float = 1.5                           # İklim duyarlılığı, 2xCO2 için denge sıcaklığı (K). Önerilen aralık: 1.5 ile 4.5
    kappa: float = 1.0                       # Katmanlar arası ısı difüzyon katsayısı (W/m^2/K). Önerilen aralık: 0.3 ile 3.0
    Hdeep: float = 200.0                     # Derin okyanus efektif derinliği (m). Önerilen aralık: 100.0 ile 1000.0
    Td0: float = -0.1                        # Derin okyanus 1765 başlangıç sıcaklık anomalisi (K). Önerilen aralık: -0.5 ile +0.5

    @property
    def lambda_(self) -> float:
        """Geri besleme parametresi (W/m^2/K). Isınan sistemin uzaya yayacağı fazla enerjiyi belirler."""
        return self.Q2xCO2 / self.s


@dataclass
class ForcingConfig:
    """
    Dış zorlama veri setlerinin sisteme giriş genliklerini ve sentetik sinyal üreteçlerini kontrol eder.
    """
    # Gözlemsel Veri Çarpanları
    volcanic_factor: float = 1.0    # Volkanik sülfat soğutması çarpanı. Önerilen aralık: 0.7 ile 1.3
    solar_factor: float = 1.0       # Güneş döngüsü zorlaması çarpanı. Önerilen aralık: 0.2 ile 1.0
    ghg_factor: float = 1.0         # Sera gazı ısınma çarpanı. Önerilen aralık: 0.9 ile 1.1
    sulphate_factor: float = 1.0    # Antropojenik aerosol soğutma çarpanı. Önerilen aralık: 0.4 ile 1.7
    
    # Sentetik Sinüzoidal Zorlama
    sinusoid_factor: float = 0.0    # Dalga fonksiyonu çarpanı (Aç/Kapat). Standart: 0.0, Test için: 1.0
    sinusoid_amp: float = 0.1725    # Dalga genliği (W/m^2). Güneş sabiti varyasyonu türevi.
    sinusoid_period: float = 50.0   # Dalganın kendini tekrar etme süresi (Yıl). Standart: 50.0
    
    # Stokastik İçsel Değişkenlik (Gürültü)
    noise_factor: float = 0.0       # Gürültü enjeksiyonu çarpanı (Aç/Kapat). Standart: 0.0, Test için: 1.0
    noise_std: float = 0.75         # Standart normal dağılımın katsayısı (W/m^2).
    noise_seed: int = 42            # Deterministik kaos için PRNG tohum değeri. Önerilen: 1 ile 100 arası tamsayı.


class ConfigManager:
    """
    Yapılandırma dosyalarını (YAML) okuma ve oluşturma işlemlerini soyutlar.
    Veri ile kodun birbirinden izole kalmasını sağlar.
    """
    def __init__(self, config_path: Path):
        self.config_path = config_path

    def generate_default(self):
        """Diskte konfigürasyon dosyası yoksa varsayılan değerleri içeren bir şablon yazar."""
        default_config = {
            'EBMParameters': asdict(EBMParameters()),
            'ForcingConfig': asdict(ForcingConfig())
        }
        try:
            with open(self.config_path, 'w', encoding='utf-8') as f:
                yaml.dump(default_config, f, default_flow_style=False, sort_keys=False)
            Log.info(f"Varsayılan yapılandırma dosyası oluşturuldu: {self.config_path}")
        except PermissionError:
            Log.error(f"Yapılandırma dosyası yazılamadı (İzin hatası): {self.config_path}")

    def load_config(self) -> Tuple[EBMParameters, ForcingConfig]:
        """YAML dosyasını ayrıştırıp Python veri nesnelerine (dataclass) dönüştürür."""
        if not self.config_path.exists():
            Log.warning(f"Yapılandırma dosyası bulunamadı -> {self.config_path}")
            self.generate_default()
            
        with open(self.config_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
            
        ebm_params = EBMParameters(**data.get('EBMParameters', {}))
        forcing_config = ForcingConfig(**data.get('ForcingConfig', {}))
        return ebm_params, forcing_config


# ==========================================
# 2. FİZİK MOTORU
# ==========================================

class OsbornEBM:
    """
    Enerji bütçesi diferansiyel denklemlerini (Euler yöntemi ile) çözen durum makinesi.
    I/O işlemi barındırmaz, sadece saf matematiksel hesaplama yapar.
    """
    def __init__(self, params: EBMParameters):
        self.p = params
        self.reset()

    def reset(self):
        """Durum makinesini t=0 (1765 yılı) anına döndürür."""
        self.T_mix_1box = self.p.T0
        self.T_mix_2box = self.p.T0
        self.T_deep = self.p.Td0

    def step(self, forcing: float) -> Dict[str, float]:
        """Bir yıllık zaman adımı entegrasyonu."""
        # 1-Kutulu Model (Sadece yüzey)
        excess_olr_1 = self.p.lambda_ * self.T_mix_1box
        dt_mix_1 = (forcing - excess_olr_1) * self.p.spy / (self.p.phi * self.p.Cv * self.p.Hmix)
        next_T_mix_1box = self.T_mix_1box + dt_mix_1

        # 2-Kutulu Model (Yüzey + Derin Okyanus Difüzyonu)
        excess_olr_2 = self.p.lambda_ * self.T_mix_2box
        f_deep = self.p.kappa * (self.T_mix_2box - self.T_deep)
        
        dt_mix_2 = (forcing - excess_olr_2 - self.p.phi * f_deep) * self.p.spy / (self.p.phi * self.p.Cv * self.p.Hmix)
        dt_deep = f_deep * self.p.spy / (self.p.Cv * self.p.Hdeep)
        
        next_T_mix_2box = self.T_mix_2box + dt_mix_2
        next_T_deep = self.T_deep + dt_deep

        state_output = {
            "excess_olr_1": excess_olr_1,
            "dt_mix_1": dt_mix_1,
            "t_mix_1": self.T_mix_1box,
            "excess_olr_2": excess_olr_2,
            "f_deep": f_deep,
            "dt_deep": dt_deep,
            "dt_mix_2": dt_mix_2,
            "t_mix_2": self.T_mix_2box,
            "t_deep": self.T_deep
        }

        self.T_mix_1box = next_T_mix_1box
        self.T_mix_2box = next_T_mix_2box
        self.T_deep = next_T_deep

        return state_output


# ==========================================
# 3. VERİ İŞLEME HATTI
# ==========================================

class DataLoader:
    """Veri dosyalarını okuma, eksikleri doldurma ve senaryo çarpanlarını uygulama hattı."""
    def __init__(self, data_dir: Path, config: ForcingConfig):
        self.data_dir = data_dir
        self.config = config
        
        # Beklenen standart girdi dosyası isimleri
        self.forcing_files = {
            'volcanic_raw': 'volcanic_forcing.csv',
            'solar_raw': 'solar_forcing.csv',
            'ghg_raw': 'ghg_forcing.csv',
            'so4_raw': 'sulphate_forcing.csv'
        }
        self.validation_file = 'observed_temp_anom.csv'

    def _read_csv_safe(self, filename: str, col_name: str) -> pd.DataFrame:
        """Dosya yokluğunu kontrol eden güvenli CSV okuyucu."""
        filepath = self.data_dir / filename
        if not filepath.exists():
            Log.error(f"Girdi verisi bulunamadı -> {filepath}\nDosya isimlerinin standarda (örn: volcanic_forcing.csv) uyduğundan emin olun.")
        return pd.read_csv(filepath, skiprows=1, header=None, names=['year', col_name])

    def get_forcings(self) -> pd.DataFrame:
        """Tüm dış zorlamaları okur, senkronize eder ve net toplamı (total forcing) döner."""
        Log.info("Dış zorlama veri setleri yükleniyor ve zaman ekseninde hizalanıyor...")
        dfs = [self._read_csv_safe(f, name) for name, f in self.forcing_files.items()]
        
        # Farklı başlangıç/bitiş yıllarını eşlemek için Outer Join uygulanır.
        df = reduce(lambda left, right: pd.merge(left, right, on='year', how='outer'), dfs)
        df = df.sort_values('year').reset_index(drop=True).fillna(0.0)

        # Çarpanların (Factors) uygulanması
        df['Volcanic_eff'] = df['volcanic_raw'] * self.config.volcanic_factor
        df['Solar_eff'] = df['solar_raw'] * self.config.solar_factor
        df['GHG_eff'] = df['ghg_raw'] * self.config.ghg_factor
        df['SO4_eff'] = df['so4_raw'] * self.config.sulphate_factor

        # Sentetik sinüzoidal girdi üretimi (Sadece periyot tanımlıysa hesaplanır)
        df['Sinusoid_eff'] = 0.0
        if self.config.sinusoid_period != 0:
            df['Sinusoid_eff'] = self.config.sinusoid_factor * self.config.sinusoid_amp * np.sin(2 * np.pi * df['year'] / self.config.sinusoid_period)

        # Stokastik içsel değişkenlik (Gaussian noise) üretimi
        df['Noise_eff'] = 0.0
        if self.config.noise_std > 0 and self.config.noise_factor > 0:
            np.random.seed(self.config.noise_seed)
            raw_noise = np.random.normal(loc=0.0, scale=1.0, size=len(df))
            df['Noise_eff'] = self.config.noise_factor * self.config.noise_std * raw_noise

        # Fizik motoruna verilecek Net Radyatif Zorlama süperpozisyonu
        df['total_forcing'] = df['Volcanic_eff'] + df['Solar_eff'] + df['GHG_eff'] + df['SO4_eff'] + df['Sinusoid_eff'] + df['Noise_eff']
        return df

    def get_validation(self) -> pd.DataFrame:
        """HadCRUT veya muadili gözlem serisini okur."""
        filepath = self.data_dir / self.validation_file
        if not filepath.exists():
            Log.warning(f"Doğrulama verisi bulunamadı -> {filepath} (Atlanıyor)")
            return pd.DataFrame(columns=['year', 'obs_temp'])
        return pd.read_csv(filepath, skiprows=1, header=None, names=['year', 'obs_temp'])


# ==========================================
# 4. SON İŞLEM VE METADATA
# ==========================================

class TimeSeriesAnalyzer:
    """Termodinamik çıktılara istatistiksel ve sinyal işleme algoritmaları uygular."""
    @staticmethod
    def calculate_anomaly(df: pd.DataFrame, target_col: str, base_start: float, base_end: float, new_col_name: str) -> pd.DataFrame:
        """Seçilen referans aralığının (Örn: 1850-1899) ortalamasına göre anomali çıkartır."""
        mask = (df['year'] >= base_start) & (df['year'] <= base_end)
        baseline_mean = df.loc[mask, target_col].mean()
        df[new_col_name] = df[target_col] - baseline_mean
        return df

    @staticmethod
    def apply_smoothing(series: pd.Series, sigma: float = 3.0) -> np.ndarray:
        """Yüksek frekanslı veriyi düşük geçişli (low-pass) Gauss filtresi ile düzleştirir."""
        smoothed = gaussian_filter1d(series.fillna(0), sigma=sigma)
        return np.where(series.isna(), np.nan, smoothed)

class NetCDFExporter:
    """Sonuç matrisini CF standartlarına uygun meteorolojik formata (.nc) çevirir."""
    @staticmethod
    def export(df: pd.DataFrame, filepath: Path):
        df_indexed = df.set_index('Year')
        ds = xr.Dataset.from_dataframe(df_indexed)
        
        ds.attrs['title'] = "0D/1D Energy Balance Climate Model Output"
        ds.attrs['institution'] = "Dinamik İklim Modellemesi"
        ds.attrs['source'] = "Osborn EBM Python Port"
        ds.attrs['history'] = "Generated by CLI model"

        variables_meta = {
            'Forcing_Total_Wm2': {'units': 'W m-2', 'long_name': 'Total Radiative Forcing'},
            'Obs_Temp_Anomaly_Ref1850_K': {'units': 'K', 'long_name': 'Observed Temperature Anomaly (Ref: 1850-1899)'},
            'Model_2Box_Temp_Anomaly_Ref1850_K': {'units': 'K', 'long_name': 'Simulated Surface Temperature Anomaly 2-Box'},
            'Model_2Box_DeepOcean_Temp_Anomaly_K': {'units': 'K', 'long_name': 'Deep Ocean Temperature Anomaly'},
            'Model_2Box_Deep_Ocean_Heat_Flux_Wm2': {'units': 'W m-2', 'long_name': 'Heat Flux into Deep Ocean'}
        }

        for var, meta in variables_meta.items():
            if var in ds.data_vars:
                ds[var].attrs.update(meta)

        ds.to_netcdf(filepath)


# ==========================================
# 5. ORKESTRASYON
# ==========================================

def run_pipeline(data_dir: Path, output_prefix: str, ebm_params: EBMParameters, config: ForcingConfig, export_fmt: str):
    """Sistem modüllerini birbirine bağlayan ana yürütme rutini."""
    loader = DataLoader(data_dir, config)
    analyzer = TimeSeriesAnalyzer()
    model = OsbornEBM(ebm_params)

    df_forcing = loader.get_forcings()
    df_obs = loader.get_validation()

    Log.info("Diferansiyel denklemler zaman ekseninde (Euler metodu) çözülüyor...")
    results = []
    # EBM yapısı gereği önceki yıla bağımlıdır, vektörizasyon uygulanamaz
    for _, row in df_forcing.iterrows():
        state = model.step(row['total_forcing'])
        state['year'] = row['year']
        results.append(state)

    df_results = pd.DataFrame(results)
    df_final = reduce(lambda l, r: pd.merge(l, r, on='year', how='left'), [df_forcing, df_results, df_obs])

    Log.info("İstatistiksel analizler (Anomali ve Filtreleme) uygulanıyor...")
    df_final = analyzer.calculate_anomaly(df_final, 'obs_temp', 1850.0, 1899.0, 'obs_anomaly')
    df_final = analyzer.calculate_anomaly(df_final, 't_mix_2', 1850.0, 1899.0, 'sim_anomaly')

    df_final['obs_smoothed'] = analyzer.apply_smoothing(df_final['obs_anomaly'], sigma=3.0)
    df_final['sim_smoothed'] = analyzer.apply_smoothing(df_final['sim_anomaly'], sigma=3.0)

    export_map = {
        'year': 'Year',
        'total_forcing': 'Forcing_Total_Wm2',
        'Sinusoid_eff': 'Forcing_Sinusoid_Wm2',
        'Noise_eff': 'Forcing_Noise_Wm2',
        'Volcanic_eff': 'Forcing_Volcanic_Wm2',
        'Solar_eff': 'Forcing_Solar_Wm2',
        'GHG_eff': 'Forcing_GHG_Wm2',
        'SO4_eff': 'Forcing_Sulphate_Wm2',
        'obs_temp': 'Obs_Temp_Anomaly_Raw_K',
        'obs_anomaly': 'Obs_Temp_Anomaly_Ref1850_K',
        'obs_smoothed': 'Obs_Temp_Anomaly_Smoothed_K',
        'excess_olr_1': 'Model_1Box_Excess_OLR_Wm2',
        'dt_mix_1': 'Model_1Box_Temp_Change_Rate_K_yr',
        't_mix_1': 'Model_1Box_Temp_Anomaly_K',
        'excess_olr_2': 'Model_2Box_Excess_OLR_Wm2',
        'f_deep': 'Model_2Box_Deep_Ocean_Heat_Flux_Wm2',
        'dt_deep': 'Model_2Box_DeepOcean_Temp_Change_Rate_K_yr',
        'dt_mix_2': 'Model_2Box_Temp_Change_Rate_K_yr',
        't_mix_2': 'Model_2Box_Temp_Anomaly_Raw_K',
        'sim_anomaly': 'Model_2Box_Temp_Anomaly_Ref1850_K',
        't_deep': 'Model_2Box_DeepOcean_Temp_Anomaly_K',
        'sim_smoothed': 'Model_2Box_Temp_Anomaly_Smoothed_K'
    }

    df_export = df_final[list(export_map.keys())].rename(columns=export_map)
    df_export = df_export.round(4)
    
    Log.info("Çıktılar diske yazılıyor...")
    
    # Çıktıların varsayılan konumu, işlem yapılan ana dizindir
    output_dir = Path(".")
    
    if export_fmt in ['csv', 'all']:
        csv_path = output_dir / f"{output_prefix}.csv"
        df_export.to_csv(csv_path, index=False)
        Log.success(f"CSV dışa aktarıldı: {csv_path}")
        
    if export_fmt in ['nc', 'all']:
        nc_path = output_dir / f"{output_prefix}.nc"
        NetCDFExporter.export(df_export, nc_path)
        Log.success(f"NetCDF dışa aktarıldı: {nc_path}")


# ==========================================
# 6. KOMUT SATIRI ARAYÜZÜ (CLI)
# ==========================================

def main():
    parser = argparse.ArgumentParser(
        prog="climate_model",
        description=f"{Log.BOLD}0D/1D İklim Enerji Dengesi Modeli (EBM){Log.ENDC}\n"
                    "Termodinamik okyanus-atmosfer modellemesi ve duyarlılık analizi aracı.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Örnek kullanım:\n"
               "  python3 climate_model.py -f nc\n"
               "  python3 climate_model.py --volcanic 0.0 --sens 3.0 -o no_volcano_scenario"
    )
    
    group_io = parser.add_argument_group(f"{Log.OKBLUE}Girdi / Çıktı Ayarları{Log.ENDC}")
    group_io.add_argument('-c', '--config', type=str, default='config.yaml', metavar='FILE', help='YAML yapılandırma dosyasının yolu.')
    group_io.add_argument('-d', '--data-dir', type=str, default='data', metavar='DIR', help='CSV veri dizini (Varsayılan: data).')
    group_io.add_argument('-o', '--output', type=str, default='ebm_output', metavar='NAME', help='Çıktı dosya adı (Uzantı belirtmeyin).')
    group_io.add_argument('-f', '--format', choices=['csv', 'nc', 'all'], default='all', help='Dışa aktarım formatı.')

    group_phys = parser.add_argument_group(f"{Log.OKBLUE}Fiziksel Parametreler (YAML Ezici){Log.ENDC}")
    group_phys.add_argument('--sens', type=float, metavar='FLOAT', help='İklim duyarlılığı (s). (Önerilen: 1.5 - 4.5)')
    group_phys.add_argument('--hmix', type=float, metavar='FLOAT', help='Karışım katmanı derinliği (m). (Önerilen: 40.0 - 100.0)')

    group_force = parser.add_argument_group(f"{Log.OKBLUE}Dış Zorlama Çarpanları (YAML Ezici){Log.ENDC}")
    group_force.add_argument('--volcanic', type=float, metavar='FLOAT', help='Volkanik sülfat soğutması çarpanı. (Önerilen: 0.7 - 1.3)')
    group_force.add_argument('--solar', type=float, metavar='FLOAT', help='Güneş döngüsü çarpanı. (Önerilen: 0.2 - 1.0)')
    group_force.add_argument('--ghg', type=float, metavar='FLOAT', help='Sera gazı çarpanı. (Önerilen: 0.9 - 1.1)')
    group_force.add_argument('--sulphate', type=float, metavar='FLOAT', help='Antropojenik aerosol çarpanı. (Önerilen: 0.4 - 1.7)')
    group_force.add_argument('--noise', type=float, metavar='FLOAT', help='Stokastik gürültü çarpanı. 0.0=Kapalı, 1.0=Açık')
    group_force.add_argument('--sinusoid_factor', type=float, metavar='FLOAT', help='Sinüzoidal zorlama çarpanı (0.0 veya 1.0).')
    group_force.add_argument('--sinusoid_period', type=float, metavar='FLOAT', help='Sinüzoidal zorlama periyodu (Yıl).')
    group_force.add_argument('--kappa', type=float, metavar='FLOAT', help='Derin okyanus dikey difüzyon katsayısı.')
    group_force.add_argument('--noise_seed', type=int, metavar='INT', help='Rastgele gürültü için seed değeri.')

    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args()

    config_mgr = ConfigManager(Path(args.config))
    ebm_params, forcing_config = config_mgr.load_config()

    overrides_applied = False
    
    # CLI argümanları YAML'dan okunan değerlerin üzerine yazılır
    if args.sens is not None: ebm_params.s = args.sens; overrides_applied = True
    if args.hmix is not None: ebm_params.Hmix = args.hmix; overrides_applied = True
    
    if args.volcanic is not None: forcing_config.volcanic_factor = args.volcanic; overrides_applied = True
    if args.solar is not None: forcing_config.solar_factor = args.solar; overrides_applied = True
    if args.ghg is not None: forcing_config.ghg_factor = args.ghg; overrides_applied = True
    if args.sulphate is not None: forcing_config.sulphate_factor = args.sulphate; overrides_applied = True
    if args.noise is not None: forcing_config.noise_factor = args.noise; overrides_applied = True
    if args.sinusoid_factor is not None: forcing_config.sinusoid_factor = args.sinusoid_factor; overrides_applied = True
    if args.sinusoid_period is not None: forcing_config.sinusoid_period = args.sinusoid_period; overrides_applied = True
    if args.kappa is not None: ebm_params.kappa = args.kappa; overrides_applied = True
    if args.noise_seed is not None: forcing_config.noise_seed = args.noise_seed; overrides_applied = True
    
    if overrides_applied:
        Log.info("Bazı parametreler terminal argümanları tarafından ezildi.")

    data_path = Path(args.data_dir)
    if not data_path.is_dir():
        Log.error(f"Veri dizini bulunamadı -> {data_path}\nLütfen 'data' adında bir klasör oluşturun ve CSV dosyalarını içine taşıyın.")

    run_pipeline(
        data_dir=data_path,
        output_prefix=args.output,
        ebm_params=ebm_params,
        config=forcing_config,
        export_fmt=args.format
    )

if __name__ == "__main__":
    main()