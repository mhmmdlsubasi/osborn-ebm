import pandas as pd
import matplotlib.pyplot as plt
import sys
from pathlib import Path

plt.rcParams.update({
    'font.family': 'serif',
    'axes.labelsize': 11,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'lines.linewidth': 1.5
})

OUT_DIR = Path("output")
PLOT_DIR = Path("plots")

def verify_files(file_list):
    for f in file_list:
        if not (OUT_DIR / f).exists():
            print(f"Hata: {f} bulunamadı. Önce run_pipeline.sh betiğini çalıştırın.", file=sys.stderr)
            sys.exit(1)

def plot_frequency_response():
    files = ['exp1_sin_5yr.csv', 'exp1_sin_30yr.csv', 'exp1_sin_100yr.csv']
    verify_files(files)
    df5, df30, df100 = [pd.read_csv(OUT_DIR / f) for f in files]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax1.plot(df30['Year'], df30['Forcing_Sinusoid_Wm2'], 'k--', label=r'Sinüzoidal Zorlama ($0.1725 W/m^2$)')
    ax1.set_ylabel('Radyatif Zorlama ($W/m^2$)')
    ax1.legend(loc='upper right')

    ax2.plot(df5['Year'], df5['Model_2Box_Temp_Anomaly_Raw_K'], label='T=5 Yıl (Yüksek Frekans)', color='#d62728')
    ax2.plot(df30['Year'], df30['Model_2Box_Temp_Anomaly_Raw_K'], label='T=30 Yıl (Orta Frekans)', color='#2ca02c')
    ax2.plot(df100['Year'], df100['Model_2Box_Temp_Anomaly_Raw_K'], label='T=100 Yıl (Düşük Frekans)', color='#1f77b4')
    ax2.set_ylabel('Sıcaklık Anomalisi (K)')
    ax2.set_xlabel('Yıl')
    ax2.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'fig1_frequency_response.pdf')
    plt.close()

def plot_stochastic_resonance():
    files = ['exp2_noise_shallow.csv', 'exp2_noise_deep.csv']
    verify_files(files)
    df_s, df_d = [pd.read_csv(OUT_DIR / f) for f in files]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df_s['Year'], df_s['Model_1Box_Temp_Anomaly_K'], label=r'$H_{mix} = 20m$ (Düşük $C_v$)', color='red', alpha=0.6, lw=1)
    ax.plot(df_d['Year'], df_d['Model_1Box_Temp_Anomaly_K'], label=r'$H_{mix} = 200m$ (Yüksek $C_v$)', color='blue', lw=1.5)
    ax.set_ylabel('Sıcaklık Anomalisi (K)')
    ax.set_xlabel('Yıl')
    ax.legend()

    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'fig2_stochastic_filter.pdf')
    plt.close()

def plot_degeneracy_with_residuals():
    files = ['exp3_best_fit.csv', 'exp4_low_sens.csv', 'exp4_high_sens.csv']
    verify_files(files)
    df_best, df_low, df_high = [pd.read_csv(OUT_DIR / f) for f in files]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [2, 1]}, sharex=True)

    ax1.plot(df_best['Year'], df_best['Obs_Temp_Anomaly_Smoothed_K'], 'k-', lw=2, label='HadCRUT3v Gözlemi')
    ax1.plot(df_best['Year'], df_best['Model_2Box_Temp_Anomaly_Smoothed_K'], 'b--', label=r'$s=2.2K$ (Optimal)')
    ax1.plot(df_low['Year'], df_low['Model_2Box_Temp_Anomaly_Smoothed_K'], 'g-.', label=r'$s=1.5K, SO_4 \downarrow, Vol \uparrow$')
    ax1.plot(df_high['Year'], df_high['Model_2Box_Temp_Anomaly_Smoothed_K'], 'r:', label=r'$s=4.5K, SO_4 \uparrow, GHG \downarrow$')
    ax1.set_ylabel('Sıcaklık Anomalisi (K)')
    ax1.legend()

    ax2.axhline(0, color='k', lw=1)
    ax2.plot(df_best['Year'], df_best['Model_2Box_Temp_Anomaly_Smoothed_K'] - df_best['Obs_Temp_Anomaly_Smoothed_K'], 'b--')
    ax2.plot(df_low['Year'], df_low['Model_2Box_Temp_Anomaly_Smoothed_K'] - df_low['Obs_Temp_Anomaly_Smoothed_K'], 'g-.')
    ax2.plot(df_high['Year'], df_high['Model_2Box_Temp_Anomaly_Smoothed_K'] - df_high['Obs_Temp_Anomaly_Smoothed_K'], 'r:')
    ax2.set_ylabel('Kalıntı (K)')
    ax2.set_xlabel('Yıl')
    ax2.set_ylim(-0.3, 0.3)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'fig3_degeneracy.pdf')
    plt.close()

def plot_attribution():
    files = ['exp3_best_fit.csv', 'exp5_natural_only.csv']
    verify_files(files)
    df_all, df_nat = [pd.read_csv(OUT_DIR / f) for f in files]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df_all['Year'], df_all['Obs_Temp_Anomaly_Smoothed_K'], 'k-', lw=2, label='HadCRUT3v Gözlemi')
    ax.plot(df_nat['Year'], df_nat['Model_2Box_Temp_Anomaly_Smoothed_K'], 'orange', lw=2, label=r'Sadece Doğal Zorlama (GHG=0, $SO_4=0$)')
    ax.fill_between(df_all['Year'], df_all['Obs_Temp_Anomaly_Smoothed_K'], df_nat['Model_2Box_Temp_Anomaly_Smoothed_K'],
                    where=(df_all['Obs_Temp_Anomaly_Smoothed_K'] > df_nat['Model_2Box_Temp_Anomaly_Smoothed_K']),
                    color='red', alpha=0.1, label='Antropojenik Isınma Katkısı')
    ax.set_ylabel('Sıcaklık Anomalisi (K)')
    ax.set_xlabel('Yıl')
    ax.legend(loc='upper left')

    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'fig4_attribution.pdf')
    plt.close()

def plot_isolated_forcings():
    files = ['exp6_ghg_only.csv', 'exp6_sulphate_only.csv', 'exp6_volcanic_only.csv', 'exp6_solar_only.csv']
    verify_files(files)
    df_ghg, df_sul, df_vol, df_sol = [pd.read_csv(OUT_DIR / f) for f in files]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axhline(0, color='black', lw=1)
    ax.plot(df_ghg['Year'], df_ghg['Model_2Box_Temp_Anomaly_Raw_K'], label='Sera Gazları (Pozitif)', color='#d62728')
    ax.plot(df_sul['Year'], df_sul['Model_2Box_Temp_Anomaly_Raw_K'], label='Sülfat Aerosolleri (Negatif)', color='#1f77b4')
    ax.plot(df_vol['Year'], df_vol['Model_2Box_Temp_Anomaly_Raw_K'], label='Volkanik (Şok Negatif)', color='gray', alpha=0.7)
    ax.plot(df_sol['Year'], df_sol['Model_2Box_Temp_Anomaly_Raw_K'], label='Solar (Periyodik)', color='#ff7f0e', alpha=0.8)
    ax.set_ylabel('Sıcaklık Anomalisi (K)')
    ax.set_xlabel('Yıl')
    ax.legend(loc='upper left')

    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'fig5_isolated_forcings.pdf')
    plt.close()

def plot_feedback_strength():
    files = ['exp7_ghg_s15.csv', 'exp6_ghg_only.csv', 'exp7_ghg_s45.csv']
    verify_files(files)
    df_s15, df_s30, df_s45 = [pd.read_csv(OUT_DIR / f) for f in files]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df_s15['Year'], df_s15['Model_2Box_Temp_Anomaly_Raw_K'], label=r'Zayıf Geri Besleme ($s=1.5 K$)', color='green', linestyle='-.')
    ax.plot(df_s30['Year'], df_s30['Model_2Box_Temp_Anomaly_Raw_K'], label=r'Orta Geri Besleme ($s=3.0 K$)', color='blue', linestyle='--')
    ax.plot(df_s45['Year'], df_s45['Model_2Box_Temp_Anomaly_Raw_K'], label=r'Güçlü Geri Besleme ($s=4.5 K$)', color='red', linestyle='-')
    ax.set_ylabel('Sıcaklık Anomalisi (K)')
    ax.set_xlabel('Yıl')
    ax.legend(loc='upper left')

    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'fig6_feedback_strength.pdf')
    plt.close()

def plot_ocean_diffusion():
    files = ['exp8_kappa_0.csv', 'exp3_best_fit.csv', 'exp8_kappa_2.csv']
    verify_files(files)
    df_k0, df_k1, df_k2 = [pd.read_csv(OUT_DIR / f) for f in files]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df_k0['Year'], df_k0['Model_2Box_Temp_Anomaly_Smoothed_K'], label=r'Difüzyon Yok ($\kappa=0.0$)', color='red')
    ax.plot(df_k1['Year'], df_k1['Model_2Box_Temp_Anomaly_Smoothed_K'], label=r'Normal Difüzyon ($\kappa=1.0$)', color='black', linestyle='--')
    ax.plot(df_k2['Year'], df_k2['Model_2Box_Temp_Anomaly_Smoothed_K'], label=r'Yüksek Difüzyon ($\kappa=2.0$)', color='blue')
    ax.set_ylabel('Sıcaklık Anomalisi (K)')
    ax.set_xlabel('Yıl')
    ax.legend(loc='upper left')

    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'fig7_ocean_diffusion.pdf')
    plt.close()

if __name__ == "__main__":
    plot_frequency_response()
    plot_stochastic_resonance()
    plot_degeneracy_with_residuals()
    plot_attribution()
    plot_isolated_forcings()
    plot_feedback_strength()
    plot_ocean_diffusion()