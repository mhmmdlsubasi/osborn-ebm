import subprocess
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import shutil
from pathlib import Path

plt.rcParams.update({
    'font.family': 'serif',
    'axes.labelsize': 11,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'lines.linewidth': 1.5
})

SRC_DIR = Path("src")
OUT_DIR = Path("output")
PLOT_DIR = Path("plots")
TMP_DIR = OUT_DIR / "temp_analysis"

def run_model(args, output_name):
    cmd = ["python3", str(SRC_DIR / "climate_model.py")] + args + ["-c", "config/config.yaml", "-o", str(TMP_DIR / output_name), "-f", "csv"]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return pd.read_csv(TMP_DIR / f"{output_name}.csv")

def calculate_rmse(predictions, observations):
    mask = ~np.isnan(observations) & ~np.isnan(predictions)
    return np.sqrt(np.mean((predictions[mask] - observations[mask])**2))

def experiment_monte_carlo(n_runs=100):
    results = []
    base_year = None
    obs_temp = None

    for seed in range(1, n_runs + 1):
        df = run_model(["--noise", "1.0", "--noise_seed", str(seed)], f"mc_seed_{seed}")
        if base_year is None:
            base_year = df['Year']
            obs_temp = df['Obs_Temp_Anomaly_Smoothed_K']
        results.append(df['Model_2Box_Temp_Anomaly_Smoothed_K'].values)

    results_matrix = np.array(results)
    mean_temp = np.mean(results_matrix, axis=0)
    std_temp = np.std(results_matrix, axis=0)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(base_year, obs_temp, 'k-', lw=2, label='HadCRUT3v Gözlemi')
    ax.plot(base_year, mean_temp, 'b-', lw=1.5, label=f'Model Ortalaması (n={n_runs})')
    ax.fill_between(base_year, mean_temp - 2*std_temp, mean_temp + 2*std_temp,
                    color='blue', alpha=0.2, label=r'95% Güven Aralığı ($\pm 2\sigma$)')

    ax.set_ylabel('Sıcaklık Anomalisi (K)')
    ax.set_xlabel('Yıl')
    ax.legend(loc='upper left')

    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'fig_advanced_monte_carlo.pdf')
    plt.close()

def experiment_sensitivity_scan():
    s_values = np.arange(1.0, 5.25, 0.25)
    rmse_values = []

    for s in s_values:
        df = run_model(["--sens", str(s)], f"scan_s_{s}")
        rmse = calculate_rmse(df['Model_2Box_Temp_Anomaly_Smoothed_K'].values,
                              df['Obs_Temp_Anomaly_Smoothed_K'].values)
        rmse_values.append(rmse)

    optimal_s = s_values[np.argmin(rmse_values)]
    min_rmse = np.min(rmse_values)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(s_values, rmse_values, 'k-o', lw=1.5, markersize=4)
    ax.axvline(optimal_s, color='r', linestyle='--', label=f'Optimal $s={optimal_s}$ K (RMSE={min_rmse:.3f})')

    ax.set_ylabel('RMSE (K)')
    ax.set_xlabel('İklim Duyarlılığı Parametresi ($s$)')
    ax.legend()

    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'fig_advanced_rmse_scan.pdf')
    plt.close()

if __name__ == "__main__":
    if not (SRC_DIR / "climate_model.py").exists():
        print("Hata: climate_model.py src dizininde bulunamadı.", file=sys.stderr)
        sys.exit(1)

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(exist_ok=True)
    
    try:
        experiment_monte_carlo(n_runs=100)
        experiment_sensitivity_scan()
    finally:
        if TMP_DIR.exists():
            shutil.rmtree(TMP_DIR)