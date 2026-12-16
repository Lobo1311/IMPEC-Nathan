import matplotlib.pyplot as plt
import pandas as pd

eos = ["PengRobinsonParams", "SpycherPruess2003", "RedlichKwongParams", "RedlichKwongSoaveParams"]
name_map = {
    "PengRobinsonParams": "Peng-Robinson",
    "SpycherPruess2003": "Spycher-Pruess",
    "RedlichKwongParams": "Redlich-Kwong",
    "RedlichKwongSoaveParams": "Soave-Redlich-Kwong"
}
#eos = ["PengRobinson", "RedlichKwong", "SoaveRedlichKwong"]

times = [45000, 90000, 450000, 900000, 1800000]

for t in times:
    fig, ax = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
    for e in eos:
        df = pd.read_csv(f"impec_{e}_t_{t}s.csv")

        ax[0].plot(df["x_m"], df["z_CO2"], "-", label=name_map.get(e, e))
        ax[1].plot(df["x_m"], df["Sg"], "-")
        ax[2].plot(df["x_m"], df["pressure_Pa"] / 1e5, "-")

    ref = pd.read_csv(f"MRST_eCPA_results_t_{t}s.csv")
    ax[0].plot(ref["x_m"], ref["z_CO2"], "o", ms=3, label="MRST")
    ax[0].set_ylabel("$z_{CO_2}$")
    
    ax[1].plot(ref["x_m"], ref["Sg"], "o", ms=3)
    ax[1].set_ylabel("$S_g$")
    
    ax[2].plot(ref["x_m"], ref["pressure_Pa"] / 1e5, "o", ms=3)
    ax[2].set_ylabel("pressure [bar]")
    ax[2].set_xlabel("distance [m]")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend()
    fig.suptitle(f"1D IMPEC vs MRST eCPA, t = {t:.0f} s")
    fig.tight_layout()
    fig.savefig(f"eos_comparison_t_{t:.0f}.png", dpi=140)