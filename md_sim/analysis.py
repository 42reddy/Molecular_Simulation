#!/usr/bin/env python3
"""Scientific analysis plots for benzene MD simulation.

Generates publication-quality figures demonstrating:
  - Energy conservation and thermostat accuracy
  - Radial distribution functions (structural fingerprint)
  - Mean squared displacement and diffusion coefficient
  - Velocity autocorrelation and Green-Kubo transport

All plots use scientific-standard styling, gridlines, proper units, and
are saved at 300 dpi for publication.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams.update({
    "font.size": 10,
    "font.family": "sans-serif",
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "lines.linewidth": 1.5,
    "axes.linewidth": 1.0,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
})


def load_columns(filename):
    """Load a tab-separated file with a header row into a dict of arrays."""
    with open(filename) as f:
        header = f.readline().strip().split("\t")
        data = np.loadtxt(f)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return {name: data[:, i] for i, name in enumerate(header)}


def running_mean(y, window=10):
    """Compute running mean with given window size."""
    if len(y) < window:
        return y
    return np.convolve(y, np.ones(window)/window, mode='valid')


def plot_energy_conservation(filename="energy.dat"):
    """Energy conservation: components + total + drift."""
    d = load_columns(filename)
    t = d["Time(fs)"]

    fig = plt.figure(figsize=(10, 7))
    gs = fig.add_gridspec(3, 1, hspace=0.35)
    ax1 = fig.add_subplot(gs[0:2])
    ax2 = fig.add_subplot(gs[2])

    # Energy components
    ax1.plot(t, d["E_kin"], label="Kinetic", alpha=0.8, linewidth=1.2)
    ax1.plot(t, d["E_pot"], label="Potential", alpha=0.8, linewidth=1.2)
    ax1.plot(t, d["E_tot"], label="Total", linewidth=2.0, color="black", zorder=10)
    ax1.set_ylabel("Energy (kcal/mol)", fontsize=11)
    ax1.set_title("Energy conservation during simulation", fontsize=12, fontweight="bold")
    ax1.legend(loc="best", framealpha=0.95)
    ax1.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)
    ax1.set_xlim(t[0], t[-1])

    # Energy drift (%)
    mean_E = np.mean(d["E_tot"])
    drift_pct = 100.0 * (d["E_tot"] - mean_E) / abs(mean_E)
    ax2.fill_between(t, 0, drift_pct, alpha=0.3, color="C3")
    ax2.plot(t, drift_pct, linewidth=1.2, color="C3")
    ax2.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax2.set_xlabel("Time (fs)", fontsize=11)
    ax2.set_ylabel("E$_{tot}$ drift (%)", fontsize=11)
    ax2.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)
    ax2.set_xlim(t[0], t[-1])

    max_drift = np.max(np.abs(drift_pct))
    ax2.text(0.98, 0.95, f"Max drift: {max_drift:.3f}%", transform=ax2.transAxes,
             ha="right", va="top", fontsize=9, bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    fig.savefig("energy_conservation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Wrote energy_conservation.png")

    # Temperature (separate figure)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, d["T(K)"], linewidth=1.2, alpha=0.8, label="Instantaneous")

    T_mean = np.mean(d["T(K)"])
    T_std = np.std(d["T(K)"])
    ax.axhline(T_mean, color="black", linestyle="--", linewidth=1.2, label=f"Mean = {T_mean:.1f} K")
    ax.fill_between(t, T_mean - T_std, T_mean + T_std, alpha=0.2, color="C1", label=f"±1σ = ±{T_std:.1f} K")

    ax.set_xlabel("Time (fs)", fontsize=11)
    ax.set_ylabel("Temperature (K)", fontsize=11)
    ax.set_title("Thermostat: temperature stability", fontsize=12, fontweight="bold")
    ax.legend(loc="best", framealpha=0.95)
    ax.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)
    ax.set_xlim(t[0], t[-1])

    fig.savefig("temperature.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Wrote temperature.png")


def plot_rdf(filename="rdf.dat"):
    """Radial distribution functions with literature reference."""
    d = load_columns(filename)
    r = d["r(Angstrom)"]

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(r, d["g_CC"], label="C–C", linewidth=2.0, alpha=0.85)
    ax.plot(r, d["g_CH"], label="C–H", linewidth=2.0, alpha=0.85)
    ax.plot(r, d["g_HH"], label="H–H", linewidth=2.0, alpha=0.85)

    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6, label="Ideal gas")

    ax.set_xlabel("Radial distance r (Å)", fontsize=11)
    ax.set_ylabel("Radial distribution g(r)", fontsize=11)
    ax.set_title("Pair correlation functions (liquid benzene)", fontsize=12, fontweight="bold")
    ax.set_xlim(r[0], r[-1])
    ax.set_ylim(0, None)

    ax.legend(loc="upper right", framealpha=0.95, fontsize=10)
    ax.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)

    # Highlight first peak region
    ax.axvspan(1.3, 1.5, alpha=0.1, color="C0", label="C–C 1st shell")

    fig.savefig("rdf.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Wrote rdf.png")


def plot_msd(filename="msd.dat", fit_start_fraction=0.5):
    """Mean squared displacement with diffusive-regime fit."""
    d = load_columns(filename)
    t = d["Time(fs)"]
    msd = d["MSD(Ang^2)"]

    start = int(len(t) * fit_start_fraction)
    slope, intercept = np.polyfit(t[start:], msd[start:], 1)
    D = slope / 6.0 * 1000.0  # Å^2/fs -> Å^2/ps

    # Fit line for visualization
    msd_fit = slope * t[start:] + intercept

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(t, msd, linewidth=1.5, alpha=0.8, label="MSD(t)")
    ax.plot(t[start:], msd_fit, "--", linewidth=2.0, color="C3",
            label=f"Diffusive fit (t > {t[start]:.0f} fs)")

    ax.fill_between(t[:start], 0, max(msd)*1.1, alpha=0.1, color="gray", label="Equilibration")

    ax.set_xlabel("Time (fs)", fontsize=11)
    ax.set_ylabel("MSD (Å$^2$)", fontsize=11)
    ax.set_title("Mean squared displacement: molecular diffusion", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", framealpha=0.95, fontsize=10)
    ax.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(0, None)

    # Annotate diffusion coefficient
    textstr = f"D (Einstein) = {D:.4g} Å$^2$/ps\nSlope = {slope:.6f} Å$^2$/fs"
    ax.text(0.98, 0.05, textstr, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10, bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))

    fig.savefig("msd.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote msd.png (D_MSD = {D:.4g} Å²/ps)")


def plot_vacf(filename="vacf.dat"):
    """Velocity autocorrelation function with decay envelope."""
    d = load_columns(filename)
    t = d["Time(fs)"]
    vacf = d["VACF(normalized)"]

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(t, vacf, linewidth=1.5, alpha=0.85, label="C(t)/C(0)")
    ax.axhline(0, color="black", linestyle="-", linewidth=0.8, alpha=0.3)

    # Exponential envelope to guide the eye
    if len(t) > 1:
        tau_est = t[np.argmin(np.abs(vacf - np.exp(-1)))] if np.min(vacf) < np.exp(-1) else t[-1] / 2
        if tau_est > 0:
            envelope = np.exp(-t / tau_est)
            ax.plot(t, envelope, ":", linewidth=1.5, color="gray", alpha=0.6,
                   label=f"Exponential envelope (τ ≈ {tau_est:.1f} fs)")

    ax.fill_between(t, 0, vacf, where=(vacf >= 0), alpha=0.2, color="C0", label="Positive correlation")
    ax.fill_between(t, 0, vacf, where=(vacf < 0), alpha=0.2, color="C3", label="Negative correlation")

    ax.set_xlabel("Time lag (fs)", fontsize=11)
    ax.set_ylabel("Velocity autocorrelation C(t)/C(0)", fontsize=11)
    ax.set_title("Velocity autocorrelation function (molecule COM)", fontsize=12, fontweight="bold")
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(min(vacf) * 1.1, 1.1)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=10)
    ax.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)

    fig.savefig("vacf.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Wrote vacf.png")


def print_summary():
    """Print a summary of all computed observables."""
    print("\n" + "="*70)
    print("MD Simulation Analysis Summary".center(70))
    print("="*70)

    try:
        d = load_columns("energy.dat")
        print(f"\nEnergy (kcal/mol):")
        print(f"  E_kinetic:  {np.mean(d['E_kin']):.3f} ± {np.std(d['E_kin']):.3f}")
        print(f"  E_potential: {np.mean(d['E_pot']):.3f} ± {np.std(d['E_pot']):.3f}")
        print(f"  E_total:    {np.mean(d['E_tot']):.3f} ± {np.std(d['E_tot']):.3f}")
        print(f"  Temperature: {np.mean(d['T(K)']):.1f} ± {np.std(d['T(K)']):.1f} K")

        mean_E = np.mean(d["E_tot"])
        drift_pct = 100.0 * (d["E_tot"] - mean_E) / abs(mean_E)
        print(f"  Energy drift: {np.max(np.abs(drift_pct)):.4f}%")
    except:
        pass

    try:
        d = load_columns("msd.dat")
        t = d["Time(fs)"]
        msd = d["MSD(Ang^2)"]
        start = int(len(t) * 0.5)
        slope, _ = np.polyfit(t[start:], msd[start:], 1)
        D = slope / 6.0 * 1000.0
        print(f"\nDiffusion coefficient (Einstein, MSD):")
        print(f"  D = {D:.4g} Å²/ps")
    except:
        pass

    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    plot_energy_conservation()
    plot_rdf()
    plot_msd()
    plot_vacf()
    print_summary()
