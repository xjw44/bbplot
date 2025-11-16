import math 
import matplotlib.pyplot as plt
import os
import pandas as pd
from matplotlib.ticker import LogLocator
from matplotlib.ticker import FixedLocator
from matplotlib.ticker import LogLocator, LogFormatter
from matplotlib import rcParams
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.collections import PolyCollection
from matplotlib.transforms import Bbox
import itertools

# integrate diffusion
from scipy import integrate
import numpy as np
from decimal import Decimal

# plot tau_s 
from scipy.constants import hbar, electron_volt
import math
from scipy.constants import Boltzmann

import sys
# sys.path.append('/central/home/xjw/workdir/qkid/PAA-KIPM-vna-mb/eff')

# from pathlib import Path

# # Path to the directory where this script lives
# here = Path(__file__).resolve().parent

# # Append ../res and ../mb relative to the script’s parent folder
# sys.path.append(str(here.parent / "eff"))

# from effEq import *
# from config.eff_config import *

rcParams.update({'font.size': 20})

import numpy as np
from scipy.constants import h, c, k, e
WIEN_b_umK = 2898.0           # μm·K
KB_eV = k / e    # Boltzmann constant in eV/K
h_eVs = h / e          # Planck constant in eV·s
hc_eVm = h_eVs * c     # hc in eV·m
kb_eV   = k / e          # eV/K

def N_gamma_eV(E_gamma_eV, T, epsilon=1.0):
    """
    N(E_gamma, T) using energy in eV.
    """
    E_gamma_J = E_gamma_eV * e  # convert eV -> J
    return epsilon * (2 * E_gamma_eV**2) / ((h/e)**3 * c**2) / (np.exp(E_gamma_J / (k * T)) - 1)

def n_gamma_norm(E_eV, T_K, epsilon=1.0):
    """
    Normalized version of n_gamma(), scaled so that its maximum = 1.
    """
    N = N_gamma_eV(E_eV, T_K, epsilon)
    maxN = np.max(N)
    return N / maxN

def lambda_um_to_E_eV(lambda_um):
    """Convert wavelength in µm to photon energy in eV."""
    lam_m = lambda_um * 1e-6
    return hc_eVm / lam_m

def bb_spec_plot(plot_dir):
    n_x = 1
    n_y = 2
    fig, axs = plt.subplots(n_x, n_y, figsize=(8*n_y, 6*n_x))
    axs = axs.flatten()

    x_labels = [
        r"$E_{\gamma}$ (eV)",
    ]
    y_labels = [
        r'Normalized N ($\mathrm{eV^{-1}m^{-2}s^{-1}}$)',
    ]

    # --- energy range: 0 to 2 eV ---
    E = np.linspace(1e-6, 0.2, 1000)  # avoid exactly 0 to dodge division issues
    E_med = np.linspace(1e-5, 1e-2, 1000)  # avoid exactly 0 to dodge division issues
    E_small = np.linspace(1e-6, 1e-3, 1000)  # avoid exactly 0 to dodge division issues
    temp_list = [0.015, 0.25, 1.0, 4.0, 50.0, 300.0]
    E_line_eV = 360e-6   # 360 μeV 2delta al
    e_list = [E_small, E_small, E_small, E_med, E, E, E]
    power_pos = [5*1e-6, 5*1e-5, 5*1e-4, 5*1e-3, 5*1e-2, 5*1e-1]
    label_list  = ["15 mK", "250 mK", "1 K", "4 K", "50 K", "300 K"]
    # Example: use matplotlib default color cycle
    color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
    color_iter = itertools.cycle(color_cycle)

    for T, label, E_arr, pos, color in zip(temp_list, label_list, e_list, power_pos, color_iter): 
        # 1. Compute normalized spectrum
        y = n_gamma_norm(E_arr, T)
        # 2. Compute integrated power (total flux)
        P_eV, P_W = bb_power_eV_per_s_per_m2(T, Emin_eV=E_arr.min(), Emax_eV=E_arr.max(), n_E=4000, debug=True)

        # 3. Plot curve
        axs[0].plot(E_arr, y, label=label, color=color)

        # 4. Place annotation ON the curve
        # Find a good x-point for the label (middle of the energy range)
        # axs[0].text(pos, 0., rf"{P_eV:.2e} eV/s/m$^2$", ha='left',
        #     va='bottom', alpha=0.8, rotation=90, rotation_mode='anchor', color=color)

    axs[0].axvline(E_line_eV, color='k', linestyle='--', linewidth=1.5, alpha=0.7, label='0.36 meV')

    # ------------------------------
    # Wavelengths of interest (µm)
    # ------------------------------
    lambda_list = np.array([10, 100, 1000, 1e4])   # µm

    # Convert all to energies
    E_lines = lambda_um_to_E_eV(lambda_list)     # eV

    # ------------------------------
    # Plot vertical lines on axs[0]
    # ------------------------------
    for lam, E_eV in zip(lambda_list, E_lines):
        axs[0].axvline(E_eV, linestyle='--', color='cyan', linewidth=1.2, alpha=0.6)
        axs[0].text(E_eV, axs[0].get_ylim()[1] * 0.9, rf"{lam:g} $\mu$m", rotation=90,
            ha='right', va='top')

    axs[0].set_xlim(1e-6, 1e0)
    # --- Axis labels, grids, legends ---
    for i, label in enumerate(x_labels):
        axs[i].set_xlabel(label)
        axs[i].set_ylabel(y_labels[i])
        axs[i].grid(True)
        axs[i].set_xscale('log')
        axs[i].xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10), numticks=100))
        # axs[i].set_yscale('log')
        # axs[i].yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10), numticks=100))

    for ax in [axs[0]]:
        ax.legend()

    # ----------------------------
    # TOP AXIS: convert E → T
    # ----------------------------
    def E_to_T(E_eV):
        return E_eV / KB_eV

    def T_to_E(T_K):
        return T_K * KB_eV

    ax_top = axs[0].secondary_xaxis('top', functions=(E_to_T, T_to_E))
    ax_top.set_xlabel("Equivalent photon temperature (K)")

    # optional: control top tick spacing
    ax_top.set_xscale('log')
    ax_top.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10), numticks=100))

    # ---------------------------------------------------------
    # SECOND BOTTOM AXIS = FREQUENCY via  E = h f
    # ---------------------------------------------------------
    def E_to_f(E_eV):
        return E_eV / h_eVs        # Hz

    def f_to_E(freq_Hz):
        return freq_Hz * h_eVs     # eV

    ax_freq = axs[0].secondary_xaxis("bottom", functions=(E_to_f, f_to_E))
    ax_freq.set_xlabel("Photon frequency  $f$  (Hz)")

    # Optional: convert Hz → GHz for nice ticks
    ax_freq.set_xscale("log")
    ax_freq.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10), numticks=100))

    # Shift the frequency axis downward to avoid overlap
    ax_freq.spines["bottom"].set_position(("outward", 60))   # adjust 35–70 pixels as needed

    # Now that all axes/spines/labels are created, set margins
    # fig.subplots_adjust(top=0.25, bottom=0.22, left=0.10, right=0.98)

    # Save figure
    save_dir = os.path.dirname(f"{plot_dir}")
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    fig.savefig(plot_dir + ".pdf", dpi=300, bbox_inches='tight')
    fig.savefig(plot_dir + ".png", dpi=300, bbox_inches='tight')
    plt.close(fig)

    save_each_axes(fig, axs, plot_dir)

def save_each_axes(fig, axs, out_dir, prefix="subplot", dpi=300, pad_frac=0.02,
                   include_outside_legend=True):
    """
    Save each Axes from an existing figure by cropping the figure canvas
    to that Axes' (and legend's) tight bounding box.

    Works with lines, fill_between (PolyCollection), images, etc.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    axs : array-like of Axes
    out_dir : str
    prefix : str
    dpi : int
    pad_frac : float
        Extra fractional padding around the axes bbox.
    include_outside_legend : bool
        If True, expand bbox to include legend even if it's outside the axes.
    """
    os.makedirs(out_dir, exist_ok=True)
    axs = np.ravel(axs)

    # Ensure tightbbox values are up-to-date
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    for i, ax in enumerate(axs):
        bbox = ax.get_tightbbox(renderer)

        # Optionally include legend box if placed outside the axes
        leg = ax.get_legend()
        if include_outside_legend and leg is not None:
            leg_bbox = leg.get_window_extent(renderer)
            bbox = Bbox.union([bbox, leg_bbox])

        # Convert from pixels to inches and add a little padding
        bbox_in = bbox.transformed(fig.dpi_scale_trans.inverted())
        bbox_in = bbox_in.expanded(1 + pad_frac, 1 + pad_frac)

        out = os.path.join(out_dir, f"{prefix}_{i}.png")
        out_pdf = os.path.join(out_dir, f"{prefix}_{i}.pdf")
        fig.savefig(out, dpi=dpi, bbox_inches=bbox_in)
        fig.savefig(out_pdf, dpi=dpi, bbox_inches=bbox_in)
        print(f"Saved {out}")

def photon_properties(E_eV):
    """
    Given photon energy E_eV (in eV), return:
        - Temperature (K)
        - Wavelength (microns)
        - Frequency (Hz)
    """

    # Temperature: E = kB T
    T_K = E_eV / kb_eV

    # Frequency: E = h f
    f_Hz = E_eV / h_eVs

    # Wavelength: E = hc / λ
    lambda_um = (hc_eVm / E_eV) * 1e6   # meters → microns

    return T_K, lambda_um, f_Hz

def describe_photon(E_eV):
    T, lam, f = photon_properties(E_eV)
    print(f"Photon energy: {E_eV:.3g} eV")
    print(f"  Temperature: {T:.4g} K")
    print(f"  Wavelength:  {lam:.4g} µm")
    print(f"  Frequency:   {f:.4g} Hz")

def blackbody_peak(T_K, debug=False):
    """
    Compute the blackbody peak wavelength, frequency, energy, and equivalent temperature.
    
    Parameters
    ----------
    T_K : float
        Temperature in Kelvin.
    debug : bool
        If True, print detailed intermediate output.
    
    Returns
    -------
    lambda_peak_um : float
        Peak wavelength in microns.
    f_peak_Hz : float
        Peak frequency in Hz.
    E_peak_eV : float
        Peak photon energy in eV.
    T_K : float
        Input temperature (returned for convenience).
    """

    # peak wavelength via Wien's displacement law
    lambda_peak_um = WIEN_b_umK / T_K       # in microns
    lambda_peak_m  = lambda_peak_um * 1e-6  # convert to meters

    # peak frequency
    f_peak_Hz = c / lambda_peak_m

    # peak energy (E = h f)
    E_peak_eV = h_eVs * f_peak_Hz

    # equivalent temperature
    T_peak_K = E_peak_eV / kb_eV

    if debug:
        print("----- DEBUG: blackbody_peak -----")
        print(f"Input T = {T_K:.6g} K")
        print(f"λ_peak = {lambda_peak_um:.6g} µm")
        print(f"f_peak = {f_peak_Hz:.6g} Hz")
        print(f"E_peak = {E_peak_eV:.6g} eV")
        print(f"T_peak = {T_peak_K:.6g} K")
        print("---------------------------------")

    return lambda_peak_um, f_peak_Hz, E_peak_eV, T_peak_K

def bb_power_eV_per_s_per_m2(T, epsilon=1.0,
                             Emin_eV=1e-6, Emax_eV=10.0,
                             n_E=5000, debug=False):
    """
    Integrate N_gamma_eV(E, T) * E dE to get total power in eV/s/m^2.

    Parameters
    ----------
    T : float
        Temperature in K.
    epsilon : float
        Emissivity.
    Emin_eV, Emax_eV : float
        Integration limits in eV.
    n_E : int
        Number of energy grid points.
    debug : bool
        If True, print intermediate info.

    Returns
    -------
    P_eV : float
        Total power per unit area in eV/s/m^2.
    """
    # Use log-spaced grid for better coverage of many decades
    E = np.logspace(np.log10(Emin_eV), np.log10(Emax_eV), n_E)
    N = N_gamma_eV(E, T, epsilon=epsilon)       # photons / (s·m^2·eV)
    integrand = N * E                           # eV * photons/(s·m^2·eV) = eV/s/m^2 per bin
    P_eV = np.trapz(integrand, E)              # integrate over eV

    if debug:
        # convert eV/s/m^2 → W/m^2
        P_W = P_eV * e          # multiply by electron charge to get Joules

        print("---- DEBUG: bb_power_eV_per_s_per_m2 ----")
        print(f"T = {T} K, epsilon = {epsilon}")
        print(f"E range = [{Emin_eV:.2e}, {Emax_eV:.2e}] eV")

        print(f"P ≈ {P_eV:.4e}  eV/s/m^2")
        print(f"P ≈ {P_W:.4e}   W/m^2")     # NEW LINE

        print("----------------------------------------")

    return P_eV, P_W