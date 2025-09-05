#!/usr/bin/env python3
"""
idensity.py — Options-implied terminal density (risk-neutral) from a single options chain.

Pipeline:
  1) Forward/discount via spread-weighted put–call parity
  2) Data-driven microstructure filters (quantile rules)
  3) SVI smile calibration (fallback: cubic spline)
  4) Black-76 call curve + Breeden–Litzenberger (2nd derivative) for PDF
  5) Bucket probabilities + diagnostics; optional PNG charts

Usage (Windows PowerShell example):
  python idensity.py --csv "C:\path\to\your_chain.csv" --snapshot 2025-09-03 --expiry 2025-12-31 ^
    --bucket-width 200 --outdir artifacts --save-plots

CSV required columns (case-insensitive): type, strike, bid, ask, [mid], iv, [delta]
- type: "Call" or "Put"
- mid is optional; computed as (bid+ask)/2 if missing
- iv may be %; delta may be % or decimal (auto-normalized)
"""
import argparse
import math
import os
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit

# Only needed if --save-plots is used
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


@dataclass
class ParityResult:
    F: float
    DF: float
    r: float
    paired: pd.DataFrame


@dataclass
class FilterInfo:
    spread_cut: float
    delta_band: Tuple[float, float]
    k_max: float
    w_band: Tuple[float, float]
    used: int


def to_float(x):
    try:
        if pd.isna(x):
            return np.nan
        s = str(x).replace(",", "").replace("$", "").replace("%", "").strip()
        if s in ["", "-", "—", "NaN", "nan", "unch"]:
            return np.nan
        return float(s)
    except Exception:
        return np.nan


def load_chain(csv_path: str) -> pd.DataFrame:
    df0 = pd.read_csv(csv_path)
    df0.columns = [c.strip().lower().replace(" ", "_") for c in df0.columns]
    if "mid" not in df0.columns and {"bid", "ask"}.issubset(df0.columns):
        df0["mid"] = (df0["bid"].map(to_float) + df0["ask"].map(to_float)) / 2.0
    for col in ["strike", "bid", "ask", "mid", "iv", "delta"]:
        if col in df0.columns:
            df0[col] = df0[col].map(to_float)
    df0 = df0[(df0["type"].isin(["Call", "Put"])) & np.isfinite(df0["strike"])].copy()
    df0["spr_frac"] = (df0["ask"] - df0["bid"]) / df0["mid"]
    return df0


def time_to_expiry(snapshot: str, expiry: str) -> float:
    snap_dt = datetime.fromisoformat(snapshot)
    exp_dt = datetime.fromisoformat(expiry)
    return max(0.0, (exp_dt - snap_dt).days / 365.0)


def parity_forward_df(df: pd.DataFrame, T: float) -> ParityResult:
    paired = df[(df["bid"] > 0) & (df["ask"] > 0) & (df["ask"] > df["bid"]) & (df["mid"] > 0)].pivot_table(
        index="strike", columns="type", values="mid", aggfunc="median"
    ).reset_index()
    paired.rename(columns={"Call": "call_mid", "Put": "put_mid"}, inplace=True)
    paired = paired.dropna(subset=["call_mid", "put_mid"]).copy()
    spr_c = df[df["type"] == "Call"].groupby("strike")["spr_frac"].median()
    spr_p = df[df["type"] == "Put"].groupby("strike")["spr_frac"].median()
    paired["spr_c"] = paired["strike"].map(spr_c)
    paired["spr_p"] = paired["strike"].map(spr_p)
    paired["w"] = 1.0 / np.maximum(1e-6, (paired["spr_c"].fillna(0.3) + paired["spr_p"].fillna(0.3)) ** 2)

    K = paired["strike"].values
    y = (paired["call_mid"] - paired["put_mid"]).values
    X = np.vstack([np.ones_like(K), K]).T
    W = np.diag(paired["w"].values)
    alpha, beta = (np.linalg.inv(X.T @ W @ X) @ (X.T @ W @ y))
    DF = max(1e-6, min(1.0, -float(beta)))
    F = float(alpha) / DF
    r = -math.log(DF) / T if T > 0 else 0.0
    return ParityResult(F=F, DF=DF, r=r, paired=paired)


def apply_data_driven_filters(df: pd.DataFrame, F: float, T: float):
    df = df.copy()
    df = df[(df["bid"] > 0) & (df["ask"] > 0) & (df["ask"] > df["bid"]) & (df["mid"] > 0) & np.isfinite(df["iv"])]
    df["k"] = np.log(df["strike"] / F)

    # OTM only
    m_puts = (df["type"] == "Put") & (df["strike"] < F)
    m_calls = (df["type"] == "Call") & (df["strike"] > F)
    df = df[m_puts | m_calls].copy()

    # Relative spread cutoff (80th pct, clamped to [5%, 30%])
    spread_cut = float(np.nanpercentile(df["spr_frac"], 80))
    spread_cut = min(0.30, max(0.05, spread_cut))

    # Delta band (auto normalize % to decimal)
    if "delta" in df.columns and df["delta"].notna().any():
        if df["delta"].abs().max() > 1.5:
            df["delta"] = df["delta"] / 100.0
        d_lo = float(df["delta"].abs().quantile(0.025))
        d_hi = float(df["delta"].abs().quantile(0.975))
        d_lo = max(0.01, min(0.1, d_lo))
        d_hi = min(0.99, max(0.9, d_hi))
    else:
        d_lo, d_hi = 0.05, 0.95

    # Moneyness window from good-liquidity quotes
    good = df[df["spr_frac"] <= spread_cut].copy()
    abs_k = good["k"].abs().dropna().values
    k_max = float(np.nanpercentile(abs_k, 90)) if len(abs_k) else 0.18
    k_max = max(0.06, min(0.18, k_max))

    # Variance outliers
    sigma = (df["iv"] / 100.0).clip(1e-6, 5.0)
    w = (sigma ** 2) * T
    w_lo = float(np.nanpercentile(w, 1))
    w_hi = float(np.nanpercentile(w, 99))

    keep = (
        (df["spr_frac"] <= spread_cut) &
        (df["k"].abs() <= k_max) &
        (w >= w_lo) & (w <= w_hi) &
        (df["delta"].abs().between(d_lo, d_hi) if "delta" in df.columns else True)
    )
    out = df[keep].copy()
    out["sigma"] = (out["iv"] / 100.0).clip(1e-6, 5.0)
    out["w"] = (out["sigma"] ** 2) * T
    info = FilterInfo(spread_cut=spread_cut, delta_band=(d_lo, d_hi), k_max=k_max, w_band=(w_lo, w_hi), used=len(out))
    return out, info


def fit_w_of_k(df_best: pd.DataFrame):
    k_data = df_best["k"].values
    w_data = df_best["w"].values
    sigma_y = df_best["spr_frac"].values + 1e-6

    def svi(k, a, b, rho, m, sigma):
        return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))

    a0 = max(1e-6, float(np.median(w_data)) * 0.5)
    p0 = [a0, 0.1, -0.2, 0.0, 0.2]
    bounds = ([0.0, 0.0, -0.999, -1.5, 1e-6], [1.0, 5.0, 0.999, 1.5, 5.0])

    try:
        popt, _ = curve_fit(svi, k_data, w_data, p0=p0, bounds=bounds, sigma=sigma_y, absolute_sigma=True, maxfev=60000)
        a, b, rho, m, sig = popt
        def w_of_k(k):
            return np.maximum(1e-8, svi(k, a, b, rho, m, sig))
        used = "SVI"
    except Exception:
        best_s, best_score, best_spl = None, float("inf"), None
        for c in [0.001, 0.002, 0.005, 0.01, 0.02]:
            s_val = c * len(k_data)
            spl = UnivariateSpline(k_data, w_data, s=s_val, k=3)
            resid = w_data - spl(k_data)
            score = float(np.mean((resid / sigma_y) ** 2))
            if score < best_score:
                best_score, best_s, best_spl = score, s_val, spl
        spl_w = best_spl if best_spl is not None else UnivariateSpline(k_data, w_data, s=0.005 * len(k_data), k=3)
        def w_of_k(k):
            return np.maximum(1e-8, spl_w(k))
        used = "Spline"
    return w_of_k, used


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_call_df(F: float, K: float, T: float, sigma: float, DF: float) -> float:
    if sigma <= 0 or T <= 0:
        return DF * max(F - K, 0.0)
    v = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * v * v) / v
    d2 = d1 - v
    return DF * (F * norm_cdf(d1) - K * norm_cdf(d2))


def build_density(F: float, DF: float, r: float, T: float, w_of_k, k_max: float):
    import numpy as np
    from scipy.interpolate import UnivariateSpline
    K_lo = int(F * math.exp(-1.2 * k_max) // 5 * 5)
    K_hi = int(F * math.exp(1.2 * k_max) // 5 * 5)
    K_lo = max(2000, K_lo)
    K_hi = min(9000, K_hi)
    K_grid = np.arange(K_lo, K_hi + 1, 5)
    sigma_grid = np.sqrt(w_of_k(np.log(K_grid / F)) / T).clip(1e-6, 5.0)
    C_grid = np.array([bs_call_df(F, K, T, s, DF) for K, s in zip(K_grid, sigma_grid)])
    cands = [1e-8, 5e-8, 1e-7, 5e-7, 1e-6, 5e-6]
    best_s, best_neg = None, float("inf")
    for s in cands:
        splC = UnivariateSpline(K_grid, C_grid, s=s, k=3)
        d2 = splC.derivative(n=2)(K_grid)
        pdf = math.exp(r * T) * d2
        neg = float(np.trapz(np.maximum(-pdf, 0.0), K_grid))
        if neg < best_neg:
            best_neg, best_s = neg, s
    splC = UnivariateSpline(K_grid, C_grid, s=best_s, k=3)
    K_dense = np.linspace(K_grid.min(), K_grid.max(), 6001)
    d2 = splC.derivative(n=2)(K_dense)
    fK = np.maximum(0.0, math.exp(r * T) * d2)
    mass = float(np.trapz(fK, K_dense))
    if mass > 0:
        fK /= mass
    return K_dense, fK, best_s, best_neg


def cdf_from_pdf(K, f):
    c = np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1]) / 2 * (K[1:] - K[:-1]))])
    return np.clip(c, 0, 1)


def bucket_table(F: float, K, f, width: int = 200) -> pd.DataFrame:
    c = cdf_from_pdf(K, f)
    base = width * int(math.floor(F / width))
    edges = [base + width * i for i in range(-4, 6)]
    def prob(a, b):
        Fa = float(np.interp(a, K, c, left=0.0, right=1.0))
        Fb = float(np.interp(b, K, c, left=0.0, right=1.0))
        return max(0.0, Fb - Fa)
    labs = [f"{int(lo)}–{int(hi-1)}" for lo, hi in zip(edges[:-1], edges[1:])]
    probs = [prob(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])]
    return pd.DataFrame({"Bracket": labs, "Probability": probs})


def save_plots(outdir: str, df_raw: pd.DataFrame, filt_info: FilterInfo,
               df_best: pd.DataFrame, w_of_k, K_dense, fK, buckets: pd.DataFrame):
    os.makedirs(outdir, exist_ok=True)

    # 1) Relative spread histogram
    fig, ax = plt.subplots()
    df_raw.loc[(df_raw["spr_frac"].notna()) & (df_raw["spr_frac"] < 1.0), "spr_frac"].hist(bins=40, ax=ax)
    ax.axvline(filt_info.spread_cut, linestyle="--")
    ax.set_title("Relative spread distribution & cutoff")
    ax.set_xlabel("(ask - bid) / mid")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "spread_hist.png"), dpi=150)
    plt.close(fig)

    # 2) Smile plot (w(k) vs k)
    fig, ax = plt.subplots()
    ax.scatter(df_best["k"], df_best["w"], s=8, alpha=0.6, label="Kept quotes")
    ks = np.linspace(-filt_info.k_max, filt_info.k_max, 400)
    ax.plot(ks, w_of_k(ks), lw=1.5, label="Smile fit")
    ax.set_title("Total variance smile")
    ax.set_xlabel("k = ln(K/F)")
    ax.set_ylabel("w(k) = σ² T")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "smile.png"), dpi=150)
    plt.close(fig)

    # 3) Terminal PDF
    fig, ax = plt.subplots()
    ax.plot(K_dense, fK, lw=1.5, label="PDF")
    ax.set_title("Terminal PDF")
    ax.set_xlabel("Terminal level")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "pdf.png"), dpi=150)
    plt.close(fig)

    # 4) Buckets bar
    fig, ax = plt.subplots()
    ax.bar(buckets["Bracket"], buckets["Probability"])
    ax.set_title("Bucket probabilities")
    ax.set_xticklabels(buckets["Bracket"], rotation=45, ha="right")
    ax.set_ylabel("Probability")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "buckets.png"), dpi=150)
    plt.close(fig)


