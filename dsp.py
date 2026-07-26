"""
DSP feature engine for stock prediction.

Every feature here is CAUSAL: the value at time t uses only data up to t.
This matters more than anything else — zero-phase tricks like filtfilt or
full-series wavelet reconstruction look amazing on a chart and are useless
for prediction because they leak the future.
"""
import numpy as np
import pandas as pd
from scipy import signal as sig
import pywt


# ---------------------------------------------------------------- Kalman ---

def kalman_trend(logp: np.ndarray, q_level=1e-5, q_slope=1e-7, r=1e-4):
    """Local linear trend Kalman filter on log price.

    State: [level, slope]. Returns (level, slope, innovation) arrays.
    The slope is the instantaneous estimated drift per day; innovation is the
    normalized one-step prediction error (a mean-reversion / surprise signal).
    """
    n = len(logp)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.diag([q_level, q_slope])
    R = np.array([[r]])

    x = np.array([logp[0], 0.0])
    P = np.eye(2) * 1e-2

    level = np.empty(n)
    slope = np.empty(n)
    innov = np.empty(n)

    for t in range(n):
        # predict
        x = F @ x
        P = F @ P @ F.T + Q
        # update
        y = logp[t] - (H @ x)[0]
        S = (H @ P @ H.T + R)[0, 0]
        K = (P @ H.T / S).ravel()
        x = x + K * y
        P = (np.eye(2) - np.outer(K, H)) @ P
        level[t] = x[0]
        slope[t] = x[1]
        innov[t] = y / np.sqrt(S)

    return level, slope, innov


def kalman_forecast(logp: np.ndarray, horizon: int, **kw):
    """Extrapolate the Kalman state `horizon` steps ahead.

    Returns (mean, std) arrays of length `horizon` in log-price space.
    """
    q_level = kw.get("q_level", 1e-5)
    q_slope = kw.get("q_slope", 1e-7)
    r = kw.get("r", 1e-4)
    n = len(logp)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.diag([q_level, q_slope])
    R = np.array([[r]])
    x = np.array([logp[0], 0.0])
    P = np.eye(2) * 1e-2
    for t in range(n):
        x = F @ x
        P = F @ P @ F.T + Q
        y = logp[t] - (H @ x)[0]
        S = (H @ P @ H.T + R)[0, 0]
        K = (P @ H.T / S).ravel()
        x = x + K * y
        P = (np.eye(2) - np.outer(K, H)) @ P

    mean = np.empty(horizon)
    std = np.empty(horizon)
    for h in range(horizon):
        x = F @ x
        P = F @ P @ F.T + Q
        mean[h] = x[0]
        std[h] = np.sqrt(P[0, 0])
    return mean, std


# --------------------------------------------------------------- Filters ---

def butterworth_trend(x: np.ndarray, cutoff_days=40, order=3):
    """Causal Butterworth low-pass (lfilter, NOT filtfilt).

    cutoff_days = period above which cycles pass. Group delay is nonzero
    (that's the price of causality) — we use the *slope* of the output,
    which is still informative about the current trend regime.
    """
    wn = 2.0 / cutoff_days  # normalized cutoff (Nyquist = 0.5 cycles/day)
    b, a = sig.butter(order, wn)
    zi = sig.lfilter_zi(b, a) * x[0]
    y, _ = sig.lfilter(b, a, x, zi=zi)
    return y


def butterworth_bandpass(x: np.ndarray, low_days=10, high_days=60, order=2):
    """Causal band-pass isolating cycles between low_days and high_days."""
    wn = [2.0 / high_days, 2.0 / low_days]
    b, a = sig.butter(order, wn, btype="band")
    zi = sig.lfilter_zi(b, a) * 0.0
    y, _ = sig.lfilter(b, a, x - x[0], zi=zi)
    return y


# ------------------------------------------------------------------- FFT ---

def fft_cycle_features(logp: np.ndarray, window=128, min_period=8, max_period=64):
    """Rolling-window FFT on detrended log price.

    For each t (using only the trailing `window` bars): find the dominant
    cycle period and current phase; emit the predicted next-step change of
    that cycle component ("cycle impulse").
    Returns (period, phase_cos, cycle_impulse) arrays with NaN warmup.
    """
    n = len(logp)
    period = np.full(n, np.nan)
    phase_cos = np.full(n, np.nan)
    impulse = np.full(n, np.nan)
    freqs = np.fft.rfftfreq(window)
    valid = (freqs > 0) & (1.0 / np.maximum(freqs, 1e-12) >= min_period) \
            & (1.0 / np.maximum(freqs, 1e-12) <= max_period)
    t_axis = np.arange(window)

    for t in range(window, n):
        seg = logp[t - window:t]
        # remove linear trend so low-frequency drift doesn't dominate
        coef = np.polyfit(t_axis, seg, 1)
        resid = seg - np.polyval(coef, t_axis)
        spec = np.fft.rfft(resid * np.hanning(window))
        mag = np.abs(spec)
        mag[~valid] = 0.0
        k = int(np.argmax(mag))
        if mag[k] == 0:
            continue
        p = 1.0 / freqs[k]
        amp = 2.0 * mag[k] / window
        ph = np.angle(spec[k])
        # cycle value at bar `window-1+dt` of the segment: amp*cos(2πf·t + ph)
        f = freqs[k]
        now = amp * np.cos(2 * np.pi * f * (window - 1) + ph)
        nxt = amp * np.cos(2 * np.pi * f * window + ph)
        period[t] = p
        phase_cos[t] = now / max(amp, 1e-12)
        impulse[t] = nxt - now
    return period, phase_cos, impulse


# -------------------------------------------------------------- Wavelets ---

def wavelet_trend_slope(logp: np.ndarray, window=64, wavelet="db4", level=3):
    """Rolling causal wavelet approximation slope.

    DWT on the trailing window, keep only the approximation coefficients,
    reconstruct, and measure the slope of the last few samples. Edge effects
    exist but only past data is used.
    Returns (slope, detail_energy) — detail_energy is the fraction of energy
    in fine scales (a noise/turbulence gauge, like a regime detector).
    """
    n = len(logp)
    slope = np.full(n, np.nan)
    denergy = np.full(n, np.nan)
    for t in range(window, n):
        seg = logp[t - window:t]
        coeffs = pywt.wavedec(seg, wavelet, level=level, mode="symmetric")
        approx = [coeffs[0]] + [np.zeros_like(c) for c in coeffs[1:]]
        rec = pywt.waverec(approx, wavelet, mode="symmetric")[:window]
        slope[t] = (rec[-1] - rec[-5]) / 4.0
        tot = sum(float(np.sum(c ** 2)) for c in coeffs)
        fine = float(np.sum(coeffs[-1] ** 2)) + float(np.sum(coeffs[-2] ** 2))
        denergy[t] = fine / max(tot, 1e-12)
    return slope, denergy


# ------------------------------------------------------------- Assembler ---

def build_dsp_features(close: pd.Series) -> pd.DataFrame:
    """All DSP features for one ticker, aligned to `close.index`."""
    logp = np.log(close.to_numpy(dtype=float))
    out = pd.DataFrame(index=close.index)

    lvl, slp, inn = kalman_trend(logp)
    out["kal_slope"] = slp
    out["kal_innov"] = inn
    out["kal_gap"] = logp - lvl  # price vs estimated fair level

    bt = butterworth_trend(logp, cutoff_days=40)
    out["bw_slope"] = np.gradient(bt)
    bp = butterworth_bandpass(logp, 10, 60)
    out["bw_cycle"] = bp
    out["bw_cycle_d"] = np.gradient(bp)

    per, pc, imp = fft_cycle_features(logp)
    out["fft_period"] = per
    out["fft_phase"] = pc
    out["fft_impulse"] = imp

    wslope, denergy = wavelet_trend_slope(logp)
    out["wav_slope"] = wslope
    out["wav_noise"] = denergy

    return out
