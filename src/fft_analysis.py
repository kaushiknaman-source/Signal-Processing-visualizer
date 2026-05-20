"""
fft_analysis.py
---------------
FFT computation, spectrum analysis, and frequency peak detection.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import find_peaks


def compute_fft(
    sig: np.ndarray,
    fs: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the single-sided FFT of a real signal.

    Parameters
    ----------
    sig : ndarray – Input signal (real-valued).
    fs  : float   – Sampling rate in Hz.

    Returns
    -------
    freqs : ndarray – Frequency bins in Hz, shape (N//2+1,).
    mag   : ndarray – Magnitude spectrum (linear), same shape as freqs.
    phase : ndarray – Phase spectrum in radians, same shape as freqs.
    """
    n = len(sig)
    spectrum = rfft(sig)
    freqs    = rfftfreq(n, d=1.0 / fs)

    # Normalise magnitude so amplitude matches original signal
    mag   = (2.0 / n) * np.abs(spectrum)
    phase = np.angle(spectrum)

    return freqs, mag, phase


def mag_to_db(mag: np.ndarray, ref: float = 1.0) -> np.ndarray:
    """Convert linear magnitude to dB.

    Parameters
    ----------
    mag : ndarray – Linear magnitude values (non-negative).
    ref : float   – Reference value (default 1.0).

    Returns
    -------
    mag_db : ndarray – Magnitude in dB.
    """
    return 20.0 * np.log10(np.maximum(mag, 1e-12) / ref)


def detect_peaks(
    freqs: np.ndarray,
    mag: np.ndarray,
    n_peaks: int = 5,
    min_height_fraction: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect the top-N frequency peaks in the magnitude spectrum.

    Parameters
    ----------
    freqs                : ndarray – Frequency array in Hz.
    mag                  : ndarray – Magnitude array (linear).
    n_peaks              : int     – Maximum number of peaks to return.
    min_height_fraction  : float   – Only consider peaks above this
                                     fraction of the global max magnitude.

    Returns
    -------
    peak_freqs : ndarray – Frequencies of detected peaks in Hz.
    peak_mags  : ndarray – Magnitudes of detected peaks.
    """
    min_height = min_height_fraction * mag.max() if mag.max() > 0 else 0.0
    peak_indices, _ = find_peaks(mag, height=min_height, distance=2)

    # Sort peaks by magnitude (descending) and take top n_peaks
    if len(peak_indices) == 0:
        return np.array([]), np.array([])

    sorted_idx = peak_indices[np.argsort(mag[peak_indices])[::-1]][:n_peaks]

    return freqs[sorted_idx], mag[sorted_idx]


def aliasing_demo(
    true_freq: float,
    fs_nyquist: float,
    fs_under: float,
    amplitude: float,
    duration: float,
) -> dict[str, np.ndarray]:
    """Generate signals for an aliasing/Nyquist demo.

    Parameters
    ----------
    true_freq   : float – Actual frequency of the signal (Hz).
    fs_nyquist  : float – Adequate sampling rate (≥ 2 * true_freq).
    fs_under    : float – Under-sampling rate (< 2 * true_freq).
    amplitude   : float – Signal amplitude.
    duration    : float – Duration in seconds.

    Returns
    -------
    dict with keys:
        't_cont'      – Dense time array (pseudo-continuous).
        'sig_cont'    – Continuous-looking signal.
        't_nyquist'   – Sample times at Nyquist-adequate rate.
        'sig_nyquist' – Samples at adequate rate.
        't_under'     – Sample times at under-sampling rate.
        'sig_under'   – Samples at under-sampling rate (aliased).
    """
    # Pseudo-continuous reference (10× Nyquist)
    t_cont = np.linspace(0, duration, int(duration * fs_nyquist * 10), endpoint=False)
    sig_cont = amplitude * np.sin(2 * np.pi * true_freq * t_cont)

    # Adequate sampling
    t_nyq = np.linspace(0, duration, int(duration * fs_nyquist), endpoint=False)
    sig_nyq = amplitude * np.sin(2 * np.pi * true_freq * t_nyq)

    # Under-sampling (aliases)
    t_under = np.linspace(0, duration, int(duration * fs_under), endpoint=False)
    sig_under = amplitude * np.sin(2 * np.pi * true_freq * t_under)

    return {
        "t_cont":      t_cont,
        "sig_cont":    sig_cont,
        "t_nyquist":   t_nyq,
        "sig_nyquist": sig_nyq,
        "t_under":     t_under,
        "sig_under":   sig_under,
    }
