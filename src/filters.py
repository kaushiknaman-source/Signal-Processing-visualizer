"""
filters.py
----------
Digital filter design and application using SciPy.

All filters use a Butterworth design by default and are applied with
zero-phase filtering (sosfiltfilt) to avoid phase distortion.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as scipy_signal


# ---------------------------------------------------------------------------
# Filter design helpers
# ---------------------------------------------------------------------------

def _butter_sos(
    filter_type: str,
    cutoff: float | tuple[float, float],
    fs: float,
    order: int,
) -> np.ndarray:
    """Design a Butterworth filter and return second-order sections (SOS).

    Parameters
    ----------
    filter_type : str   – 'lowpass', 'highpass', 'bandpass', or 'bandstop'.
    cutoff      : float | (float, float)
                        – Cutoff frequency in Hz. Provide a tuple
                          (low, high) for bandpass / bandstop.
    fs          : float – Sampling frequency in Hz.
    order       : int   – Filter order.

    Returns
    -------
    sos : ndarray – Second-order sections representation.
    """
    nyq = fs / 2.0

    if filter_type in ("bandpass", "bandstop"):
        low, high = cutoff  # type: ignore[misc]
        # Clamp to valid range
        low  = float(np.clip(low,  1e-3, nyq - 1))
        high = float(np.clip(high, low + 1, nyq - 1))
        Wn = [low / nyq, high / nyq]
    else:
        Wn = float(np.clip(cutoff, 1e-3, nyq - 1)) / nyq  # type: ignore[arg-type]

    sos = scipy_signal.butter(order, Wn, btype=filter_type, output="sos")
    return sos


# ---------------------------------------------------------------------------
# Public filter functions
# ---------------------------------------------------------------------------

def lowpass_filter(
    sig: np.ndarray,
    cutoff: float,
    fs: float,
    order: int = 5,
) -> np.ndarray:
    """Apply a zero-phase Butterworth low-pass filter.

    Parameters
    ----------
    sig    : ndarray – Input signal.
    cutoff : float   – -3 dB cutoff frequency in Hz.
    fs     : float   – Sampling rate in Hz.
    order  : int     – Filter order (higher → steeper roll-off).

    Returns
    -------
    filtered : ndarray
    """
    sos = _butter_sos("lowpass", cutoff, fs, order)
    return scipy_signal.sosfiltfilt(sos, sig)


def highpass_filter(
    sig: np.ndarray,
    cutoff: float,
    fs: float,
    order: int = 5,
) -> np.ndarray:
    """Apply a zero-phase Butterworth high-pass filter."""
    sos = _butter_sos("highpass", cutoff, fs, order)
    return scipy_signal.sosfiltfilt(sos, sig)


def bandpass_filter(
    sig: np.ndarray,
    low_cut: float,
    high_cut: float,
    fs: float,
    order: int = 5,
) -> np.ndarray:
    """Apply a zero-phase Butterworth band-pass filter.

    Parameters
    ----------
    low_cut  : float – Lower -3 dB cutoff in Hz.
    high_cut : float – Upper -3 dB cutoff in Hz.
    """
    sos = _butter_sos("bandpass", (low_cut, high_cut), fs, order)
    return scipy_signal.sosfiltfilt(sos, sig)


def bandstop_filter(
    sig: np.ndarray,
    low_cut: float,
    high_cut: float,
    fs: float,
    order: int = 5,
) -> np.ndarray:
    """Apply a zero-phase Butterworth band-stop (notch) filter."""
    sos = _butter_sos("bandstop", (low_cut, high_cut), fs, order)
    return scipy_signal.sosfiltfilt(sos, sig)


def get_frequency_response(
    filter_type: str,
    cutoff_low: float,
    cutoff_high: float,
    fs: float,
    order: int,
    n_points: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the frequency response (magnitude in dB) of the designed filter.

    Parameters
    ----------
    filter_type  : str   – 'Low-Pass' | 'High-Pass' | 'Band-Pass' | 'Band-Stop'
    cutoff_low   : float – Low cutoff Hz.
    cutoff_high  : float – High cutoff Hz (used for band filters).
    fs           : float – Sampling rate Hz.
    order        : int   – Filter order.
    n_points     : int   – Number of frequency points to evaluate.

    Returns
    -------
    freqs : ndarray – Frequency array in Hz.
    H_db  : ndarray – Magnitude response in dB.
    """
    scipy_type_map = {
        "Low-Pass":  ("lowpass",  cutoff_low),
        "High-Pass": ("highpass", cutoff_low),
        "Band-Pass": ("bandpass", (cutoff_low, cutoff_high)),
        "Band-Stop": ("bandstop", (cutoff_low, cutoff_high)),
    }
    btype, cutoff = scipy_type_map[filter_type]
    sos = _butter_sos(btype, cutoff, fs, order)

    w, h = scipy_signal.sosfreqz(sos, worN=n_points, fs=fs)
    H_db = 20.0 * np.log10(np.abs(h) + 1e-12)
    return w, H_db


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def apply_filter(
    sig: np.ndarray,
    filter_type: str,
    cutoff_low: float,
    cutoff_high: float,
    fs: float,
    order: int = 5,
) -> np.ndarray:
    """Route to the correct filter by *filter_type* name.

    Parameters
    ----------
    filter_type : str – 'Low-Pass' | 'High-Pass' | 'Band-Pass' | 'Band-Stop'

    Returns
    -------
    filtered : ndarray
    """
    if filter_type == "Low-Pass":
        return lowpass_filter(sig, cutoff_low, fs, order)
    elif filter_type == "High-Pass":
        return highpass_filter(sig, cutoff_low, fs, order)
    elif filter_type == "Band-Pass":
        return bandpass_filter(sig, cutoff_low, cutoff_high, fs, order)
    elif filter_type == "Band-Stop":
        return bandstop_filter(sig, cutoff_low, cutoff_high, fs, order)
    else:
        raise ValueError(
            f"Unknown filter type '{filter_type}'. "
            "Choose from: Low-Pass, High-Pass, Band-Pass, Band-Stop."
        )
