"""
signal_generator.py
-------------------
Pure functions for generating common waveforms.

All generators return (t, signal) where:
  t      – time array (seconds), shape (N,)
  signal – signal amplitude array,  shape (N,)
"""

from __future__ import annotations

import numpy as np
from scipy import signal as scipy_signal


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _time_array(duration: float, fs: float) -> np.ndarray:
    """Return a uniformly-spaced time vector [0, duration)."""
    n_samples = int(duration * fs)
    return np.linspace(0, duration, n_samples, endpoint=False)


# ---------------------------------------------------------------------------
# Waveform generators
# ---------------------------------------------------------------------------

def generate_sine(
    frequency: float,
    amplitude: float,
    phase: float,
    duration: float,
    fs: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a sine wave.

    Parameters
    ----------
    frequency : float  – Frequency in Hz.
    amplitude : float  – Peak amplitude.
    phase     : float  – Phase offset in radians.
    duration  : float  – Signal duration in seconds.
    fs        : float  – Sampling rate in Hz.

    Returns
    -------
    t, signal : (ndarray, ndarray)
    """
    t = _time_array(duration, fs)
    sig = amplitude * np.sin(2 * np.pi * frequency * t + phase)
    return t, sig


def generate_cosine(
    frequency: float,
    amplitude: float,
    phase: float,
    duration: float,
    fs: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a cosine wave."""
    t = _time_array(duration, fs)
    sig = amplitude * np.cos(2 * np.pi * frequency * t + phase)
    return t, sig


def generate_square(
    frequency: float,
    amplitude: float,
    phase: float,
    duration: float,
    fs: float,
    duty: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a square wave.

    Parameters
    ----------
    duty : float – Duty cycle in [0, 1]. Default 0.5 (symmetric).
    """
    t = _time_array(duration, fs)
    sig = amplitude * scipy_signal.square(
        2 * np.pi * frequency * t + phase, duty=duty
    )
    return t, sig


def generate_triangle(
    frequency: float,
    amplitude: float,
    phase: float,
    duration: float,
    fs: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a triangle wave."""
    t = _time_array(duration, fs)
    # sawtooth with width=0.5 produces a symmetric triangle
    sig = amplitude * scipy_signal.sawtooth(
        2 * np.pi * frequency * t + phase, width=0.5
    )
    return t, sig


def generate_sawtooth(
    frequency: float,
    amplitude: float,
    phase: float,
    duration: float,
    fs: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a sawtooth wave (rising ramp)."""
    t = _time_array(duration, fs)
    sig = amplitude * scipy_signal.sawtooth(
        2 * np.pi * frequency * t + phase, width=1.0
    )
    return t, sig


# ---------------------------------------------------------------------------
# Signal operations
# ---------------------------------------------------------------------------

def scale_signal(sig: np.ndarray, factor: float) -> np.ndarray:
    """Multiply every sample by *factor*."""
    return sig * factor


def invert_signal(sig: np.ndarray) -> np.ndarray:
    """Negate the signal (180° phase flip)."""
    return -sig


def time_shift(
    t: np.ndarray,
    sig: np.ndarray,
    shift: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift signal in time by *shift* seconds (positive → right).

    Samples that roll off one end wrap around (circular shift).
    """
    fs = 1.0 / (t[1] - t[0])
    n_shift = int(shift * fs)
    shifted_sig = np.roll(sig, n_shift)
    return t, shifted_sig


def add_signals(sig1: np.ndarray, sig2: np.ndarray) -> np.ndarray:
    """Element-wise sum of two equal-length signals."""
    return sig1 + sig2


def multiply_signals(sig1: np.ndarray, sig2: np.ndarray) -> np.ndarray:
    """Element-wise product of two equal-length signals."""
    return sig1 * sig2


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

WAVEFORM_GENERATORS = {
    "Sine":     generate_sine,
    "Cosine":   generate_cosine,
    "Square":   generate_square,
    "Triangle": generate_triangle,
    "Sawtooth": generate_sawtooth,
}


def generate_signal(
    waveform: str,
    frequency: float,
    amplitude: float,
    phase: float,
    duration: float,
    fs: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch to the correct generator by *waveform* name.

    Parameters
    ----------
    waveform : str – One of the keys in WAVEFORM_GENERATORS.

    Returns
    -------
    t, signal : (ndarray, ndarray)

    Raises
    ------
    ValueError if *waveform* is not recognised.
    """
    if waveform not in WAVEFORM_GENERATORS:
        raise ValueError(
            f"Unknown waveform '{waveform}'. "
            f"Choose from {list(WAVEFORM_GENERATORS.keys())}."
        )
    return WAVEFORM_GENERATORS[waveform](frequency, amplitude, phase, duration, fs)
