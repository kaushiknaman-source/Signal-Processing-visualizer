"""
modulation.py
-------------
Amplitude Modulation (AM) and Frequency Modulation (FM) helpers.
"""

from __future__ import annotations

import numpy as np


def am_modulate(
    t: np.ndarray,
    message_freq: float,
    carrier_freq: float,
    modulation_index: float,
    carrier_amplitude: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Amplitude-Modulate a sinusoidal message onto a carrier.

    AM signal: x(t) = A_c * [1 + m * cos(2π f_m t)] * cos(2π f_c t)

    Parameters
    ----------
    t                  : ndarray – Time array in seconds.
    message_freq       : float   – Message (baseband) frequency in Hz.
    carrier_freq       : float   – Carrier frequency in Hz.
    modulation_index   : float   – Modulation index m (0 to 1 for no over-mod).
    carrier_amplitude  : float   – Peak carrier amplitude.

    Returns
    -------
    message  : ndarray – Baseband message signal.
    carrier  : ndarray – Unmodulated carrier signal.
    am_signal: ndarray – AM-modulated signal.
    """
    message   = np.cos(2 * np.pi * message_freq * t)
    carrier   = carrier_amplitude * np.cos(2 * np.pi * carrier_freq * t)
    am_signal = carrier_amplitude * (1 + modulation_index * message) * np.cos(
        2 * np.pi * carrier_freq * t
    )
    return message, carrier, am_signal


def fm_modulate(
    t: np.ndarray,
    message_freq: float,
    carrier_freq: float,
    frequency_deviation: float,
    carrier_amplitude: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frequency-Modulate a sinusoidal message onto a carrier.

    FM signal: x(t) = A_c * cos(2π f_c t + β sin(2π f_m t))
    where β = Δf / f_m  (modulation index)

    Parameters
    ----------
    t                   : ndarray – Time array in seconds.
    message_freq        : float   – Message frequency in Hz.
    carrier_freq        : float   – Carrier frequency in Hz.
    frequency_deviation : float   – Peak frequency deviation Δf in Hz.
    carrier_amplitude   : float   – Peak carrier amplitude.

    Returns
    -------
    message  : ndarray – Baseband message signal.
    carrier  : ndarray – Unmodulated carrier signal.
    fm_signal: ndarray – FM-modulated signal.
    """
    beta    = frequency_deviation / (message_freq + 1e-9)  # avoid /0
    message = np.cos(2 * np.pi * message_freq * t)
    carrier = carrier_amplitude * np.cos(2 * np.pi * carrier_freq * t)
    fm_signal = carrier_amplitude * np.cos(
        2 * np.pi * carrier_freq * t + beta * np.sin(2 * np.pi * message_freq * t)
    )
    return message, carrier, fm_signal
