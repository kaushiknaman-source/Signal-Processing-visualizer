"""
noise.py
--------
Noise injection and SNR utilities.
"""

from __future__ import annotations

import numpy as np


def add_gaussian_noise(
    sig: np.ndarray,
    noise_level: float,
    seed: int | None = None,
) -> np.ndarray:
    """Add zero-mean Gaussian (white) noise to *sig*.

    Parameters
    ----------
    sig         : ndarray – Clean input signal.
    noise_level : float   – Standard deviation of the noise.
    seed        : int     – Optional RNG seed for reproducibility.

    Returns
    -------
    noisy_sig : ndarray
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=noise_level, size=sig.shape)
    return sig + noise


def add_uniform_noise(
    sig: np.ndarray,
    noise_level: float,
    seed: int | None = None,
) -> np.ndarray:
    """Add uniformly-distributed noise in [-noise_level, +noise_level].

    Parameters
    ----------
    sig         : ndarray – Clean input signal.
    noise_level : float   – Half-range of the uniform distribution.
    seed        : int     – Optional RNG seed.

    Returns
    -------
    noisy_sig : ndarray
    """
    rng = np.random.default_rng(seed)
    noise = rng.uniform(low=-noise_level, high=noise_level, size=sig.shape)
    return sig + noise


def compute_snr(clean: np.ndarray, noisy: np.ndarray) -> float:
    """Compute Signal-to-Noise Ratio in decibels.

    SNR_dB = 10 * log10( P_signal / P_noise )

    Parameters
    ----------
    clean : ndarray – Original noiseless signal.
    noisy : ndarray – Signal with noise added.

    Returns
    -------
    snr_db : float  – SNR in dB. Returns inf if noise power is zero.
    """
    noise = noisy - clean
    p_signal = np.mean(clean ** 2)
    p_noise  = np.mean(noise  ** 2)

    if p_noise == 0:
        return float("inf")

    return 10.0 * np.log10(p_signal / p_noise)


NOISE_ADDERS = {
    "Gaussian": add_gaussian_noise,
    "Uniform":  add_uniform_noise,
}


def apply_noise(
    sig: np.ndarray,
    noise_type: str,
    noise_level: float,
    seed: int | None = None,
) -> np.ndarray:
    """Dispatch to the correct noise function by *noise_type* name.

    Parameters
    ----------
    noise_type  : str – "Gaussian" or "Uniform".
    noise_level : float
    seed        : int | None

    Returns
    -------
    noisy_sig : ndarray

    Raises
    ------
    ValueError if noise_type is not recognised.
    """
    if noise_type not in NOISE_ADDERS:
        raise ValueError(
            f"Unknown noise type '{noise_type}'. "
            f"Choose from {list(NOISE_ADDERS.keys())}."
        )
    return NOISE_ADDERS[noise_type](sig, noise_level, seed)
