"""
utils.py
--------
Shared utilities: Plotly figure factory, CSV export, and misc helpers.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ---------------------------------------------------------------------------
# Colour palette (dark-mode first)
# ---------------------------------------------------------------------------

PALETTE = {
    "bg":        "#0E1117",
    "card":      "#1A1D27",
    "grid":      "#2A2D3A",
    "text":      "#E8EAF0",
    "accent1":   "#00D4FF",   # cyan  – original / carrier
    "accent2":   "#FF6B6B",   # coral – noisy / message
    "accent3":   "#4ECDC4",   # teal  – filtered / AM
    "accent4":   "#FFE66D",   # gold  – FFT peaks / FM
    "accent5":   "#A8E6CF",   # mint  – secondary
}

_LAYOUT_DEFAULTS = dict(
    paper_bgcolor=PALETTE["bg"],
    plot_bgcolor=PALETTE["card"],
    font=dict(color=PALETTE["text"], family="JetBrains Mono, monospace", size=12),
    margin=dict(l=50, r=20, t=50, b=50),
    xaxis=dict(
        gridcolor=PALETTE["grid"],
        zerolinecolor=PALETTE["grid"],
        showspikes=True,
        spikecolor=PALETTE["accent1"],
    ),
    yaxis=dict(
        gridcolor=PALETTE["grid"],
        zerolinecolor=PALETTE["grid"],
        showspikes=True,
        spikecolor=PALETTE["accent1"],
    ),
    legend=dict(
        bgcolor="rgba(0,0,0,0.4)",
        bordercolor=PALETTE["grid"],
        borderwidth=1,
    ),
    hovermode="x unified",
)


def _apply_defaults(fig: go.Figure) -> go.Figure:
    fig.update_layout(**_LAYOUT_DEFAULTS)
    return fig


# ---------------------------------------------------------------------------
# Time-domain plots
# ---------------------------------------------------------------------------

def plot_signal(
    t: np.ndarray,
    sig: np.ndarray,
    title: str = "Signal",
    ylabel: str = "Amplitude",
    color: str | None = None,
) -> go.Figure:
    """Single-trace time-domain plot."""
    color = color or PALETTE["accent1"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=sig,
        mode="lines",
        name=title,
        line=dict(color=color, width=1.5),
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title=ylabel,
    )
    return _apply_defaults(fig)


def plot_signals_overlay(
    traces: list[dict],
    title: str = "Signal Comparison",
) -> go.Figure:
    """Overlay multiple signals.

    Parameters
    ----------
    traces : list of dict, each with keys:
        't'     : ndarray
        'sig'   : ndarray
        'name'  : str
        'color' : str  (optional)
    """
    fig = go.Figure()
    colours = [PALETTE["accent1"], PALETTE["accent2"], PALETTE["accent3"],
               PALETTE["accent4"], PALETTE["accent5"]]
    for i, tr in enumerate(traces):
        fig.add_trace(go.Scatter(
            x=tr["t"],
            y=tr["sig"],
            mode="lines",
            name=tr["name"],
            line=dict(color=tr.get("color", colours[i % len(colours)]), width=1.5),
        ))
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
    )
    return _apply_defaults(fig)


def plot_before_after(
    t: np.ndarray,
    sig_before: np.ndarray,
    sig_after: np.ndarray,
    label_before: str = "Before",
    label_after: str = "After",
    title: str = "Before / After",
) -> go.Figure:
    """Two-panel (before / after) comparison plot."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    fig.add_trace(go.Scatter(
        x=t, y=sig_before,
        mode="lines", name=label_before,
        line=dict(color=PALETTE["accent1"], width=1.5),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=t, y=sig_after,
        mode="lines", name=label_after,
        line=dict(color=PALETTE["accent3"], width=1.5),
    ), row=2, col=1)
    fig.update_yaxes(title_text=label_before, row=1, col=1,
                     gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    fig.update_yaxes(title_text=label_after,  row=2, col=1,
                     gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    fig.update_xaxes(title_text="Time (s)", row=2, col=1,
                     gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    fig.update_xaxes(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"], row=1, col=1)
    fig.update_layout(title=title)
    return _apply_defaults(fig)


# ---------------------------------------------------------------------------
# Frequency-domain plots
# ---------------------------------------------------------------------------

def plot_fft(
    freqs: np.ndarray,
    mag: np.ndarray,
    phase: np.ndarray,
    peak_freqs: np.ndarray | None = None,
    peak_mags: np.ndarray | None = None,
    db_scale: bool = False,
) -> go.Figure:
    """Two-panel FFT plot: magnitude (top) and phase (bottom).

    Parameters
    ----------
    db_scale : bool – If True, display magnitude in dB.
    """
    from src.fft_analysis import mag_to_db

    y_mag   = mag_to_db(mag) if db_scale else mag
    y_label = "Magnitude (dB)" if db_scale else "Magnitude"

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Magnitude Spectrum", "Phase Spectrum"))

    fig.add_trace(go.Scatter(
        x=freqs, y=y_mag,
        mode="lines", name="Magnitude",
        line=dict(color=PALETTE["accent1"], width=1.5),
        fill="tozeroy",
        fillcolor="rgba(0,212,255,0.08)",
    ), row=1, col=1)

    if peak_freqs is not None and len(peak_freqs):
        y_peaks = mag_to_db(peak_mags) if db_scale else peak_mags
        fig.add_trace(go.Scatter(
            x=peak_freqs, y=y_peaks,
            mode="markers+text",
            name="Peaks",
            marker=dict(color=PALETTE["accent4"], size=9, symbol="diamond"),
            text=[f"{f:.1f} Hz" for f in peak_freqs],
            textposition="top center",
            textfont=dict(color=PALETTE["accent4"], size=10),
        ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=freqs, y=np.degrees(phase),
        mode="lines", name="Phase",
        line=dict(color=PALETTE["accent2"], width=1),
    ), row=2, col=1)

    fig.update_yaxes(title_text=y_label,    row=1, col=1,
                     gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    fig.update_yaxes(title_text="Phase (°)", row=2, col=1,
                     gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    fig.update_xaxes(title_text="Frequency (Hz)", row=2, col=1,
                     gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    fig.update_xaxes(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"], row=1, col=1)
    fig.update_layout(title="FFT Analysis")
    return _apply_defaults(fig)


def plot_filter_response(
    freqs: np.ndarray,
    H_db: np.ndarray,
    filter_type: str,
) -> go.Figure:
    """Plot the magnitude response of a filter in dB."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=freqs, y=H_db,
        mode="lines",
        name=f"{filter_type} Response",
        line=dict(color=PALETTE["accent3"], width=2),
    ))
    fig.add_hline(y=-3, line_dash="dash", line_color=PALETTE["accent4"],
                  annotation_text="-3 dB",
                  annotation_font_color=PALETTE["accent4"])
    fig.update_layout(
        title=f"{filter_type} Filter – Frequency Response",
        xaxis_title="Frequency (Hz)",
        yaxis_title="Magnitude (dB)",
    )
    return _apply_defaults(fig)


def plot_aliasing(demo: dict) -> go.Figure:
    """Plot the aliasing / Nyquist demonstration."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=demo["t_cont"], y=demo["sig_cont"],
        mode="lines", name="True signal",
        line=dict(color=PALETTE["accent1"], width=1.5, dash="dot"),
        opacity=0.5,
    ))
    fig.add_trace(go.Scatter(
        x=demo["t_nyquist"], y=demo["sig_nyquist"],
        mode="markers+lines", name="Nyquist samples",
        marker=dict(color=PALETTE["accent3"], size=7),
        line=dict(color=PALETTE["accent3"], width=1),
    ))
    fig.add_trace(go.Scatter(
        x=demo["t_under"], y=demo["sig_under"],
        mode="markers+lines", name="Under-sampled (aliased)",
        marker=dict(color=PALETTE["accent2"], size=7),
        line=dict(color=PALETTE["accent2"], width=1),
    ))
    fig.update_layout(
        title="Aliasing / Nyquist Demonstration",
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
    )
    return _apply_defaults(fig)


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def signals_to_csv(
    t: np.ndarray,
    signals: dict[str, np.ndarray],
) -> bytes:
    """Serialise one or more signals to a CSV byte string.

    Parameters
    ----------
    t       : ndarray – Shared time axis.
    signals : dict    – {'column_name': signal_array, ...}

    Returns
    -------
    csv_bytes : bytes
    """
    df = pd.DataFrame({"time_s": t, **signals})
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()
