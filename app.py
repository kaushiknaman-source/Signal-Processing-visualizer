"""
app.py
------
Signal Processing Visualizer – Main Streamlit application.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import sys
import os

# Make src/ importable regardless of working directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import streamlit as st

from src.signal_generator import generate_signal, WAVEFORM_GENERATORS, time_shift, scale_signal, invert_signal, add_signals, multiply_signals
from src.noise import apply_noise, compute_snr
from src.filters import apply_filter, get_frequency_response
from src.fft_analysis import compute_fft, detect_peaks, aliasing_demo
from src.modulation import am_modulate, fm_modulate
from src.utils import (
    PALETTE,
    plot_signal,
    plot_signals_overlay,
    plot_before_after,
    plot_fft,
    plot_filter_response,
    plot_aliasing,
    signals_to_csv,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Signal Processing Visualizer",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS – dark, techy, recruiter-friendly
# ---------------------------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&family=Space+Grotesk:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    background-color: #0E1117;
    color: #E8EAF0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #12151F 0%, #0E1117 100%);
    border-right: 1px solid #2A2D3A;
}

/* Section headers in sidebar */
.sidebar-section {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    color: #00D4FF;
    text-transform: uppercase;
    margin: 1.2rem 0 0.4rem 0;
    padding-bottom: 4px;
    border-bottom: 1px solid #2A2D3A;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #1A1D27;
    border: 1px solid #2A2D3A;
    border-radius: 8px;
    padding: 0.8rem 1rem;
}

/* Tab styling */
[data-testid="stHorizontalBlock"] button[data-baseweb="tab"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    letter-spacing: 0.05em;
}

/* Hero banner */
.hero-banner {
    background: linear-gradient(135deg, #12151F 0%, #1A1D27 50%, #12151F 100%);
    border: 1px solid #2A2D3A;
    border-left: 4px solid #00D4FF;
    border-radius: 12px;
    padding: 1.4rem 2rem;
    margin-bottom: 1.5rem;
}
.hero-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.8rem;
    font-weight: 700;
    color: #00D4FF;
    margin: 0;
    letter-spacing: -0.02em;
}
.hero-sub {
    font-size: 0.95rem;
    color: #8892A4;
    margin: 0.3rem 0 0 0;
}

/* Info callout */
.info-callout {
    background: rgba(0,212,255,0.07);
    border-left: 3px solid #00D4FF;
    border-radius: 4px;
    padding: 0.6rem 1rem;
    font-size: 0.85rem;
    color: #8892A4;
    margin: 0.5rem 0;
}

/* Download button */
.stDownloadButton > button {
    background: linear-gradient(135deg, #00D4FF22, #00D4FF11);
    border: 1px solid #00D4FF44;
    color: #00D4FF;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    letter-spacing: 0.05em;
    border-radius: 6px;
    transition: all 0.2s;
}
.stDownloadButton > button:hover {
    background: rgba(0,212,255,0.2);
    border-color: #00D4FF;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Hero banner
# ---------------------------------------------------------------------------

st.markdown("""
<div class="hero-banner">
    <p class="hero-title">📡 Signal Processing Visualizer</p>
    <p class="hero-sub">Interactive DSP playground — generate, transform, filter, and analyse signals in real time</p>
</div>
""", unsafe_allow_html=True)


# ===========================================================================
# SIDEBAR — global signal parameters
# ===========================================================================

with st.sidebar:
    st.markdown('<p class="sidebar-section">⚙ Signal Generator</p>', unsafe_allow_html=True)

    waveform = st.selectbox("Waveform", list(WAVEFORM_GENERATORS.keys()))
    frequency   = st.slider("Frequency (Hz)",  min_value=1,   max_value=500, value=10,   step=1)
    amplitude   = st.slider("Amplitude",        min_value=0.1, max_value=5.0, value=1.0,  step=0.1)
    phase_deg   = st.slider("Phase (°)",        min_value=0,   max_value=360, value=0,    step=5)
    fs          = st.select_slider("Sampling Rate (Hz)", options=[500, 1000, 2000, 4000, 8000, 16000], value=1000)
    duration    = st.slider("Duration (s)",     min_value=0.1, max_value=5.0, value=1.0,  step=0.1)
    phase_rad   = np.deg2rad(phase_deg)

    st.markdown('<p class="sidebar-section">🔊 Noise</p>', unsafe_allow_html=True)
    noise_type    = st.selectbox("Noise Type", ["Gaussian", "Uniform"])
    noise_enabled = st.toggle("Add Noise", value=True)
    noise_level   = st.slider("Noise Level (σ)", min_value=0.0, max_value=2.0, value=0.2, step=0.05)

    st.markdown('<p class="sidebar-section">🔧 Signal Operations</p>', unsafe_allow_html=True)
    scale_factor   = st.slider("Scale Factor",    min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    time_shift_val = st.slider("Time Shift (s)",  min_value=-0.5, max_value=0.5, value=0.0, step=0.01)
    do_invert      = st.toggle("Invert Signal", value=False)

    st.markdown('<p class="sidebar-section">🎚 Filter</p>', unsafe_allow_html=True)
    filter_type    = st.selectbox("Filter Type", ["Low-Pass", "High-Pass", "Band-Pass", "Band-Stop"])
    filter_enabled = st.toggle("Apply Filter", value=False)
    filter_order   = st.slider("Filter Order", min_value=1, max_value=10, value=5)
    cutoff_low     = st.slider("Cutoff Low (Hz)",  min_value=1, max_value=fs//2 - 1, value=min(50,  fs//4))
    cutoff_high    = st.slider("Cutoff High (Hz)", min_value=2, max_value=fs//2 - 1, value=min(150, fs//3))


# ===========================================================================
# Signal computation (runs on every UI interaction)
# ===========================================================================

t, clean_sig = generate_signal(waveform, frequency, amplitude, phase_rad, duration, fs)

# Operations
op_sig = scale_signal(clean_sig, scale_factor)
if do_invert:
    op_sig = invert_signal(op_sig)
_, op_sig = time_shift(t, op_sig, time_shift_val)

# Noise
noisy_sig = apply_noise(op_sig, noise_type, noise_level) if noise_enabled else op_sig.copy()
snr_db    = compute_snr(op_sig, noisy_sig) if noise_enabled else float("inf")

# Filter
filtered_sig = apply_filter(noisy_sig, filter_type, cutoff_low, cutoff_high, fs, filter_order) if filter_enabled else noisy_sig.copy()

# FFT (on noisy/filtered signal)
fft_input = filtered_sig if filter_enabled else noisy_sig
freqs_fft, mag_fft, phase_fft = compute_fft(fft_input, fs)
peak_freqs, peak_mags         = detect_peaks(freqs_fft, mag_fft)


# ===========================================================================
# Metric strip
# ===========================================================================

m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
m_col1.metric("Waveform",        waveform)
m_col2.metric("Frequency",       f"{frequency} Hz")
m_col3.metric("Sampling Rate",   f"{fs} Hz")
m_col4.metric("SNR",             f"{snr_db:.1f} dB" if np.isfinite(snr_db) else "∞ dB")
m_col5.metric("Nyquist Limit",   f"{fs//2} Hz")


# ===========================================================================
# Tabs
# ===========================================================================

tab_td, tab_fft, tab_filter, tab_alias, tab_mod, tab_ops = st.tabs([
    "⏱ Time Domain",
    "📊 FFT Analysis",
    "🎚 Filtering",
    "🌀 Sampling & Aliasing",
    "📻 Modulation",
    "🔧 Operations",
])


# ---------------------------------------------------------------------------
# TAB 1 – Time Domain
# ---------------------------------------------------------------------------

with tab_td:
    st.subheader("Time-Domain Signals")

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(
            plot_signal(t, clean_sig, title="Original Signal", color=PALETTE["accent1"]),
            use_container_width=True,
        )
    with col_b:
        st.plotly_chart(
            plot_signal(t, noisy_sig, title="Noisy Signal", color=PALETTE["accent2"]),
            use_container_width=True,
        )

    if filter_enabled:
        st.plotly_chart(
            plot_before_after(t, noisy_sig, filtered_sig,
                              label_before="Noisy", label_after="Filtered",
                              title="Filtering: Before vs After"),
            use_container_width=True,
        )

    # Overlay comparison
    traces = [
        {"t": t, "sig": clean_sig,    "name": "Clean"},
        {"t": t, "sig": noisy_sig,    "name": "Noisy"},
    ]
    if filter_enabled:
        traces.append({"t": t, "sig": filtered_sig, "name": "Filtered"})

    st.plotly_chart(
        plot_signals_overlay(traces, title="Signal Overlay Comparison"),
        use_container_width=True,
    )

    # Download CSV
    st.markdown("---")
    signals_dict = {"clean": clean_sig, "noisy": noisy_sig}
    if filter_enabled:
        signals_dict["filtered"] = filtered_sig
    csv_bytes = signals_to_csv(t, signals_dict)

    st.download_button(
        label="⬇ Download Signals as CSV",
        data=csv_bytes,
        file_name="signals.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# TAB 2 – FFT Analysis
# ---------------------------------------------------------------------------

with tab_fft:
    st.subheader("Frequency-Domain Analysis")

    db_scale = st.toggle("dB Scale", value=False, key="fft_db")

    fft_fig = plot_fft(freqs_fft, mag_fft, phase_fft,
                       peak_freqs=peak_freqs, peak_mags=peak_mags,
                       db_scale=db_scale)
    st.plotly_chart(fft_fig, use_container_width=True)

    if len(peak_freqs):
        st.markdown("**Detected Frequency Peaks**")
        peak_cols = st.columns(min(len(peak_freqs), 5))
        for i, (pf, pm) in enumerate(zip(peak_freqs, peak_mags)):
            peak_cols[i].metric(f"Peak {i+1}", f"{pf:.1f} Hz", f"mag {pm:.3f}")

    # Compare clean vs noisy FFT
    st.markdown("---")
    st.markdown("**FFT Comparison: Clean vs Noisy**")
    freqs_c, mag_c, _ = compute_fft(clean_sig, fs)
    freqs_n, mag_n, _ = compute_fft(noisy_sig, fs)

    import plotly.graph_objects as go
    fig_cmp = go.Figure()
    fig_cmp.add_trace(go.Scatter(x=freqs_c, y=mag_c, mode="lines",
                                  name="Clean FFT",
                                  line=dict(color=PALETTE["accent1"], width=2)))
    fig_cmp.add_trace(go.Scatter(x=freqs_n, y=mag_n, mode="lines",
                                  name="Noisy FFT",
                                  line=dict(color=PALETTE["accent2"], width=1),
                                  opacity=0.7))
    fig_cmp.update_layout(
        title="FFT Comparison – Clean vs Noisy",
        xaxis_title="Frequency (Hz)",
        yaxis_title="Magnitude",
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["card"],
        font=dict(color=PALETTE["text"]),
        legend=dict(bgcolor="rgba(0,0,0,0.4)", bordercolor=PALETTE["grid"], borderwidth=1),
    )
    st.plotly_chart(fig_cmp, use_container_width=True)


# ---------------------------------------------------------------------------
# TAB 3 – Filtering
# ---------------------------------------------------------------------------

with tab_filter:
    st.subheader("Digital Filter Design & Application")

    # Always show filter response regardless of toggle
    fw, fH = get_frequency_response(filter_type, cutoff_low, cutoff_high, fs, filter_order)
    st.plotly_chart(plot_filter_response(fw, fH, filter_type), use_container_width=True)

    if filter_enabled:
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            st.plotly_chart(
                plot_signal(t, noisy_sig,    title="Input (Noisy)",    color=PALETTE["accent2"]),
                use_container_width=True,
            )
        with col_f2:
            st.plotly_chart(
                plot_signal(t, filtered_sig, title="Output (Filtered)", color=PALETTE["accent3"]),
                use_container_width=True,
            )

        # FFT of filtered signal
        freqs_f, mag_f, phase_f = compute_fft(filtered_sig, fs)
        st.plotly_chart(
            plot_fft(freqs_f, mag_f, phase_f, db_scale=True),
            use_container_width=True,
        )

        csv_filter = signals_to_csv(t, {"noisy": noisy_sig, "filtered": filtered_sig})
        st.download_button("⬇ Download Filtered Signal (CSV)", csv_filter,
                           file_name="filtered_signal.csv", mime="text/csv")
    else:
        st.markdown(
            '<div class="info-callout">Enable the filter in the sidebar to see the filtered output.</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# TAB 4 – Sampling & Aliasing
# ---------------------------------------------------------------------------

with tab_alias:
    st.subheader("Sampling Theory & Aliasing Demonstration")

    st.markdown("""
    <div class="info-callout">
    <b>Nyquist–Shannon theorem:</b> A signal can be perfectly reconstructed 
    from samples if the sampling rate f<sub>s</sub> ≥ 2 × f<sub>max</sub>.
    When f<sub>s</sub> < 2 × f<sub>max</sub>, aliasing distorts the recovered signal.
    </div>
    """, unsafe_allow_html=True)

    al_col1, al_col2, al_col3 = st.columns(3)
    with al_col1:
        al_freq = st.slider("Signal Frequency (Hz)", 1, 100, 10, key="al_freq")
    with al_col2:
        al_fs_good = st.slider("Good Sampling Rate (Hz)", 50, 500, 100, step=10, key="al_fsgood")
    with al_col3:
        al_fs_bad  = st.slider("Under-Sampling Rate (Hz)", 5,  100, 15,  step=1,  key="al_fsbad")

    demo = aliasing_demo(
        true_freq=al_freq,
        fs_nyquist=al_fs_good,
        fs_under=al_fs_bad,
        amplitude=1.0,
        duration=1.0,
    )
    st.plotly_chart(plot_aliasing(demo), use_container_width=True)

    nyquist_ok = al_fs_good >= 2 * al_freq
    nyquist_bad = al_fs_bad < 2 * al_freq
    c1, c2 = st.columns(2)
    c1.metric("Good fs / 2f_max ratio",  f"{al_fs_good / (2*al_freq):.2f}",
              "✅ Above Nyquist" if nyquist_ok  else "⚠ Below Nyquist")
    c2.metric("Under-fs / 2f_max ratio", f"{al_fs_bad  / (2*al_freq):.2f}",
              "⚠ Aliasing occurs" if nyquist_bad else "✅ OK")


# ---------------------------------------------------------------------------
# TAB 5 – Modulation
# ---------------------------------------------------------------------------

with tab_mod:
    st.subheader("Amplitude & Frequency Modulation")

    mod_col1, mod_col2 = st.columns(2)

    with mod_col1:
        st.markdown("#### AM — Amplitude Modulation")
        am_msg_freq = st.slider("Message Freq (Hz)",      1,   100,  5,   key="am_msg")
        am_car_freq = st.slider("Carrier Freq (Hz)",      10, 1000, 100,  key="am_car")
        am_idx      = st.slider("Modulation Index (m)",  0.0,  1.0, 0.5, step=0.05, key="am_idx")
        am_amp      = st.slider("Carrier Amplitude",     0.5,  3.0, 1.0, step=0.1,  key="am_amp")

        am_t   = np.linspace(0, 0.5, int(0.5 * fs), endpoint=False)
        am_msg, am_car, am_sig = am_modulate(am_t, am_msg_freq, am_car_freq, am_idx, am_amp)

        traces_am = [
            {"t": am_t, "sig": am_msg, "name": "Message"},
            {"t": am_t, "sig": am_car, "name": "Carrier",    "color": PALETTE["accent2"]},
            {"t": am_t, "sig": am_sig, "name": "AM Signal",  "color": PALETTE["accent3"]},
        ]
        st.plotly_chart(plot_signals_overlay(traces_am, title="AM Modulation"), use_container_width=True)

    with mod_col2:
        st.markdown("#### FM — Frequency Modulation")
        fm_msg_freq = st.slider("Message Freq (Hz)",        1,  100, 5,    key="fm_msg")
        fm_car_freq = st.slider("Carrier Freq (Hz)",       10, 1000, 100,  key="fm_car")
        fm_dev      = st.slider("Frequency Deviation (Hz)", 1, 200,  50,   key="fm_dev")
        fm_amp      = st.slider("Carrier Amplitude",       0.5, 3.0,  1.0, step=0.1, key="fm_amp")

        fm_t   = np.linspace(0, 0.5, int(0.5 * fs), endpoint=False)
        fm_msg, fm_car, fm_sig = fm_modulate(fm_t, fm_msg_freq, fm_car_freq, fm_dev, fm_amp)

        traces_fm = [
            {"t": fm_t, "sig": fm_msg, "name": "Message"},
            {"t": fm_t, "sig": fm_car, "name": "Carrier",    "color": PALETTE["accent2"]},
            {"t": fm_t, "sig": fm_sig, "name": "FM Signal",  "color": PALETTE["accent4"]},
        ]
        st.plotly_chart(plot_signals_overlay(traces_fm, title="FM Modulation"), use_container_width=True)


# ---------------------------------------------------------------------------
# TAB 6 – Signal Operations
# ---------------------------------------------------------------------------

with tab_ops:
    st.subheader("Signal Operations Playground")

    st.markdown(
        '<div class="info-callout">Combine two independent signals to explore addition, multiplication, scaling, time-shifting, and inversion.</div>',
        unsafe_allow_html=True,
    )

    op_c1, op_c2 = st.columns(2)
    with op_c1:
        st.markdown("**Signal A**")
        sig_a_wave = st.selectbox("Waveform A", list(WAVEFORM_GENERATORS.keys()), key="sig_a_wave")
        sig_a_freq = st.slider("Freq A (Hz)", 1, 200, 10, key="sig_a_freq")
        sig_a_amp  = st.slider("Amp A",  0.1, 5.0, 1.0, step=0.1, key="sig_a_amp")

    with op_c2:
        st.markdown("**Signal B**")
        sig_b_wave = st.selectbox("Waveform B", list(WAVEFORM_GENERATORS.keys()), index=1, key="sig_b_wave")
        sig_b_freq = st.slider("Freq B (Hz)", 1, 200, 30, key="sig_b_freq")
        sig_b_amp  = st.slider("Amp B",  0.1, 5.0, 0.5, step=0.1, key="sig_b_amp")

    t_ops, sig_a = generate_signal(sig_a_wave, sig_a_freq, sig_a_amp, 0.0, duration, fs)
    _,     sig_b = generate_signal(sig_b_wave, sig_b_freq, sig_b_amp, 0.0, duration, fs)

    sig_sum  = add_signals(sig_a, sig_b)
    sig_prod = multiply_signals(sig_a, sig_b)

    traces_ops = [
        {"t": t_ops, "sig": sig_a,   "name": "Signal A"},
        {"t": t_ops, "sig": sig_b,   "name": "Signal B",  "color": PALETTE["accent2"]},
        {"t": t_ops, "sig": sig_sum, "name": "A + B",     "color": PALETTE["accent3"]},
        {"t": t_ops, "sig": sig_prod,"name": "A × B",     "color": PALETTE["accent4"]},
    ]
    st.plotly_chart(plot_signals_overlay(traces_ops, title="Signal Combination"), use_container_width=True)

    # Show FFTs of combined signals
    fft_col1, fft_col2 = st.columns(2)
    with fft_col1:
        f_sum, m_sum, p_sum = compute_fft(sig_sum, fs)
        st.plotly_chart(plot_fft(f_sum, m_sum, p_sum), use_container_width=True)
    with fft_col2:
        f_prd, m_prd, p_prd = compute_fft(sig_prod, fs)
        st.plotly_chart(plot_fft(f_prd, m_prd, p_prd), use_container_width=True)

    # Download
    csv_ops = signals_to_csv(t_ops, {"sig_a": sig_a, "sig_b": sig_b,
                                      "sum": sig_sum, "product": sig_prod})
    st.download_button("⬇ Download Operations CSV", csv_ops,
                       file_name="signal_operations.csv", mime="text/csv")


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("---")
st.markdown(
    """
    <div style="text-align:center; color:#4A4F6A; font-family:'JetBrains Mono',monospace; font-size:0.75rem; padding:1rem 0">
        Signal Processing Visualizer &nbsp;|&nbsp; Built with Python · NumPy · SciPy · Plotly · Streamlit
        &nbsp;|&nbsp; ECE Portfolio Project
    </div>
    """,
    unsafe_allow_html=True,
)
