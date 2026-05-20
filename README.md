# 📡 Signal Processing Visualizer

> An interactive, production-quality signal processing playground built with Python, Streamlit, NumPy, SciPy, and Plotly.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?style=flat-square&logo=streamlit)
![SciPy](https://img.shields.io/badge/SciPy-1.12%2B-8CAAE6?style=flat-square&logo=scipy)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 🎯 Project Overview

Signal Processing Visualizer is a full-featured DSP education and exploration tool that lets you:

- **Generate** five classic waveforms with fine-grained control over frequency, amplitude, phase, sampling rate, and duration.
- **Inject** Gaussian or uniform noise and observe the SNR in real time.
- **Filter** signals using zero-phase Butterworth low-pass, high-pass, band-pass, and band-stop designs.
- **Analyse** the frequency content via FFT with automatic peak detection.
- **Explore** aliasing and the Nyquist theorem interactively.
- **Modulate** signals using AM and FM schemes.
- **Combine** signals with addition, multiplication, scaling, time-shifting, and inversion.
- **Download** all processed signals as CSV and every chart as a PNG.

---

## ✨ Features

| Category | Details |
|---|---|
| **Signal Generator** | Sine, Cosine, Square, Triangle, Sawtooth · freq / amp / phase / fs / duration controls |
| **Noise Injection** | Gaussian, Uniform · adjustable σ · live SNR display |
| **Signal Operations** | Scale · Invert · Time-shift · Add · Multiply |
| **FFT Analysis** | Magnitude & phase spectrum · dB toggle · automatic peak detection |
| **Digital Filters** | Low-Pass, High-Pass, Band-Pass, Band-Stop (Butterworth, zero-phase) · order control |
| **Sampling & Aliasing** | Nyquist demo · configurable fs · aliasing visualisation |
| **Modulation** | AM (with modulation index) · FM (with frequency deviation) |
| **Export** | CSV download of any signal set · Plotly PNG download on every chart |

---

## 🖼 Screenshots

> _Add screenshots here after your first run._

| Time Domain | FFT Analysis | Filtering |
|:-----------:|:------------:|:---------:|
| ![Time Domain](screenshots/time_domain.png) | ![FFT](screenshots/fft.png) | ![Filter](screenshots/filter.png) |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or later
- `pip` package manager

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/signal-processing-visualizer.git
cd signal-processing-visualizer

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app
streamlit run app.py
```

The browser opens automatically at `http://localhost:8501`.

---

## 📖 Usage Guide

1. **Sidebar → Signal Generator** – choose a waveform and adjust frequency, amplitude, phase, sampling rate, and duration.
2. **Sidebar → Noise** – toggle noise on/off and set the noise level. The SNR metric updates live.
3. **Sidebar → Signal Operations** – apply scaling, time-shifting, or inversion to the signal before noise is added.
4. **Sidebar → Filter** – enable the filter, pick the type, and set cutoff frequencies.
5. **Tabs** – explore each analysis panel:
   - **⏱ Time Domain** – compare clean, noisy, and filtered waveforms.
   - **📊 FFT Analysis** – inspect the frequency spectrum with peak labels.
   - **🎚 Filtering** – see the filter's frequency response curve alongside before/after signals.
   - **🌀 Sampling & Aliasing** – interactively demonstrate the Nyquist theorem.
   - **📻 Modulation** – experiment with AM and FM parameters independently.
   - **🔧 Operations** – mix two arbitrary signals and view their combined FFT.

---

## 🗂 Project Structure

```
signal-processing-visualizer/
├── app.py                  # Streamlit entry point & UI
├── requirements.txt        # Python dependencies
├── README.md
├── src/
│   ├── signal_generator.py # Waveform generation & signal operations
│   ├── noise.py            # Noise injection & SNR computation
│   ├── filters.py          # Butterworth filter design & application
│   ├── fft_analysis.py     # FFT, peak detection, aliasing demo
│   ├── modulation.py       # AM & FM modulation
│   └── utils.py            # Plotly figure factory & CSV export
├── assets/                 # Static assets (logo, etc.)
└── screenshots/            # App screenshots for README
```

---

## 🛠 Tech Stack

| Library | Role |
|---|---|
| **Python 3.10+** | Core language |
| **Streamlit** | Web UI framework |
| **NumPy** | Array maths & signal arithmetic |
| **SciPy** | Filter design (`butter`, `sosfiltfilt`), FFT (`rfft`), waveforms |
| **Plotly** | Interactive charts |
| **Pandas** | CSV serialisation |

---

## 🔭 Future Improvements

- [ ] **Spectrogram** (STFT) view for non-stationary signals
- [ ] **IIR vs FIR** filter comparison mode
- [ ] **Chirp / sweep** signal generator
- [ ] **Multi-tone** composer (superimpose N sinusoids)
- [ ] **Real-time microphone** input via `sounddevice`
- [ ] **Export** processed signal as `.wav` audio file
- [ ] **Unit tests** via `pytest` for all `src/` modules
- [ ] **Docker** image for zero-setup deployment

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repo.
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "feat: add your feature"`
4. Push: `git push origin feature/your-feature`
5. Open a Pull Request.

Please follow [PEP 8](https://peps.python.org/pep-0008/) and add docstrings to any new functions.

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

## 👤 Author

Built as a GitHub portfolio project to demonstrate DSP fundamentals and Python software engineering skills.

> If you found this useful, please ⭐ the repo!
