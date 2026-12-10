"""Генерация воспроизводимых ритмических тестовых сигналов"""
from pathlib import Path
import numpy as np
from scipy import signal
from .audioio import write_audio

def _kick(fs: int, duration: float, seed: int) -> np.ndarray:
    """Синтезирует короткий низкочастотный удар"""
    n = int(fs * duration)
    t = np.arange(n) / fs
    f = 95 * np.exp(-t * 18) + 42
    phase = 2 * np.pi * np.cumsum(f) / fs
    return (np.sin(phase) * np.exp(-t * 12)).astype(float)

def _snare(fs: int, duration: float, seed: int) -> np.ndarray:
    """Синтезирует короткий шумовой удар с тональным телом"""
    rng = np.random.default_rng(seed)
    n = int(fs * duration)
    t = np.arange(n) / fs
    noise = rng.normal(0, 1, n)
    b, a = signal.butter(2, [900, 7000], btype="bandpass", fs=fs)
    noise = signal.lfilter(b, a, noise)
    return (0.65 * noise * np.exp(-t * 22) + 0.2 * np.sin(2*np.pi*180*t)*np.exp(-t*16))

def _hat(fs: int, duration: float, seed: int) -> np.ndarray:
    """Синтезирует короткий высокочастотный хай-хэт"""
    rng = np.random.default_rng(seed)
    n = int(fs * duration)
    t = np.arange(n) / fs
    noise = rng.normal(0, 1, n)
    b, a = signal.butter(2, 5500, btype="highpass", fs=fs)
    return 0.3 * signal.lfilter(b, a, noise) * np.exp(-t * 65)

def make_rhythm(name: str, bpm: float, fs: int = 22050, bars: int = 8, seed: int = 42):
    """Создаёт чистый ритмический фрагмент, список истинных атак и доли"""
    beat = 60.0 / bpm
    duration = bars * 4 * beat + 0.5
    x = np.zeros(int(duration * fs), dtype=float)
    onsets = []
    rng = np.random.default_rng(seed)
    for k in range(bars * 4):
        t = k * beat
        onsets.append(t)
        start = int(t * fs)
        accent = (k % 4 == 0)
        if name == "metronome":
            tone = 1800 if accent else 1200
            d = 0.055
            n = int(d * fs)
            tt = np.arange(n) / fs
            hit = np.sin(2*np.pi*tone*tt) * np.exp(-tt*55)
        elif name == "rock":
            if k % 4 in (0, 2):
                hit = _kick(fs, 0.18, seed + k)
            else:
                hit = _snare(fs, 0.18, seed + k)
            if accent:
                hit *= 1.0
            else:
                hit *= 0.8
        else:  # jazz: меняется тембр и акцент, но пульс остаётся известным
            if k % 4 == 0:
                hit = _kick(fs, 0.18, seed + 2*k)
            elif k % 4 == 2:
                hit = _snare(fs, 0.18, seed + 2*k)
            else:
                hit = _hat(fs, 0.12, seed + 2*k)
            hit *= 0.85 if k % 2 else 1.0
        end = min(len(x), start + len(hit))
        x[start:end] += hit[:end-start]
    # плавный fade-out
    fade_n = min(int(0.03*fs), len(x)//4)
    x[-fade_n:] *= np.linspace(1, 0, fade_n)
    x /= max(np.max(np.abs(x)), 1e-12)
    return x, np.asarray(onsets), duration

def add_noise(x: np.ndarray, snr_db: float, seed: int = 7) -> np.ndarray:
    """Добавляет белый шум с заданным отношением сигнал/шум"""
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=len(x))
    rms_x = np.sqrt(np.mean(x*x))
    rms_n = np.sqrt(np.mean(noise*noise))
    noise *= rms_x / (10**(snr_db/20)) / max(rms_n, 1e-12)
    y = x + noise
    return y / max(np.max(np.abs(y)), 1.0)

def generate_dataset(folder: str | Path, fs: int = 22050):
    """Создаёт три ритмических сигнала с тремя уровнями белого шума"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    specs = [("metronome", 120.0), ("rock", 100.0), ("jazz", 90.0)]
    records = []
    for idx, (name, bpm) in enumerate(specs):
        clean, onsets, duration = make_rhythm(name, bpm, fs, bars=8, seed=42+idx)
        write_audio(folder / f"{name}_clean.wav", clean, fs)
        for snr in (20, 10, 0):
            noisy = add_noise(clean, snr, seed=100+idx*10+snr)
            write_audio(folder / f"{name}_snr{snr}.wav", noisy, fs)
            records.append({"name": name, "bpm": bpm, "snr": snr, "onsets": onsets, "clean": clean, "noisy": noisy, "fs": fs})
    return records
