"""Спектральный поток, детекция атак и оценка темпа"""
import numpy as np
from scipy import signal
from scipy.ndimage import median_filter

def spectral_flux(x: np.ndarray, fs: int, n_fft: int = 2048, hop: int = 220):
    """Вычисляет положительный спектральный поток по STFT"""
    if n_fft < 256 or hop < 1:
        raise ValueError("n_fft должен быть >=256, hop >=1")
    _, times, z = signal.stft(x, fs=fs, window="hann", nperseg=n_fft,
                              noverlap=n_fft-hop, nfft=n_fft,
                              boundary="zeros", padded=True)
    mag = np.abs(z)
    diff = np.diff(mag, axis=1, prepend=mag[:, :1])
    flux = np.sum(np.maximum(diff, 0.0), axis=0)
    if np.max(flux) > 0:
        flux = flux / np.max(flux)
    return times, flux

def detect_onsets(x: np.ndarray, fs: int, n_fft: int = 2048,
                  hop: int = 220, threshold: float = 1.5):
    """Находит атаки по пикам спектрального потока с адаптивным порогом"""
    times, flux = spectral_flux(x, fs, n_fft, hop)
    # Локальная медиана и робастная оценка разброса; размер окна около 0.5 с.
    win = max(5, int(round(0.5 * fs / hop)) | 1)
    base = median_filter(flux, size=win, mode="nearest")
    residual = np.maximum(flux - base, 0)
    med = np.median(residual)
    mad = np.median(np.abs(residual - med))
    robust_scale = max(1.4826 * mad, 0.15 * float(np.percentile(residual, 90)), 1e-6)
    height = med + threshold * robust_scale
    min_distance = max(1, int(round(0.22 * fs / hop)))
    peaks, props = signal.find_peaks(residual, height=height, distance=min_distance,
                                     prominence=max(0.015, 0.35*height))
    return times[peaks], times, flux, peaks

def estimate_tempo(onset_env: np.ndarray, fs: int, hop: int,
                   min_bpm: float = 60, max_bpm: float = 180):
    """Оценивает темп по максимуму автокорреляции огибающей атак"""
    env = np.asarray(onset_env, dtype=float)
    env = env - np.mean(env)
    if np.max(np.abs(env)) < 1e-10:
        return 0.0, np.array([]), np.array([])
    ac = signal.correlate(env, env, mode="full", method="fft")[len(env)-1:]
    if ac[0] > 0:
        ac = ac / ac[0]
    frame_rate = fs / hop
    lag_min = max(1, int(np.floor(frame_rate * 60 / max_bpm)))
    lag_max = min(len(ac)-1, int(np.ceil(frame_rate * 60 / min_bpm)))
    if lag_max <= lag_min:
        return 0.0, np.arange(len(ac))/frame_rate, ac
    segment = ac[lag_min:lag_max+1]
    peaks, _ = signal.find_peaks(segment)
    if len(peaks):
        best = lag_min + int(peaks[np.argmax(segment[peaks])])
    else:
        best = lag_min + int(np.argmax(segment))
    bpm = 60.0 * frame_rate / best
    return float(bpm), np.arange(len(ac))/frame_rate, ac

def analyze_audio(x: np.ndarray, fs: int, n_fft: int = 2048, hop: int = 220, threshold: float = 1.5):
    """Выполняет обнаружение атак и оценку темпа."""
    onset_times, frame_times, flux, peaks = detect_onsets(x, fs, n_fft, hop, threshold)
    bpm, ac_times, ac = estimate_tempo(flux, fs, hop)
    return {"onsets": onset_times, "frame_times": frame_times, "flux": flux,
            "peak_frames": peaks, "bpm": bpm, "ac_times": ac_times, "autocorr": ac}
