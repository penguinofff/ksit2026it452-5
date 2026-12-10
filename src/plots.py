"""Построение графиков анализа ритмического аудио"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

def save_analysis_plots(x, fs, result, true_onsets, out_prefix: str):
    """Сохраняет осциллограмму, спектр, спектрограмму, flux и автокорреляцию"""
    p = Path(out_prefix)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(len(x))/fs
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(t, x, lw=0.45, color="black", label="Сигнал")
    for i, v in enumerate(true_onsets):
        ax.axvline(v, color="green", alpha=0.18, lw=0.8, label="Истинные атаки" if i==0 else None)
    for i, v in enumerate(result["onsets"]):
        ax.axvline(v, color="red", alpha=0.55, lw=0.9, linestyle="--", label="Найденные атаки" if i==0 else None)
    ax.set(xlabel="Время, с", ylabel="Амплитуда", title="Осциллограмма и моменты атак")
    ax.legend(loc="upper right", ncol=3); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(str(p)+"_wave.png", dpi=160); plt.close(fig)

    f, ps = signal.periodogram(x, fs, window="hann", nfft=8192)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(f, 20*np.log10(np.maximum(np.sqrt(ps),1e-9)), color="black", lw=.8)
    ax.set_xlim(0, min(10000, fs/2)); ax.set(xlabel="Частота, Гц", ylabel="Амплитуда, дБ", title="Амплитудный спектр (окно Ханна)")
    ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(str(p)+"_spectrum.png", dpi=160); plt.close(fig)

    f, tt, z = signal.stft(x, fs, window="hann", nperseg=1024, noverlap=768)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.pcolormesh(tt, f, 20*np.log10(np.maximum(np.abs(z),1e-7)), shading="auto", cmap="magma", vmin=-90, vmax=-15)
    ax.set_ylim(0, min(8000, fs/2)); ax.set(xlabel="Время, с", ylabel="Частота, Гц", title="Спектрограмма, дБ")
    fig.colorbar(ax.collections[0], ax=ax, label="Уровень, дБ"); fig.tight_layout()
    fig.savefig(str(p)+"_spectrogram.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(result["frame_times"], result["flux"], color="black", lw=.8, label="Spectral Flux")
    if len(result["onsets"]):
        idx = np.clip(np.round(result["onsets"]*fs/220 if False else result["onsets"]*0).astype(int),0,0)
    ax.set(xlabel="Время, с", ylabel="Нормированный поток", title="Спектральный поток и детекция атак")
    for i, v in enumerate(result["onsets"]):
        ax.axvline(v, color="red", alpha=.35, lw=.8, label="Детектированные атаки" if i==0 else None)
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(str(p)+"_flux.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.5))
    if len(result["autocorr"]):
        ax.plot(result["ac_times"], result["autocorr"], color="black")
        ax.set_xlim(0, min(2.0, result["ac_times"][-1]))
    ax.set(xlabel="Задержка, с", ylabel="Нормированная АКФ", title=f"Автокорреляция огибающей; оценка {result['bpm']:.1f} BPM")
    ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(str(p)+"_autocorr.png", dpi=160); plt.close(fig)

def save_experiment_plot(rows, out_path):
    """Строит графики F1 и ошибки темпа для экспериментальных конфигураций"""
    import pandas as pd
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, grp in df.groupby("signal"):
        means = grp.groupby("n_fft")[["f1","tempo_error_bpm"]].mean()
        axes[0].plot(means.index, means["f1"], marker="o", label=name)
        axes[1].plot(means.index, means["tempo_error_bpm"], marker="o", label=name)
    axes[0].set(xlabel="Размер FFT, отсчётов", ylabel="F1", title="Качество детекции атак")
    axes[1].set(xlabel="Размер FFT, отсчётов", ylabel="Ошибка темпа, BPM", title="Ошибка оценки темпа")
    for ax in axes: ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(out_path, dpi=170); plt.close(fig)
