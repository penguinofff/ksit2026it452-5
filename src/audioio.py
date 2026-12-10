"""Чтение и запись аудиофайлов"""
from pathlib import Path
from typing import Tuple
import numpy as np
import soundfile as sf

def read_audio(path: str | Path) -> Tuple[np.ndarray, int, dict]:
    """Читает аудио любого поддерживаемого libsndfile формата и нормирует его"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    data, fs = sf.read(str(path), always_2d=True, dtype="float32")
    info = sf.info(str(path))
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if data.size == 0:
        raise ValueError(f"Пустой аудиофайл: {path}")
    mono = data.mean(axis=1)
    meta = {
        "samplerate": int(fs), "channels": int(data.shape[1]),
        "subtype": str(info.subtype), "frames": int(data.shape[0]),
        "duration": float(data.shape[0] / fs), "peak": peak,
        "rms": float(np.sqrt(np.mean(mono ** 2))),
        "clipped_samples": int(np.sum(np.abs(data) >= 0.999)),
        "bits": {"PCM_16":16, "PCM_24":24, "PCM_32":32, "FLOAT":32, "DOUBLE":64}.get(str(info.subtype), 0)
    }
    return mono.astype(np.float64), int(fs), meta

def write_audio(path: str | Path, x: np.ndarray, fs: int) -> None:
    """Сохраняет сигнал в WAV PCM-16 с защитой от перегрузки"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(x, dtype=np.float64)
    peak = np.max(np.abs(y)) if y.size else 0.0
    if peak > 1.0:
        y = y / peak * 0.999
    y = np.clip(y, -1.0, 0.999)
    sf.write(str(path), y, fs, subtype="PCM_16")

def list_audio(path: str | Path) -> list[Path]:
    """Возвращает WAV/FLAC/OGG-файлы из файла или каталога"""
    p = Path(path)
    if p.is_file():
        return [p]
    if not p.exists():
        raise FileNotFoundError(f"Путь не найден: {p}")
    result = sorted([q for q in p.iterdir() if q.suffix.lower() in {".wav", ".flac", ".ogg"}])
    if not result:
        raise ValueError(f"В каталоге нет аудиофайлов: {p}")
    return result
