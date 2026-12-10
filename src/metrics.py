"""Метрики качества детекции атак и оценки темпа"""
import numpy as np

def onset_metrics(reference: np.ndarray, detected: np.ndarray, tolerance: float = 0.05):
    """Сопоставляет истинные и найденные атаки в пределах tolerance секунд"""
    ref = np.asarray(reference, dtype=float)
    det = np.asarray(detected, dtype=float)
    used = set()
    errors = []
    tp = 0
    for r in ref:
        if len(det) == 0:
            continue
        order = np.argsort(np.abs(det-r))
        match = next((int(i) for i in order if int(i) not in used and abs(det[i]-r) <= tolerance), None)
        if match is not None:
            used.add(match)
            tp += 1
            errors.append(abs(det[match]-r))
    fp = max(0, len(det)-tp)
    fn = max(0, len(ref)-tp)
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    mae_ms = float(np.mean(errors)*1000) if errors else float("nan")
    return {"onset_mae_ms": mae_ms, "precision": precision, "recall": recall, "f1": f1,
            "true_onsets": int(len(ref)), "detected_onsets": int(len(det))}

def signal_levels(x: np.ndarray):
    """Возвращает пиковый уровень, RMS в dBFS и пик-фактор"""
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    rms = float(np.sqrt(np.mean(np.asarray(x)**2))) if len(x) else 0.0
    peak_db = 20*np.log10(max(peak, 1e-12))
    rms_db = 20*np.log10(max(rms, 1e-12))
    crest = peak/max(rms, 1e-12)
    return {"peak": peak, "peak_dbfs": peak_db, "rms": rms, "rms_dbfs": rms_db, "crest_factor": crest}

def snr_db(reference: np.ndarray, test: np.ndarray):
    """Вычисляет SNR тестового сигнала относительно эталона"""
    n = min(len(reference), len(test))
    s = np.asarray(reference[:n], dtype=float)
    e = np.asarray(test[:n], dtype=float)-s
    return float(10*np.log10((np.sum(s*s)+1e-15)/(np.sum(e*e)+1e-15)))
