import argparse, csv, json, time, sys
from pathlib import Path
import numpy as np
from src.audioio import read_audio, write_audio, list_audio
from src.processing import analyze_audio
from src.metrics import onset_metrics, signal_levels, snr_db
from src.plots import save_analysis_plots, save_experiment_plot
from src.synth import generate_dataset

def run(input_path: str, output: str, n_fft: int, hop: int, threshold: float, experiments: bool):
    """Обрабатывает аудиофайлы и сохраняет измерения и графики"""
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    files = list_audio(input_path)
    rows = []
    for path in files:
        x, fs, meta = read_audio(path)
        # Истинные метки для сгенерированных наборов извлекаются из имени и известного BPM.
        # Для произвольного реального файла метки отсутствуют, метрики детекции не вычисляются.
        stem = path.stem
        known = None
        for name, bpm in [("metronome",120.0),("rock",100.0),("jazz",90.0)]:
            if stem.startswith(name):
                known = (name, bpm)
                break
        if known:
            bpm_ref = known[1]
            beat = 60.0/bpm_ref
            true_onsets = np.arange(0, int((len(x)/fs)/beat)-1e-6) * beat
        else:
            bpm_ref = None
            true_onsets = np.array([])
        t0 = time.perf_counter()
        result = analyze_audio(x, fs, n_fft, hop, threshold)
        elapsed = time.perf_counter()-t0
        m = onset_metrics(true_onsets, result["onsets"]) if len(true_onsets) else {
            "onset_mae_ms": float("nan"), "precision": float("nan"), "recall": float("nan"),
            "f1": float("nan"), "true_onsets": 0, "detected_onsets": len(result["onsets"])}
        levels = signal_levels(x)
        row = {"file":path.name,"signal":known[0] if known else stem,
               "snr_db_input": next((int(s[3:]) for s in stem.split("_") if s.startswith("snr")), -1),
               "n_fft":n_fft,"hop":hop,"threshold":threshold,"estimated_bpm":result["bpm"],
               "reference_bpm":bpm_ref if bpm_ref is not None else "",
               "tempo_error_bpm":abs(result["bpm"]-bpm_ref) if bpm_ref is not None else "",
               **m,"processing_time_sec":elapsed,**levels}
        rows.append(row)
        prefix = out / stem
        save_analysis_plots(x, fs, result, true_onsets, str(prefix))
        # WAV результата — анализ не изменяет аудиоданные; сохраняется входной сигнал.
        write_audio(out / f"{stem}_analyzed.wav", x, fs)
        info = {"file":str(path),"sample_rate_hz":fs,"channels_original":meta["channels"],
                "bit_depth":meta["bits"],"duration_sec":meta["duration"],
                "peak_dbfs":levels["peak_dbfs"],"rms_dbfs":levels["rms_dbfs"],
                "crest_factor":levels["crest_factor"],"clipped_samples":meta["clipped_samples"],
                "detected_onsets_sec":result["onsets"].tolist(),"estimated_bpm":result["bpm"],
                "reference_bpm":bpm_ref}
        (out/f"{stem}_info.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
        print(f"{path.name}: fs={fs} Hz, duration={meta['duration']:.2f} s, "
              f"RMS={levels['rms_dbfs']:.2f} dBFS, attacks={len(result['onsets'])}, BPM={result['bpm']:.2f}")
    if experiments:
        exp_rows = []
        # 3 значения каждого ключевого параметра; 3 сигнала × 3 уровня шума
        for path in files:
            x, fs, _ = read_audio(path)
            stem = path.stem
            bpm_ref = next((b for n,b in [("metronome",120.0),("rock",100.0),("jazz",90.0)] if stem.startswith(n)), None)
            true = np.arange(0, int((len(x)/fs)/(60/bpm_ref))-1e-6)*(60/bpm_ref) if bpm_ref else np.array([])
            snr_level = next((int(s[3:]) for s in stem.split("_") if s.startswith("snr")), -1)
            name = next((n for n in ["metronome","rock","jazz"] if stem.startswith(n)),stem)
            for nf in (1024,2048,4096):
                for th in (1.0,1.5,2.0):
                    t0=time.perf_counter()
                    res=analyze_audio(x,fs,nf,220,th)
                    elapsed=time.perf_counter()-t0
                    met=onset_metrics(true,res["onsets"]) if len(true) else {}
                    exp_rows.append({"file":path.name,"signal":name,"snr_db":snr_level,
                                     "n_fft":nf,"threshold":th,"estimated_bpm":res["bpm"],
                                     "reference_bpm":bpm_ref if bpm_ref else "",
                                     "tempo_error_bpm":abs(res["bpm"]-bpm_ref) if bpm_ref else "",
                                     **met,"processing_time_sec":elapsed})
        if exp_rows:
            with (out/"experiments.csv").open("w",newline="",encoding="utf-8-sig") as f:
                w=csv.DictWriter(f,fieldnames=list(exp_rows[0].keys())); w.writeheader(); w.writerows(exp_rows)
            save_experiment_plot(exp_rows,out/"experiments_plot.png")
    if rows:
        with (out/"summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"Готово. Результаты: {out.resolve()}")

def main():
    """Разбирает параметры командной строки."""
    parser=argparse.ArgumentParser(description="ЛР19 вариант 7: спектральный поток и оценка темпа.")
    parser.add_argument("--input",required=True,help="WAV-файл или каталог с аудиофайлами")
    parser.add_argument("--output",required=True,help="Каталог результатов")
    parser.add_argument("--method",default="spectral_flux",choices=["spectral_flux"],help="Метод анализа")
    parser.add_argument("--n-fft",type=int,default=2048,help="Размер FFT-окна")
    parser.add_argument("--hop",type=int,default=220,help="Шаг STFT в отсчётах")
    parser.add_argument("--threshold",type=float,default=1.5,help="Множитель адаптивного порога")
    parser.add_argument("--no-experiments",action="store_true",help="Не запускать перебор параметров")
    args=parser.parse_args()
    try:
        run(args.input,args.output,args.n_fft,args.hop,args.threshold,not args.no_experiments)
    except Exception as exc:
        print(f"Ошибка: {exc}",file=sys.stderr); raise SystemExit(2)

if __name__=="__main__":
    main()
