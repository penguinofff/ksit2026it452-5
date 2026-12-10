# Лабораторная работа №5, вариант 7

Тема: обнаружение музыкальных атак методом спектрального потока и оценка темпа по автокорреляции огибающей.

## Состав проекта
- `main.py` — CLI, обработка файлов и эксперименты;
- `src/audioio.py` — чтение/запись аудио;
- `src/synth.py` — генерация трёх воспроизводимых ритмических сигналов и шума;
- `src/processing.py` — STFT, Spectral Flux, детекция атак, автокорреляция;
- `src/metrics.py` — MAE атак, Precision, Recall, F1, уровни, SNR;
- `src/plots.py` — осциллограммы, спектры, спектрограммы, flux, АКФ;
- `sounds/` — WAV-файлы (создаются скриптом);
- `results/` — графики, CSV, JSON и WAV с результатами анализа.

## Установка (Windows / PyCharm)
Открой Terminal в PyCharm в корне проекта:
```bash
python -m pip install -r requirements.txt
python generate_sample.py
python main.py --input sounds --output results --method spectral_flux
```
В PyCharm в **Run → Edit Configurations → Script parameters** можно указать:
```text
--input sounds --output results --method spectral_flux
```
Working directory — корневая папка проекта.

## Параметры
`--n-fft` — размер окна FFT; `--hop` — шаг STFT; `--threshold` — множитель адаптивного порога.  
`python main.py --help` выводит справку.

## Метод
Spectral Flux вычисляется как сумма положительных приращений модулей спектра между соседними кадрами:
`SF(m) = sum_k max(0, |X(m,k)| - |X(m-1,k)|)`.
Пики потока соответствуют атакам. Темп оценивается по положению максимума автокорреляции огибающей в диапазоне 60–180 BPM.

## Эксперименты
Скрипт проверяет 3 размера FFT (1024, 2048, 4096) и 3 порога (1.0, 1.5, 2.0) на трёх ритмических сигналах и трёх уровнях шума (20, 10, 0 dB SNR). Результат — `results/experiments.csv`.
