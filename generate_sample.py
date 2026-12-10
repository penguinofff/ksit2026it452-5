"""Генерирует синтетический набор ритмических WAV-сигналов"""
from src.synth import generate_dataset
if __name__ == "__main__":
    records = generate_dataset("sounds")
    print(f"Создано файлов: {len(records)*2}")
