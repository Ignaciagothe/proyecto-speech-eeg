"""Paso 1. Prepara los datos: tabla de ensayos, épocas de EEG a 100 Hz y rasgos acústicos de las frases.

    python scripts/01_preparar_datos.py

Lee los registros de EEGLAB de data/eeg_original/ y los audios de data/audio_raw/. Escribe en derived/
trials.csv, channels.npz, quality.csv, epochs/sXX.npz (eeg_habla/datos.py, unos 2 minutos) y
features_acoustic.npz, stimuli.json (eeg_habla/rasgos_acusticos.py). Los demás pasos parten de esos archivos.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eeg_habla.datos import build_cache  # noqa: E402
from eeg_habla.rasgos_acusticos import build_acoustic  # noqa: E402

if __name__ == "__main__":
    T = build_cache()
    print(f"{T.subject.nunique()} participants, {len(T)} trials logged, {int(T.kept.sum())} epochs retained")
    print(T.groupby("cond").kept.sum())
    info = build_acoustic()
    print("acoustic features for", len(info), "stimuli")
