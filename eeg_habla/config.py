"""Constantes comunes: rutas, etiquetas del diseño, frecuencias de muestreo y estilo de las figuras.

Todos los scripts importan desde aquí, así un cambio se aplica a todo el análisis.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EEG_DIR = ROOT / "data" / "eeg_original"
AUDIO_DIR = ROOT / "data" / "audio_raw"
DERIVED = ROOT / "derived"
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"

CONDS = ["itfw", "itbw", "spfw", "spbw", "jafw", "jabw"]
LANGS = {"it": "Italian", "sp": "Spanish", "ja": "Japanese"}

FS_RAW = 500            # Hz, EEG original
FS_EEG = 100            # Hz, épocas guardadas
FS = 50                 # Hz, frecuencia del análisis
T_MIN = -1.5            # s, inicio de la época
N_T100 = 500            # muestras por época a 100 Hz
TIMES100 = T_MIN + np.arange(N_T100) / FS_EEG
TIMES = TIMES100[::2]   # eje de tiempo a 50 Hz, 250 muestras
N_T = len(TIMES)
I0 = int(round(-T_MIN * FS))          # índice de muestra del inicio de la frase a 50 Hz

SCORE_START = 0.5       # s; la evaluación parte aquí (la respuesta al inicio no depende de la envolvente)
SEED = 20261127

BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0)}
BROAD = (1.0, 8.0)      # banda de los análisis de codificación y de ISC

# Región de interés frontocentral, fijada antes de ver los datos (etiquetas HydroCel GSN 128).
ROI_LABELS = ["E5", "E6", "E7", "E11", "E12", "E13", "E106", "E112", "Cz"]

# Colores: el idioma define el tono y la dirección (normal o invertida) el relleno o el estilo de línea.
COL = {"it": "#2a78d6", "sp": "#eb6834", "ja": "#1baf7a"}
INK, INK2, GRID, SURFACE, ALERT = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff", "#e34948"


def set_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": INK2, "axes.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "text.color": INK, "legend.frameon": False, "legend.fontsize": 7.5,
        "lines.linewidth": 1.4, "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    })
