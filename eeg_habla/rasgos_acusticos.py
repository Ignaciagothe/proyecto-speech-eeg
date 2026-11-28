"""Representaciones acústicas de los estímulos, todas a 50 Hz y desde el inicio de la frase.

    envelope      envolvente de banda ancha, |señal analítica| ** 0.6
    spectrogram   espectrograma de envolventes de 8 bandas gammatone, con la misma compresión
    onsets        derivada temporal de cada banda del espectrograma, rectificada a media onda (subidas acústicas)
    offsets       derivada negativa de cada banda, rectificada a media onda (bajadas). Al invertir el audio cada
                  subida pasa a ser una bajada, así que un modelo con ambos tipos de borde puede expresar lo que
                  la inversión le hace al sonido.
"""
import json

import numpy as np
import soundfile as sf
from scipy.signal import gammatone, hilbert, lfilter, resample_poly

from .config import AUDIO_DIR, DERIVED, FS

N_BANDS = 8


def audio_files():
    return {p.stem: p for p in sorted(AUDIO_DIR.rglob("*.wav"))}


def erb_space(lo, hi, n):
    """Frecuencias centrales equiespaciadas en la escala ERB (Glasberg y Moore)."""
    e = np.linspace(21.4 * np.log10(4.37e-3 * lo + 1), 21.4 * np.log10(4.37e-3 * hi + 1), n)
    return (10 ** (e / 21.4) - 1) / 4.37e-3


def acoustic_features(wave, sr):
    """Devuelve la envolvente (T,), el espectrograma (T, 8), los onsets (T, 8) y los offsets (T, 8) a 50 Hz."""
    assert sr % FS == 0, "the audio rate must be a multiple of the analysis rate"
    down = lambda x: np.clip(resample_poly(x, 1, sr // FS, axis=0, padtype="line"), 0, None)   # 22050 / 441 = 50
    env = down(np.abs(hilbert(wave)) ** 0.6)
    bands = []
    for fc in erb_space(100, 8000, N_BANDS):
        b, a = gammatone(fc, "iir", fs=sr)
        bands.append(down(np.abs(hilbert(lfilter(b, a, wave))) ** 0.6))
    spec = np.stack(bands, axis=1)
    slope = np.diff(spec, axis=0, prepend=spec[:1])
    return env, spec, np.clip(slope, 0, None), np.clip(-slope, 0, None)


def build_acoustic():
    """Calcula los rasgos acústicos de cada estímulo y los guarda en derived/features_acoustic.npz (arreglos con clave '<stem>|<name>')."""
    out, info = {}, {}
    for stem, path in audio_files().items():
        wave, sr = sf.read(path)
        env, spec, onset, offset = acoustic_features(wave, sr)
        out[f"{stem}|env"], out[f"{stem}|spec"], out[f"{stem}|onset"], out[f"{stem}|offset"] = env, spec, onset, offset
        info[stem] = {"dur": len(wave) / sr, "n": len(env)}
    # una escala global por familia de rasgos: el silencio queda en cero y las bandas conservan su tamaño relativo
    for name in ("env", "spec", "onset", "offset"):
        sd = np.std(np.concatenate([v.ravel() for k, v in out.items() if k.endswith("|" + name)]))
        for k in out:
            if k.endswith("|" + name):
                out[k] = (out[k] / sd).astype(np.float32)
    np.savez(DERIVED / "features_acoustic.npz", **out)
    (DERIVED / "stimuli.json").write_text(json.dumps(info, indent=1))
    return info

