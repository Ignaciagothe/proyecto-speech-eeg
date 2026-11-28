"""Lectura de los rasgos de los estímulos guardados en disco."""
import json

import numpy as np

from .config import DERIVED


def durations():
    return {k: v["dur"] for k, v in json.loads((DERIVED / "stimuli.json").read_text()).items()}


def acoustic(names=("spec", "onset", "offset")):
    """Diccionario nombre del estímulo -> arreglo (T, F) con los rasgos acústicos pedidos, uno al lado del otro."""
    z = np.load(DERIVED / "features_acoustic.npz")
    stems = sorted({k.split("|")[0] for k in z.files})
    return {s: np.hstack([np.atleast_2d(z[f"{s}|{n}"].T).T for n in names]) for s in stems}

