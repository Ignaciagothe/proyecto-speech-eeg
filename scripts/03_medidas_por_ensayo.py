"""Paso 3. Una medida por ensayo, calculada sin mirar las condiciones.

    python scripts/03_medidas_por_ensayo.py

La única etiqueta de diseño que se lee es la dirección (normal o invertida), para entrenar los modelos
acústicos por dirección del análisis de sensibilidad. No se resume nada por condición. Escribe
results/medidas_por_ensayo.csv (una fila por ensayo retenido: ISC, ISC residual sin el modelo acústico, ajuste
del modelo acústico y reconstrucción de la envolvente, en z de Fisher), results/medidas_por_frase.csv (una fila
por frase) y results/cache/ (combinaciones de electrodos, predicciones y pesos que usan los pasos siguientes).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eeg_habla import modelos as M, estimulos as St  # noqa: E402
from eeg_habla.config import FS_EEG, RESULTS, TIMES100  # noqa: E402
from eeg_habla.datos import load_channels, load_subject  # noqa: E402
from eeg_habla.decodificador_envolvente import score_all, stimulus_table  # noqa: E402

GAMMA, N_COMP = 0.3, 3                   # fijados con los datos agrupados en scripts/02_validacion_previa.py
CACHE = RESULTS / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
t_start = time.time()

dur = St.durations()
ds = M.load_dataset(durations=dur)
T = ds.table
A, P = St.acoustic(), M.position_basis(dur)
R = M.Runner(ds, gamma=GAMMA, n_comp=N_COMP)
out = T[["subject", "trial", "stem", "sid", "fold"]].copy()
stim = pd.DataFrame({"stem": ds.stems})
pooled = lambda z: float(pd.Series(z).groupby(T.subject.values).mean().mean())       # media de las medias por participante


def log(*a):
    print(f"[{time.time() - t_start:6.0f}s]", *a, flush=True)


# ---------------------------------------------------------------------------------- 1. sin modelo: ISC
isc, n_others = R.isc()
out["isc"], out["n_others"] = M.composite(isc), n_others
for d in range(N_COMP):
    out[f"isc_c{d + 1}"] = np.arctanh(isc[:, d])
out["isc_pair"] = M.composite(R.isc(pairwise=True)[0])
log("ISC pooled", round(pooled(out.isc), 4))

# -------------------------------------------------------------------------- 2. posición y rasgos acústicos
eP = R.encode([P], keep=True)
eA = R.encode([P, A], keep=True)
out["enc_pos"], out["enc_ac"] = eP.z(), eA.z()
out["gain_ac"] = out.enc_ac - out.enc_pos
for d in range(N_COMP):
    out[f"enc_ac_c{d + 1}"] = np.arctanh(eA.r_trial[:, d])
out["isc_res_pos"] = M.composite(R.isc(partial=eP.pred)[0])
res_ac = R.isc(partial=eA.pred)[0]
out["isc_res_ac"] = M.composite(res_ac)
for d in range(N_COMP):
    out[f"isc_res_ac_c{d + 1}"] = np.arctanh(res_ac[:, d])
out["isc_res_ac_pair"] = M.composite(R.isc(partial=eA.pred, pairwise=True)[0])
stim["grp_pos"], stim["grp_ac"] = M.composite(eP.r_group), M.composite(eA.r_group)
log("acoustic gain pooled", round(pooled(out.gain_ac), 4))

# tamaño de la respuesta que el modelo acústico predice solo desde el audio (sin la parte de posición)
X, bands = R.design([P, A])
fold_of = dict(zip(ds.stems, R.fold_of))
pred_ac = {s: X[s][:, bands[1]] @ eA.weights[fold_of[s]][bands[1]] for s in ds.stems}
stim["pred_sd_ac"] = [float(np.sqrt((pred_ac[s][R.masks[s]] ** 2).mean())) for s in ds.stems]
np.savez(CACHE / "acoustic_model.npz", weights=eA.weights, band_pos=[bands[0].start, bands[0].stop],
         band_ac=[bands[1].start, bands[1].stop], lam=eA.lam, W=np.array(R.W),
         pattern=M.forward_pattern(R.stats, np.mean(R.W, axis=0)), lags=M.LAGS)

# sensibilidad: modelos acústicos por dirección y ventana fija de 0,5 a 2,0 s
rev = T.rev.values
e_dir = [R.encode([P, A], train_rows=rev == k, lam_from=None) for k in (0, 1)]
out["enc_ac_dir"] = np.where(rev == 0, e_dir[0].z(), e_dir[1].z())
R2 = M.Runner(ds, gamma=GAMMA, n_comp=N_COMP, stop=2.0)
e2P = R2.encode([P], keep=True)
e2A = R2.encode([P, A], keep=True)
out["isc_fix"] = M.composite(R2.isc()[0])
out["isc_res_ac_fix"] = M.composite(R2.isc(partial=e2A.pred)[0])
out["gain_ac_fix"] = e2A.z() - e2P.z()
log("sensitivity variants done")


np.save(CACHE / "components.npy", R.comp)                       # ensayos x tiempo x componentes (filtros entrenados con otros datos)
np.savez(CACHE / "predictions.npz", stems=np.array(ds.stems),
         pos=np.stack([eP.pred[s] for s in ds.stems]), ac=np.stack([eA.pred[s] for s in ds.stems]))

# --------------------------------------------------------------------- 3. covariables y reconstrucción de la envolvente
labels, _ = load_channels()
posterior = [labels.index(c) for c in ["E62", "E67", "E70", "E71", "E72", "E75", "E76", "E77", "E83"]]
alpha = []
for sub in sorted(T.subject.unique()):
    eeg, rows = load_subject(sub)
    seg = eeg[:, posterior][:, :, (TIMES100 >= -1.0) & (TIMES100 < 0)].astype(float)
    seg = (seg - seg.mean(-1, keepdims=True)) * np.hanning(seg.shape[-1])
    f = np.fft.rfftfreq(seg.shape[-1], 1 / FS_EEG)
    power = (np.abs(np.fft.rfft(seg)) ** 2)[:, :, (f >= 8) & (f <= 12)].mean((1, 2))
    alpha.append(pd.DataFrame({"subject": sub, "trial": rows.trial.values, "prestim_alpha": np.log(power)}))
out = out.merge(pd.concat(alpha), on=["subject", "trial"], validate="one_to_one")

v1_file = RESULTS / "envolvente_por_ensayo.csv"
if not v1_file.exists():
    score_all().to_csv(v1_file, index=False)
v1 = pd.read_csv(v1_file)
out = out.merge(v1, on=["subject", "trial"], validate="one_to_one")
_, _, asym = stimulus_table()
stim["asym"] = stim.stem.map(asym)
stim["dur"] = stim.stem.map(dur)

out.to_csv(RESULTS / "medidas_por_ensayo.csv", index=False)
stim.to_csv(RESULTS / "medidas_por_frase.csv", index=False)
log("written", len(out), "trials,", out.shape[1], "columns")
