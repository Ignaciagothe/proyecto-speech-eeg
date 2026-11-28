"""Paso 2. Validación previa, sin mirar las condiciones: se juntan los ensayos de cada participante.

    python scripts/02_validacion_previa.py        -> results/validacion_previa.json

Los parámetros del análisis (tres combinaciones de electrodos, regularización de 0,3) se fijaron con los datos
agrupados, antes de comparar condiciones. Aquí se recalcula esa evidencia: ISC y ajuste del modelo acústico
por componente con tres valores de regularización, nivel de azar de la ganancia acústica (rasgos reasignados
entre frases) y fiabilidad por mitades de la ISC por frase. Sale también la ISC media sobre todas las
condiciones que cita el informe (0,052; t(18) = 16,0). No se lee ninguna etiqueta de condición.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eeg_habla import modelos as M, estimulos as St  # noqa: E402
from eeg_habla.config import RESULTS, SEED  # noqa: E402

RESULTS.mkdir(exist_ok=True)
dur = St.durations()
ds = M.load_dataset(durations=dur)
A, P = St.acoustic(), M.position_basis(dur)
sub = ds.table.subject.values
subs = np.unique(sub)


def per_comp(r):
    """Media por participante del z de Fisher, por componente, con todos los ensayos juntos."""
    z = np.arctanh(r)
    return np.array([np.nanmean(z[sub == s], 0) for s in subs])


def tstat(m):
    m = np.atleast_2d(m.T).T
    return (m.mean(0) / (m.std(0, ddof=1) / np.sqrt(len(m)))).tolist()


comp = lambda r: np.array([np.nanmean(M.composite(r)[sub == s]) for s in subs])       # compuesto por participante
out = {"n_trials": int(len(sub)), "n_participants": int(len(subs))}

# 1. componentes y regularización --------------------------------------------------------------------------
out["components"] = {}
for gamma in (0.05, 0.3, 0.6):
    R = M.Runner(ds, gamma=gamma, n_comp=6)
    isc, enc = per_comp(R.isc()[0]), per_comp(R.encode([P, A]).r_trial)
    out["components"][str(gamma)] = {"isc_mean": isc.mean(0).tolist(), "isc_t": tstat(isc),
                                     "enc_mean": enc.mean(0).tolist(), "enc_t": tstat(enc)}
    print("gamma", gamma, "ISC t", np.round(tstat(isc), 1), "ENC t", np.round(tstat(enc), 1), flush=True)

# 2. valores agrupados de las medidas y nivel de azar de la ganancia acústica --------------------------------
R = M.Runner(ds, gamma=0.3, n_comp=3)
isc_r = R.isc()[0]
eP, eA = R.encode([P], keep=True), R.encode([P, A], keep=True)
res_r = R.isc(partial=eA.pred)[0]
isc, res, gain = comp(isc_r), comp(res_r), comp(eA.r_trial) - comp(eP.r_trial)
null = np.array([(comp(r) - comp(eP.r_trial)).mean() for r in R.null_encode([P, A], n_perm=20)])
out["pooled"] = {"isc": float(isc.mean()), "isc_t": tstat(isc)[0], "isc_res_ac": float(res.mean()),
                 "isc_res_ac_t": tstat(res)[0], "gain_ac": float(gain.mean()), "gain_ac_t": tstat(gain)[0],
                 "gain_ac_null": null.tolist()}
print("pooled ISC %.4f (t %.1f), residual ISC %.4f (t %.1f)" % (isc.mean(), tstat(isc)[0], res.mean(), tstat(res)[0]))
print("acoustic gain over position %.4f (t %.1f); re-paired features: mean %.4f, max %.4f"
      % (gain.mean(), tstat(gain)[0], null.mean(), null.max()))

# 3. fiabilidad por mitades de la ISC por frase ------------------------------------------------------
rng = np.random.default_rng(SEED + 3)
z = M.composite(isc_r)
rel = []
for _ in range(200):
    a, b = [], []
    for s in ds.stems:
        rows = rng.permutation(ds.rows_of(s))
        h = len(rows) // 2
        a.append(np.nanmean(z[rows[:h]])), b.append(np.nanmean(z[rows[h:]]))
    rel.append(np.corrcoef(a, b)[0, 1])
out["isc_split_half_over_stimuli"] = float(np.mean(rel))
print("split-half reliability of per-stimulus ISC: %.2f" % np.mean(rel))

(RESULTS / "validacion_previa.json").write_text(json.dumps(out, indent=1))
print("written", RESULTS / "validacion_previa.json")
