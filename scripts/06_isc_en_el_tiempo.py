"""Paso 6. Hipótesis temporal: sincronía entre oyentes (ISC) a lo largo de la frase.

    python scripts/06_isc_en_el_tiempo.py

Calcula la ISC de cada ensayo en ventanas deslizantes de 1 s (paso de 0,1 s), con las mismas componentes del
análisis principal (results/cache/components.npy, paso 3). Una ventana cuenta para una frase solo si termina
antes que la frase. Escribe en results/exploratorio/ isc_tiempo.npz (participantes x condiciones x ventanas,
media de los ensayos, y centros de ventana), isc_en_el_tiempo.csv (diferencia normal menos invertida por idioma
y ventana, con t entre participantes) e isc_en_el_tiempo_clusters.csv (prueba de permutación por clusters en el
tiempo).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eeg_habla import estimulos as St  # noqa: E402
from eeg_habla.config import CONDS, RESULTS, SEED, TIMES  # noqa: E402

WIN, STEP, FS = 1.0, 0.1, 50
S = pd.read_csv(RESULTS / "medidas_por_ensayo.csv")
T = pd.read_csv(Path(__file__).resolve().parents[1] / "derived" / "trials.csv")
S = S.merge(T[["subject", "trial", "cond"]], on=["subject", "trial"], how="left")
comp = np.load(RESULTS / "cache" / "components.npy").astype(np.float64)       # ensayos x tiempo x componentes
dur = St.durations()
starts = np.arange(-1.5, 3.5 - WIN + 1e-9, STEP)
centres = starts + WIN / 2
n_w, L = len(starts), int(WIN * FS)
i0 = [int(round((s - TIMES[0]) * FS)) for s in starts]


def win_corr(a, b):
    """a, b: tiempo x componentes. Devuelve ventanas x componentes (r de Pearson en cada ventana)."""
    out = np.empty((n_w, a.shape[1]))
    for k, i in enumerate(i0):
        x, y = a[i:i + L] - a[i:i + L].mean(0), b[i:i + L] - b[i:i + L].mean(0)
        out[k] = (x * y).sum(0) / np.sqrt((x ** 2).sum(0) * (y ** 2).sum(0) + 1e-20)
    return out


z = np.full((len(S), n_w), np.nan)
for stem, rows in S.groupby("stem").groups.items():
    rows = np.asarray(rows)
    if len(rows) < 3:
        continue
    c = comp[rows]
    total = c.sum(0)
    ok = starts + WIN <= dur[stem] + 1e-9                    # la ventana termina dentro de la frase
    for j, r in enumerate(rows):
        zz = np.nanmean(np.arctanh(win_corr(c[j], (total - c[j]) / (len(rows) - 1))), axis=1)
        z[r] = np.where(ok, zz, np.nan)

subs = sorted(S.subject.unique())
M = np.full((len(subs), len(CONDS), n_w), np.nan)
for a, sub in enumerate(subs):
    for b, cond in enumerate(CONDS):
        m = ((S.subject == sub) & (S.cond == cond)).values
        if m.sum():
            M[a, b] = np.nanmean(z[m], axis=0)
frac = np.array([np.mean([starts[k] + WIN <= d for d in dur.values()]) for k in range(n_w)])
np.savez(RESULTS / "exploratorio" / "isc_tiempo.npz", M=M, centres=centres, starts=starts, subs=np.array(subs),
         conds=np.array(CONDS), frac=frac)


def cluster_test(D, n_perm=5000, seed=SEED, sel=None):
    """Prueba de permutación por clusters en el tiempo (cambio de signo por participante, masa de t)."""
    if sel is not None:
        D = D[:, sel]
    D = D[np.isfinite(D).all(1)]
    n = len(D)
    thr = stats.t.ppf(0.975, n - 1)

    def tvals(X):
        return X.mean(0) / (X.std(0, ddof=1) / np.sqrt(len(X)))

    def clusters(t):
        out, k = [], 0
        while k < len(t):
            if abs(t[k]) > thr:
                j = k
                while j + 1 < len(t) and abs(t[j + 1]) > thr and np.sign(t[j + 1]) == np.sign(t[k]):
                    j += 1
                out.append((k, j, t[k:j + 1].sum()))
                k = j + 1
            else:
                k += 1
        return out

    t = tvals(D)
    obs = clusters(t)
    rng = np.random.default_rng(seed)
    null = np.zeros(n_perm)
    for p in range(n_perm):
        cl = clusters(tvals(D * rng.choice([-1.0, 1.0], size=(n, 1))))
        null[p] = max([abs(c[2]) for c in cl], default=0.0)
    return t, [(a, b, m, (1 + (null >= abs(m)).sum()) / (1 + n_perm)) for a, b, m in obs], n


sel = np.where((starts >= -1.5) & (frac >= 0.5))[0]           # ventanas con al menos la mitad de las frases
rows, cl_rows = [], []
contrasts = {"it": M[:, 0] - M[:, 1], "sp": M[:, 2] - M[:, 3], "ja": M[:, 4] - M[:, 5]}
contrasts["it_menos_desconocidos"] = contrasts["it"] - (contrasts["sp"] + contrasts["ja"]) / 2
contrasts["desconocidos"] = (contrasts["sp"] + contrasts["ja"]) / 2
contrasts["todas"] = np.nanmean(M, axis=1)
contrasts["it_menos_ja"] = contrasts["it"] - contrasts["ja"]
for name, D in contrasts.items():
    t, cl, n = cluster_test(D, sel=sel)
    Dok = D[np.isfinite(D[:, sel]).all(1)][:, sel]
    for k, w in enumerate(sel):
        se = Dok[:, k].std(ddof=1) / np.sqrt(n)
        rows.append({"contraste": name, "centro_s": round(centres[w], 2), "n": n, "media": Dok[:, k].mean(),
                     "ee": se, "t": t[k], "p": 2 * stats.t.sf(abs(t[k]), n - 1), "frac_frases": frac[w]})
    for a, b, m, p in cl:
        cl_rows.append({"contraste": name, "desde_centro_s": round(centres[sel[a]], 2),
                        "hasta_centro_s": round(centres[sel[b]], 2), "masa_t": m, "p_cluster": p, "n": n})
pd.DataFrame(rows).to_csv(RESULTS / "exploratorio" / "isc_en_el_tiempo.csv", index=False)
pd.DataFrame(cl_rows).to_csv(RESULTS / "exploratorio" / "isc_en_el_tiempo_clusters.csv", index=False)
print(pd.DataFrame(cl_rows).to_string())
st = pd.DataFrame(rows)
for name in ["it", "sp", "ja", "it_menos_desconocidos", "desconocidos"]:
    q = st[st.contraste == name]
    print(name); print(q[["centro_s", "media", "t", "p", "frac_frases"]].round(3).iloc[::2].to_string(index=False))
