"""Paso 7. Hipótesis espacial: ¿dónde está la ventaja del italiano y se parece a la respuesta auditiva?

    python scripts/07_mapas_y_componentes.py [CARPETA_CON_EPOCAS]

Tres partes, que escriben en results/exploratorio/:

mapas_por_condicion() calcula el potencial evocado por participante y condición en seis ventanas de tiempo y
cuenta cuántos electrodos difieren entre frase normal e invertida, frente a lo esperado por azar (5000
permutaciones). Escribe mapas_electrodos_distintos.csv.

clusters_espaciales() hace una prueba de permutación por clusters de electrodos vecinos. Escribe
mapas_clusters.csv.

componentes_y_parecido() calcula la diferencia normal menos invertida de la ISC en cada una de las tres
combinaciones de electrodos y el parecido de sus mapas con el de la respuesta al inicio del sonido. Escribe
isc_por_componente.csv, parecido_entre_mapas.csv y figures/fig8_componentes (Figura 8 del informe).

La primera parte repite el cálculo de notebooks/03_topografias.ipynb (Figura 9) y lee las mismas épocas,
derived/notebooks/, que crea notebooks/01_revision_de_datos.ipynb. Ese cuaderno se ejecuta antes que este
paso. Las otras dos partes usan lo que deja la primera.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402

mne.set_log_level("ERROR")
ROOT = Path(__file__).resolve().parents[1]
EXP, OUT = ROOT / "results" / "exploratorio", ROOT / "figures"


# =====================================================================================================
# 1. Mapas del potencial evocado: electrodos que difieren entre frase normal e invertida
# =====================================================================================================
def mapas_por_condicion(DER):
    """DER: carpeta con epochs_100hz.npz y trials.csv (la caché de notebooks/01_revision_de_datos.ipynb)."""
    FS, N_T = 100, 500
    TIMES = -1.5 + np.arange(N_T) / FS
    WINDOWS = {"-0,5 a 0 s (antes)": (-0.5, 0.0), "80-120 ms": (0.08, 0.12), "180-260 ms": (0.18, 0.26),
               "300-400 ms": (0.30, 0.40), "0,5-1 s": (0.5, 1.0), "1-2 s": (1.0, 2.0)}
    LANGS = ["it", "sp", "ja"]
    E = np.load(DER / "epochs_100hz.npz")
    T = pd.read_csv(DER / "trials.csv")
    subs = sorted(T.subject.unique())
    pos = E["posiciones"]
    hp = butter(2, 0.5, btype="high", fs=FS, output="sos")
    base = (TIMES >= -1.0) & (TIMES < -0.55)
    wmask = {w: (TIMES >= a) & (TIMES < b) for w, (a, b) in WINDOWS.items()}
    n_ch = len(E["canales"])
    M = {c: np.full((len(subs), n_ch, len(WINDOWS)), np.nan) for c in [l + d for l in LANGS for d in ("fw", "bw")]}
    for s, sub in enumerate(subs):
        for c in M:
            k = f"eeg_{sub}_{c}"
            if k in E:
                x = sosfiltfilt(hp, E[k].astype(float), axis=-1)
                x -= x[:, :, base].mean(-1, keepdims=True)
                erp = x.mean(0)
                M[c][s] = np.stack([erp[:, m].mean(-1) for m in wmask.values()], axis=1)
        print(sub, flush=True)

    np.savez(EXP / "topo_maps_cond.npz", ventanas=np.array(list(WINDOWS)), subs=np.array(subs), pos=pos,
             **{c: M[c] for c in M})
    rng = np.random.default_rng(20261127)
    rows, D_all = [], {}
    for lg in LANGS:
        D = M[lg + "fw"] - M[lg + "bw"]
        D = D[np.isfinite(D[:, 0, 0])]
        D_all[lg] = D
        n = len(D)
        thr = stats.t.ppf(0.995, n - 1)

        def count(X):
            t = X.mean(0) / (X.std(0, ddof=1) / np.sqrt(len(X)))
            return (np.abs(t) > thr).sum(0), t

        obs, t = count(D)
        null = np.zeros((5000, len(WINDOWS)), int)
        for p in range(5000):
            null[p] = count(D * rng.choice([-1.0, 1.0], size=(n, 1, 1)))[0]
        for j, w in enumerate(WINDOWS):
            rows.append({"idioma": lg, "ventana": w, "n": n, "electrodos": int(obs[j]),
                         "positivos": int(((t[:, j] > thr)).sum()), "negativos": int(((t[:, j] < -thr)).sum()),
                         "azar_media": null[:, j].mean(), "azar_p95": np.percentile(null[:, j], 95),
                         "p_perm": (1 + (null[:, j] >= obs[j]).sum()) / 5001,
                         "p_perm_max_ventanas": (1 + (null[:, 1:].max(1) >= obs[j]).sum()) / 5001,
                         "dif_abs_media_uV": float(np.abs(D.mean(0)[:, j]).mean())})
    R = pd.DataFrame(rows)
    R.to_csv(EXP / "mapas_electrodos_distintos.csv", index=False)
    np.savez(EXP / "topo_diff.npz", pos=pos, canales=E["canales"], ventanas=np.array(list(WINDOWS)),
             **{f"dif_{lg}": D_all[lg].mean(0) for lg in LANGS},
             **{f"t_{lg}": D_all[lg].mean(0) / (D_all[lg].std(0, ddof=1) / np.sqrt(len(D_all[lg]))) for lg in LANGS})
    print(R.round(4).to_string())


# =====================================================================================================
# 2. Prueba por clusters de electrodos vecinos
# =====================================================================================================
def clusters_espaciales():
    """Dos electrodos son vecinos si están a menos de DIST cm; la masa de un cluster es la suma de |t|."""
    Z = np.load(EXP / "topo_maps_cond.npz")
    win = [str(w) for w in Z["ventanas"]]
    pos = Z["pos"]
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    nn = np.sort(d, axis=1)[:, 1]
    DIST = 1.6 * np.median(nn)
    ADJ = (d < DIST) & (d > 0)
    print(f"distancia al vecino más cercano: mediana {np.median(nn):.2f} cm; umbral {DIST:.2f} cm; "
          f"vecinos por electrodo: mediana {int(np.median(ADJ.sum(1)))}, mín {ADJ.sum(1).min()}, máx {ADJ.sum(1).max()}")


    def clusters(t, thr):
        """Lista de (signo, índices, masa) de los clusters de un mapa de valores t."""
        out = []
        for sign in (1, -1):
            m = (sign * t) > thr
            idx = np.where(m)[0]
            if len(idx) == 0:
                continue
            n, lab = connected_components(csr_matrix(ADJ[np.ix_(idx, idx)]), directed=False)
            for k in range(n):
                mem = idx[lab == k]
                out.append((sign, mem, float(np.abs(t[mem]).sum())))
        return out


    def tmap(X):
        return X.mean(0) / (X.std(0, ddof=1) / np.sqrt(len(X)))


    rng = np.random.default_rng(20261127)
    rows = []
    post = [i for i, w in enumerate(win) if "antes" not in w]
    for lg in ["it", "sp", "ja"]:
        D = Z[lg + "fw"] - Z[lg + "bw"]
        D = D[np.isfinite(D[:, 0, 0])]
        n = len(D)
        thr = stats.t.ppf(0.995, n - 1)
        null = np.zeros((5000, len(win)))
        for p in range(5000):
            s = rng.choice([-1.0, 1.0], size=(n, 1, 1))
            tt = tmap(D * s)
            null[p] = [max([c[2] for c in clusters(tt[:, j], thr)], default=0.0) for j in range(len(win))]
        t = tmap(D)
        for j, w in enumerate(win):
            for sign, mem, mass in sorted(clusters(t[:, j], thr), key=lambda c: -c[2]):
                rows.append({"idioma": lg, "ventana": w, "signo": "+" if sign > 0 else "-", "electrodos": len(mem),
                             "masa_t": mass, "p_mapa": (1 + (null[:, j] >= mass).sum()) / 5001,
                             "p_cinco_ventanas": (1 + (null[:, post].max(1) >= mass).sum()) / 5001,
                             "y_medio_cm": float(pos[mem, 0].mean()), "x_medio_cm": float(pos[mem, 1].mean()),
                             "dif_media_uV": float(D.mean(0)[mem, j].mean()), "n": n})
    R = pd.DataFrame(rows)
    R.to_csv(EXP / "mapas_clusters.csv", index=False)
    print(R.round(4).to_string())


# =====================================================================================================
# 3. ISC por combinación de electrodos y parecido entre mapas (Figura 8)
# =====================================================================================================
def componentes_y_parecido():
    """Diferencia normal menos invertida de la ISC por componente, parecido entre mapas y figura."""
    COL = {"it": "#2a78d6", "sp": "#eb6834", "ja": "#1baf7a"}
    NAME = {"it": "Italiano", "sp": "Español", "ja": "Japonés"}
    INK, INK2, PEOPLE, GRID = "#1a1a1a", "#495057", "#adb5bd", "#e9ecef"
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "savefig.bbox": "tight",
        "font.family": "DejaVu Sans", "axes.labelcolor": INK2, "axes.edgecolor": INK2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "legend.frameon": False,
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.linewidth": 0.6, "grid.linewidth": 0.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    # ------------------------------------------------------------------ (1) ISC por componente
    S = pd.read_csv(ROOT / "results" / "medidas_por_ensayo.csv")
    T = pd.read_csv(ROOT / "derived" / "trials.csv")
    S = S.merge(T[["subject", "trial", "cond"]], on=["subject", "trial"])
    rows, D = [], {}
    for k in (1, 2, 3):
        S["z"] = np.arctanh(S[f"isc_c{k}"].clip(-0.999, 0.999))
        m = S.groupby(["subject", "cond"]).z.mean().unstack()
        d = {lg: (m[lg + "fw"] - m[lg + "bw"]) for lg in COL}
        d["it_menos_ja"] = d["it"] - d["ja"]
        d["it_menos_desconocidos"] = d["it"] - (d["sp"] + d["ja"]) / 2
        D[k] = d
        for name, v in d.items():
            v = v.dropna()
            t, p = stats.ttest_1samp(v, 0)
            h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            rows.append({"componente": k, "contraste": name, "n": len(v), "media": v.mean(), "ic_lo": v.mean() - h,
                         "ic_hi": v.mean() + h, "t": t, "p": p, "dz": v.mean() / v.std(ddof=1),
                         "isc_media_global": m.mean().mean()})
    R = pd.DataFrame(rows)
    R.to_csv(EXP / "isc_por_componente.csv", index=False)
    print(R.round(4).to_string())

    # ------------------------------------------------------------------ (2) parecido entre mapas
    Z = np.load(EXP / "topo_maps_cond.npz")
    win = list(Z["ventanas"])
    conds = ["itfw", "itbw", "spfw", "spbw", "jafw", "jabw"]
    i_on, i_late = win.index("180-260 ms"), win.index("1-2 s")
    aud_sub = np.nanmean(np.stack([Z[c][:, :, i_on] for c in conds]), axis=0)            # participantes x canales
    aud = np.nanmean(aud_sub, axis=0)
    dif_sub = Z["itfw"][:, :, i_late] - Z["itbw"][:, :, i_late]
    ok = np.isfinite(dif_sub[:, 0])
    dif = dif_sub[ok].mean(0)
    pattern = np.load(ROOT / "results" / "cache" / "acoustic_model.npz")["pattern"]
    pattern = pattern / np.abs(pattern).max(0)
    pattern *= np.sign(pattern[np.abs(pattern).argmax(0), np.arange(pattern.shape[1])])


    def r(a, b):
        return float(np.corrcoef(a, b)[0, 1])


    sim = [{"a": "italiano normal-invertida 1-2 s", "b": "respuesta al inicio 180-260 ms", "r": r(dif, aud)}]
    for k in range(3):
        sim.append({"a": f"componente {k + 1}", "b": "respuesta al inicio 180-260 ms", "r": r(pattern[:, k], aud)})
        sim.append({"a": f"componente {k + 1}", "b": "italiano normal-invertida 1-2 s", "r": r(pattern[:, k], dif)})
    # por participante: su mapa de diferencia frente al mapa auditivo de los demás
    zz = []
    for s in np.where(ok)[0]:
        others = np.nanmean(np.delete(aud_sub, s, axis=0), axis=0)
        zz.append(np.arctanh(r(dif_sub[s], others)))
    t, p = stats.ttest_1samp(zz, 0)
    sim.append({"a": "por participante: dif. italiana 1-2 s vs. mapa auditivo de los demás", "b": f"t({len(zz) - 1})={t:.2f}, p={p:.3f}",
                "r": float(np.tanh(np.mean(zz)))})
    # cada participante: su mapa auditivo frente al de los demás (referencia de cuánto puede valer r)
    zz2 = [np.arctanh(r(aud_sub[s], np.nanmean(np.delete(aud_sub, s, axis=0), axis=0))) for s in range(len(aud_sub))]
    sim.append({"a": "referencia: mapa auditivo de cada participante vs. el de los demás", "b": "", "r": float(np.tanh(np.mean(zz2)))})
    pd.DataFrame(sim).to_csv(EXP / "parecido_entre_mapas.csv", index=False)
    print(pd.DataFrame(sim).round(3).to_string())

    # ------------------------------------------------------------------ figura
    ch = np.load(ROOT / "derived" / "channels.npz")
    labels = [str(c) for c in ch["labels"]]
    montage = mne.channels.make_dig_montage(ch_pos={n: np.array([-y, x, z]) / 100 for n, (x, y, z) in zip(labels, ch["xyz"])},
                                            coord_frame="head")
    info = mne.create_info(labels, 100, "eeg")
    info.set_montage(montage)
    fig = plt.figure(figsize=(6.9, 3.9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], width_ratios=[1, 1, 1, 1], hspace=0.3, wspace=0.42)
    maps = [(pattern[:, 0], "Componente 1"), (pattern[:, 1], "Componente 2"), (pattern[:, 2], "Componente 3"),
            (aud / np.abs(aud).max(), "Respuesta al inicio\ndel sonido (180–260 ms)")]
    for j, (v, ttl) in enumerate(maps):
        ax = fig.add_subplot(gs[0, j])
        im, _ = mne.viz.plot_topomap(v, info, axes=ax, show=False, cmap="RdBu_r", vlim=(-1, 1), contours=4,
                                     sensors="k.", sphere=None, extrapolate="head")
        for ln in ax.lines:
            ln.set_markersize(1.3)
        ax.set_title(ttl, fontsize=8, pad=3, color=INK if j < 3 else INK2)
    first = None
    for k in (1, 2, 3):
        ax = fig.add_subplot(gs[1, k - 1], sharey=first)
        first = first or ax
        for i, lg in enumerate(["it", "sp", "ja"]):
            v = D[k][lg].dropna().values
            m = v.mean()
            h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            ax.plot([i, i], [m - h, m + h], color=COL[lg], lw=2, zorder=3)
            ax.plot(i, m, "o", ms=6.5, mfc=COL[lg], mec="white", mew=1, zorder=4)
        ax.axhline(0, color=INK2, lw=0.7)
        ax.set_xticks([0, 1, 2], ["Ital.", "Esp.", "Jap."])
        ax.set_xlim(-0.6, 2.6)
        ax.tick_params(axis="x", length=0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, p: f"{x + 0.0:.2f}".replace(".", ",").replace("-", "−")))
        if k == 1:
            ax.set_ylabel("Normal − invertida en la ISC")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
    ax = fig.add_subplot(gs[1, 3])
    rr = [r(pattern[:, k], aud) for k in range(3)]
    ax.bar([0, 1, 2], rr, color=INK2, width=0.6)
    for i, v in enumerate(rr):
        ax.text(i, v + 0.03, f"{v:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks([0, 1, 2], ["C1", "C2", "C3"])
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1], ["0", "0,5", "1"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Parecido con el mapa auditivo ($r$)")
    fig.savefig(OUT / "fig8_componentes.pdf")
    fig.savefig(OUT / "fig8_componentes.png")
    print("ok")


if __name__ == "__main__":
    EXP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    mapas_por_condicion(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "derived" / "notebooks")
    clusters_espaciales()
    componentes_y_parecido()
