"""Paso 9. Figuras 1, 5, 6 y 7 del informe, a partir de las tablas que dejaron los pasos anteriores.

    python scripts/09_figuras.py [RUTA/tabla_ejes.csv]       -> figures/ (cada figura en .pdf y .png)

Dibuja fig1_envolvente (envolvente de una frase, normal e invertida; derived/features_acoustic.npz),
fig5_clasificador (análisis preliminar, AUC del clasificador por banda; notebooks/avance/resultados/),
fig6_isc_por_idioma (ISC e ISC residual por idioma; results/principal/medias_por_participante.csv) y
fig7_isc_en_el_tiempo (ISC a lo largo de la frase; results/exploratorio/isc_tiempo.*).

No calcula nada nuevo, solo medias entre participantes con sus intervalos. La Figura 8 la dibuja el paso 7 y
las figuras 2, 3, 4 y 9 salen de los cuadernos de notebooks/. Las dos funciones usan estilos distintos porque
se dibujaron en momentos distintos; se dejan así para que las figuras sean las del informe.
"""
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_habla.config import DERIVED, FS, RESULTS  # noqa: E402
from eeg_habla.datos import load_trials  # noqa: E402
from eeg_habla.estilo_figuras import (INK, INK2, LANG_COLOR, LANG_NAME, PEOPLE, commas, mean_ci, plt,  # noqa: E402
                                   zero_line)

OUT, EXP = ROOT / "figures", ROOT / "results" / "exploratorio"
TABLA_EJES = ROOT / "notebooks" / "avance" / "resultados" / "tabla_ejes.csv"


# =====================================================================================================
# Figuras 1 y 6 (estilo de eeg_habla/estilo_figuras.py)
# =====================================================================================================
def figuras_1_y_6():
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.linewidth": 0.6, "grid.linewidth": 0.5, "lines.linewidth": 1.3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    CONDS = ["itfw", "itbw", "spfw", "spbw", "jafw", "jabw"]
    LANGS = ["it", "sp", "ja"]


    def save(fig, name):
        fig.savefig(OUT / f"{name}.pdf")
        fig.savefig(OUT / f"{name}.png")
        plt.close(fig)
        print("  ", name)


    def panel(ax, letter, dx=-0.2):
        ax.text(dx, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


    def dot(ax, x, values, color, filled=True, horizontal=False):
        """Media entre participantes con su intervalo de confianza del 95 %."""
        m, h = mean_ci(values)
        ax.plot([x, x], [m - h, m + h], color=color, lw=2, zorder=3)
        ax.plot(x, m, "o", ms=6.5, mfc=color if filled else "white", mec=color, mew=1.4, zorder=4)


    # ---------------------------------------------------------------------- 1. efecto de la inversión sobre la envolvente
    T = load_trials().drop_duplicates("stem")
    feats = np.load(DERIVED / "features_acoustic.npz")
    sid = sorted(T[T.lg == "ja"].sid.unique())[0]                   # la frase que se mostró en el primer informe
    fw_env, bw_env = feats[f"{sid}|env"], feats[f"{sid}r|env"]
    fig, ax = plt.subplots(figsize=(5.4, 2.1))
    ax.plot(np.arange(len(fw_env)) / FS, fw_env, color=LANG_COLOR["ja"], label="Versión normal")
    ax.plot(np.arange(len(bw_env)) / FS, bw_env, color=INK2, ls=(0, (4, 2)), lw=1.0, label="Versión invertida")
    ax.set_xlabel("Tiempo desde el inicio de la frase (s)")
    ax.set_ylabel("Envolvente (u. normalizadas)")
    ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.16), borderaxespad=0, handlelength=2.2)
    commas(ax, "x", 1), commas(ax, "y", 0)
    save(fig, "fig1_envolvente")

    # ------------------------------------------------------------------- 2. ISC e ISC residual por idioma
    cells = pd.read_csv(RESULTS / "principal" / "medias_por_participante.csv")
    cell = lambda measure: cells[cells.measure == measure].set_index("subject")[CONDS]  # noqa: E731
    isc, res = cell("isc"), cell("isc_res_ac")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.75), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.42))
    ticks = []
    for k, lg in enumerate(LANGS):
        x0 = 2.6 * k
        pair = isc[[f"{lg}fw", f"{lg}bw"]].values
        a.plot([x0, x0 + 1], pair.T, color=PEOPLE, lw=0.6, alpha=0.85, zorder=2)
        dot(a, x0, pair[:, 0], LANG_COLOR[lg]), dot(a, x0 + 1, pair[:, 1], LANG_COLOR[lg], filled=False)
        a.text(x0 + 0.5, -0.115, LANG_NAME[lg], transform=a.get_xaxis_transform(), ha="center", va="top", color=INK)
        ticks += [x0, x0 + 1]
    a.set_xticks(ticks, ["N", "I"] * 3)
    a.set_xlim(-0.6, ticks[-1] + 0.6)
    a.tick_params(axis="x", length=0)
    zero_line(a)
    a.set_ylabel("ISC (z de Fisher)")
    commas(a, "y", 2)
    panel(a, "a", -0.17)

    D = np.column_stack([res[f"{lg}fw"] - res[f"{lg}bw"] for lg in LANGS])
    b.plot(np.arange(3), D.T, color=PEOPLE, lw=0.6, alpha=0.85, zorder=2)
    for j, lg in enumerate(LANGS):
        dot(b, j, D[:, j], LANG_COLOR[lg])
    b.set_xticks(np.arange(3), [LANG_NAME[lg] for lg in LANGS])
    b.set_xlim(-0.5, 2.5)
    b.tick_params(axis="x", length=0)
    zero_line(b)
    b.set_ylabel("ISC residual, normal − invertida")
    commas(b, "y", 2)
    panel(b, "b", -0.25)
    save(fig, "fig6_isc_por_idioma")


# =====================================================================================================
# Figuras 5 y 7 (estilo propio, definido aquí)
# =====================================================================================================
def figuras_5_y_7(tabla_ejes):
    matplotlib.rc_file_defaults()          # parte del estilo por defecto de matplotlib, no del de estilo_figuras
    COL = {"it": "#2a78d6", "sp": "#eb6834", "ja": "#1baf7a"}
    NAME = {"it": "Italiano", "sp": "Español", "ja": "Japonés"}
    INK, INK2, PEOPLE, GRID = "#1a1a1a", "#495057", "#adb5bd", "#e9ecef"
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "savefig.bbox": "tight",
        "font.family": ["Helvetica Neue", "Arial", "Nimbus Sans", "DejaVu Sans"],
        "axes.labelcolor": INK2, "axes.edgecolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "legend.frameon": False,
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.linewidth": 0.6, "grid.linewidth": 0.5, "lines.linewidth": 1.3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


    def es(x, d=2):
        return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


    def commas(ax, axis="y", d=2):
        f = matplotlib.ticker.FuncFormatter(lambda v, p: es(v + 0.0, d))
        (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


    def save(fig, name):
        fig.savefig(OUT / f"{name}.pdf")
        fig.savefig(OUT / f"{name}.png")
        plt.close(fig)


    # ---------------------------------------------------------------- clasificador por banda (análisis preliminar)
    E = pd.read_csv(tabla_ejes)
    E = E[E.version == "ajustada"]
    bands = ["delta", "theta", "alfa", "beta"]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.05), sharey=True)
    for ax, (lg, full) in zip(axes, [("it", "italiano"), ("sp", "español"), ("ja", "japonés")]):
        fr = E[(E.eje == "banda") & (E.idioma == full)].set_index("nivel")
        co = E[(E.eje == "banda_control") & (E.idioma == full)].set_index("nivel")
        x = np.arange(4)
        ax.axhline(0.5, color=INK2, lw=0.7, ls=(0, (3, 2)))
        ax.plot(x + 0.13, [co.loc[f"{b} (control)", "auc"] for b in bands], "s", color=PEOPLE, ms=4.5,
                label="Antes de la frase (control)")
        ax.plot(x - 0.13, [fr.loc[b, "auc"] for b in bands], "o", color=COL[lg], ms=6, label="Durante la frase")
        for i, b in enumerate(bands):
            if fr.loc[b, "p_corregido"] < 0.05:
                ax.text(i - 0.13, fr.loc[b, "auc"] + 0.008, "*", ha="center", va="bottom", fontsize=10, color=INK)
        ax.set_xticks(x, ["Delta", "Theta", "Alfa", "Beta"])
        ax.set_xlim(-0.6, 3.6)
        ax.set_title(NAME[lg], color=COL[lg], fontweight="bold", loc="left")
        commas(ax)
    axes[0].set_ylabel("AUC normal vs. invertida")
    axes[0].set_ylim(0.42, 0.62)
    h = [plt.Line2D([], [], marker="o", ls="", color=INK2, ms=6), plt.Line2D([], [], marker="s", ls="", color=PEOPLE, ms=4.5)]
    axes[2].legend(h, ["Durante la frase", "Antes de la frase"], loc="upper right", handletextpad=0.2, borderaxespad=0)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig5_clasificador")

    # ---------------------------------------------------------------- ISC a lo largo de la frase
    Z = np.load(EXP / "isc_tiempo.npz")
    M, c, frac = Z["M"], Z["centres"], Z["frac"]
    CL = pd.read_csv(EXP / "isc_en_el_tiempo_clusters.csv")
    sel = (c >= -1.0 - 1e-9) & (frac >= 0.5)
    x = c[sel]


    def band(ax, D, color, ls="-", label=None, alpha=0.16):
        D = D[np.isfinite(D[:, sel]).all(1)][:, sel]
        m, se = D.mean(0), D.std(0, ddof=1) / np.sqrt(len(D))
        ax.fill_between(x, m - se, m + se, color=color, alpha=alpha, lw=0)
        ax.plot(x, m, color=color, ls=ls, label=label)


    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.45), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    ax.axvspan(-0.5, 0.5, color=GRID, alpha=0.8, lw=0, zorder=0)
    band(ax, M[:, 0], COL["it"], "-", "Italiano normal")
    band(ax, M[:, 1], COL["it"], (0, (3, 1.6)), "Italiano invertido", alpha=0.08)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_ylabel("ISC en ventanas de 1 s ($z$)")
    ax.legend(loc="upper right", borderaxespad=0)
    ax = axes[1]
    ax.axvspan(-0.5, 0.5, color=GRID, alpha=0.8, lw=0, zorder=0)
    D = {"it": M[:, 0] - M[:, 1], "sp": M[:, 2] - M[:, 3], "ja": M[:, 4] - M[:, 5]}
    for lg in ["ja", "sp", "it"]:
        band(ax, D[lg], COL[lg], "-", NAME[lg])
    ax.axhline(0, color=INK2, lw=0.6)
    y0 = -0.047
    for k, lg in enumerate(["it", "sp"]):
        q = CL[(CL.contraste == lg) & (CL.p_cluster < 0.05)]
        for _, r in q.iterrows():
            ax.plot([r.desde_centro_s, r.hasta_centro_s], [y0 - 0.007 * k] * 2, color=COL[lg], lw=2.6, solid_capstyle="butt")
    ax.set_ylim(-0.062, 0.098)
    ax.set_ylabel("Normal − invertida en la ISC")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper right", borderaxespad=0)
    for ax in axes:
        ax.axvline(0, color=INK2, lw=0.8, ls=":")
        ax.set_xlabel("Centro de la ventana (s desde el inicio de la frase)")
        ax.set_xlim(x[0], x[-1])
        commas(ax, "y", 2)
        commas(ax, "x", 1)
    fig.subplots_adjust(wspace=0.32)
    save(fig, "fig7_isc_en_el_tiempo")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    figuras_1_y_6()
    figuras_5_y_7(sys.argv[1] if len(sys.argv) > 1 else TABLA_EJES)
    print("ok")
