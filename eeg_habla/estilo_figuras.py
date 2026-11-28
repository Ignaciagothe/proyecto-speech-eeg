"""Estilo común de las figuras del proyecto: un gráfico por figura, texto en español y coma decimal.

Uso en un cuaderno:

    from eeg_habla.estilo_figuras import *
    fig, ax = new_figure()
    ...
    title(ax, "Título", "Qué muestra el gráfico")
    finish(fig, "nombre_del_archivo")
"""
import locale
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy import stats

FIGS = Path("figures")

# Cada idioma conserva su color en todas las figuras; las demás series usan los colores de acento.
LANG_COLOR = {"it": "#2a78d6", "sp": "#eb6834", "ja": "#1baf7a"}
LANG_NAME = {"it": "Italiano", "sp": "Español", "ja": "Japonés"}
MAIN, SECOND, THIRD = "#3b5bdb", "#e8590c", "#0ca678"
INK, INK2, PEOPLE, GRID = "#1a1a1a", "#495057", "#adb5bd", "#e9ecef"
BRAIN = "RdBu_r"                                    # mapas del cuero cabelludo: rojo = positivo, azul = negativo

mpl.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "figure.dpi": 120, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11.5,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 12, "axes.labelcolor": INK2, "axes.edgecolor": INK2, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.9, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "text.color": INK, "legend.frameon": False, "legend.fontsize": 10.5,
    "lines.linewidth": 2.2, "lines.solid_capstyle": "round",
})
try:                                                # números en español en los ejes
    locale.setlocale(locale.LC_NUMERIC, "es_ES.UTF-8")
    mpl.rcParams["axes.formatter.use_locale"] = True
except locale.Error:
    pass


def es(x, decimals=2):
    """Número como texto en español (coma decimal)."""
    return f"{x:.{decimals}f}".replace(".", ",").replace("-", "−")


class _Commas(mpl.ticker.Formatter):
    """Etiquetas de los ejes con coma decimal y los decimales necesarios para escribir cada marca exacta."""

    def __init__(self, decimals):
        self.minimum = self.decimals = decimals

    def set_locs(self, locs):
        self.locs = locs
        d = self.minimum
        while d < 6 and any(abs(round(float(v), d) - float(v)) > 1e-9 for v in locs):
            d += 1                                  # por ejemplo, marcas cada 0.025 necesitan tres decimales, no dos
        self.decimals = d

    def __call__(self, x, pos=None):
        x = round(float(x), self.decimals) + 0.0    # + 0.0 convierte -0.0 en 0.0
        return es(x, self.decimals)


def commas(ax, axis="y", decimals=2):
    """Coma decimal en un eje, con al menos `decimals` decimales (más si el espaciado de las marcas lo pide)."""
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(_Commas(decimals))


def new_figure(width=7.8, height=4.6):
    return plt.subplots(figsize=(width, height))


def title(ax, main, sub=None):
    """Título en negrita con una línea gris opcional debajo que dice qué muestra el gráfico."""
    lines = 0 if not sub else 1 + sub.count("\n")
    ax.set_title(main, pad=12 + 15.5 * lines)
    if sub:
        ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, 7), textcoords="offset points",
                    va="bottom", ha="left", fontsize=10.5, color=INK2, linespacing=1.3)


def finish(fig, name=None, pdf=False):
    """Muestra la figura; si se da un nombre, también la guarda como figures/<name>.png (y .pdf si se pide)."""
    if name:
        FIGS.mkdir(exist_ok=True)
        fig.savefig(FIGS / f"{name}.png")
        if pdf:
            fig.savefig(FIGS / f"{name}.pdf")
    plt.show()
    plt.close(fig)


def zero_line(ax, axis="y"):
    (ax.axhline if axis == "y" else ax.axvline)(0, color=INK2, lw=0.9, zorder=1)


def band(ax, x, table, color=MAIN, label=None, ls="-", marker=None):
    """Línea de la media con una banda de ± 1 error estándar. `table`: las filas siguen a x y las columnas son participantes."""
    table = np.asarray(table, float)
    m = np.nanmean(table, axis=1)
    se = np.nanstd(table, axis=1, ddof=1) / np.sqrt(np.isfinite(table).sum(axis=1))
    ax.fill_between(x, m - se, m + se, color=color, alpha=0.18, lw=0)
    ax.plot(x, m, color=color, ls=ls, marker=marker, ms=6, label=label)


def mean_ci(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def paired(ax, table, labels, color=MAIN):
    """Una línea fina por participante a lo largo de las columnas de `table`; punto grande = media, barra = intervalo al 95%."""
    table = np.asarray(table, float)
    x = np.arange(table.shape[1])
    ax.plot(x, table.T, color=PEOPLE, lw=0.9, alpha=0.8, zorder=2)
    for j in x:
        m, h = mean_ci(table[:, j])
        ax.plot([j, j], [m - h, m + h], color=color, lw=3, zorder=3)
        ax.plot(j, m, "o", ms=11, mfc=color, mec="white", mew=1.5, zorder=4)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.tick_params(axis="x", length=0)


def boxes(ax, groups, order, color=MAIN):
    """Una caja por participante: mediana, cuartiles y percentiles 5 a 95."""
    ax.boxplot([groups[s] for s in order], positions=range(len(order)), widths=0.6, whis=(5, 95), showfliers=False,
               patch_artist=True, boxprops=dict(facecolor=color, edgecolor="white", lw=1, alpha=0.85),
               medianprops=dict(color="white", lw=2), whiskerprops=dict(color=color, lw=1.2), capprops=dict(lw=0))
    ax.set_xticks(range(len(order)), order, rotation=90, fontsize=9.5)
    ax.tick_params(axis="x", length=0)


def hbars(ax, labels, values, color=MAIN, fmt=lambda v: es(v, 0) + " %"):
    """Barras horizontales con el valor escrito al final de cada barra."""
    ax.barh(range(len(values)), values, height=0.55, color=color, edgecolor="white")
    for i, v in enumerate(values):
        ax.annotate(fmt(v), (v, i), xytext=(7, 0), textcoords="offset points", va="center", fontsize=11, color=INK,
                    fontweight="bold", zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_yticks(range(len(values)), labels)
    ax.set_ylim(len(values) - 0.45, -0.55)
    ax.set_xlim(0, max(values) * 1.18)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)


def scalp(ax, values, info, vmax, mask=None, contours=4):
    """Mapa del cuero cabelludo visto desde arriba (nariz hacia arriba): puntos chicos = electrodos, puntos grandes = electrodos en `mask`."""
    image, _ = mne.viz.plot_topomap(
        values, info, axes=ax, show=False, cmap=BRAIN, vlim=(-vmax, vmax), contours=contours, sensors="k.",
        mask=mask, mask_params=dict(marker="o", markerfacecolor=INK, markeredgecolor="white", markeredgewidth=0.6,
                                    markersize=4.2))
    for line in ax.lines:                                   # puntos de los electrodos chicos y discretos
        if line.get_marker() == "." :
            line.set_markersize(1.6)
            line.set_alpha(0.55)
    return image


def color_scale(fig, image, cax, label, orientation="horizontal"):
    cb = fig.colorbar(image, cax=cax, orientation=orientation)
    cb.set_label(label, fontsize=10.5, color=INK2)
    cb.ax.tick_params(labelsize=9.5, length=2)
    cb.outline.set_visible(False)
    return cb


__all__ = ["FIGS", "LANG_COLOR", "LANG_NAME", "MAIN", "SECOND", "THIRD", "INK", "INK2", "PEOPLE", "GRID", "BRAIN", "es",
           "commas", "new_figure", "title", "finish", "zero_line", "band", "mean_ci", "paired", "boxes", "hbars", "scalp",
           "color_scale", "plt", "mpl", "np"]
