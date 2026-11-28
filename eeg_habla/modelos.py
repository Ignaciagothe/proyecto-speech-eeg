"""Modelos de codificación en un subespacio compartido y correlación entre oyentes (ISC), con validación cruzada por frases.

Ninguna función de este módulo lee la etiqueta de condición. La única variable de agrupación es la identidad de la
frase, para que la versión normal y la invertida de una misma frase queden en el mismo pliegue.

Procedimiento para un pliegue externo (12 pliegues de 9 frases = 18 estímulos):
  1. CorrCA: filtros espaciales que maximizan la correlación entre participantes, calculados con los estímulos de entrenamiento.
  2. Modelo de codificación: una función de respuesta temporal con ridge por bandas para todo el grupo, que va de
     los rasgos del estímulo con retardos a los componentes de CorrCA y se ajusta con los estímulos de entrenamiento
     de todos los participantes. Las dos penalizaciones ridge (banda acústica, banda del modelo) se eligen con una
     validación cruzada interna dentro del conjunto de entrenamiento.
  3. Puntajes sobre los estímulos que quedaron fuera, para cada participante y ensayo:
       isc   correlación entre el componente del participante y el promedio de los demás participantes,
             opcionalmente después de quitarle a cada participante la predicción de un modelo (ISC parcial)
       enc   correlación entre el componente del participante y la predicción del modelo
     y además la misma predicción evaluada contra la respuesta promedio del grupo (un valor por estímulo).
"""
from dataclasses import dataclass

import numpy as np
from scipy import linalg

from .config import BROAD, FS, FS_EEG, I0, N_T, SCORE_START, SEED, TIMES
from .datos import bandpass, load_subject, load_trials

LAGS = np.arange(0, 28, 2)                     # 0 a 520 ms en pasos de 40 ms (muestras a 50 Hz)
SMOOTH = np.array([0.25, 0.5, 0.25])           # los predictores se suavizan para que los pasos de 40 ms no pierdan información
LAMBDAS = np.array([1e-2, 1e-1, 1e0, 1e1, 1e2])
N_FOLDS, N_INNER = 12, 4
FIT = TIMES >= 0                               # muestras usadas para ajustar CorrCA y el modelo de codificación


# ------------------------------------------------------------------------------------------------ data
@dataclass
class Dataset:
    """Todos los ensayos retenidos, filtrados y a 50 Hz, con cada participante escalado a varianza 1."""
    eeg: np.ndarray            # ensayos x canales x tiempo (float32)
    table: object              # una fila por ensayo: subject, trial, stem, sid, fold (+ columnas del diseño, sin uso aquí)
    stems: list                # los 216 estímulos
    dur: dict                  # duración del estímulo en s

    def rows_of(self, stem):
        return self._by_stem[stem]

    def __post_init__(self):
        self._by_stem = {k: v.values for k, v in self.table.groupby("stem").groups.items()}


def assign_folds(trials, n_folds=N_FOLDS, seed=SEED):
    """Frase -> pliegue, con tres frases de cada idioma por pliegue. Las dos direcciones de una frase comparten pliegue."""
    rng = np.random.default_rng(seed)
    sent = trials.drop_duplicates("sid")[["sid", "lg", "speaker"]].sort_values(["lg", "speaker", "sid"])
    fold = {}
    for _, grp in sent.groupby("lg"):
        ids = grp.sid.values[rng.permutation(len(grp))]
        for k, sid in enumerate(ids):
            fold[sid] = k % n_folds
    return fold


def load_dataset(band=BROAD, durations=None):
    trials = load_trials()
    fold = assign_folds(trials)
    eeg, rows = [], []
    for sub in sorted(trials.subject.unique()):
        x, r = load_subject(sub, trials)
        x = bandpass(x.astype(np.float64), band, FS_EEG)[:, :, ::FS_EEG // FS]
        x /= x[:, :, FIT].std()                                   # una escala por participante, sin mirar las condiciones
        eeg.append(x.astype(np.float32))
        rows.append(r)
    table = __import__("pandas").concat(rows, ignore_index=True)
    table["fold"] = table.sid.map(fold)
    stems = sorted(table.stem.unique())
    return Dataset(np.concatenate(eeg), table, stems, durations or {})


# ------------------------------------------------------------------------------------------- predictors
class Raw(dict):
    """Marca una banda cuyos regresores ya están en el eje de tiempo de la época (sin expansión por retardos)."""


def position_basis(durations, step=0.1, width=0.2):
    """Banda de control: bultos de coseno elevado fijos al inicio de la frase (0 a 3.5 s) y a su final
    (-1.0 a +0.5 s). Absorben toda respuesta que depende solo de *en qué momento* de la frase cae una muestra,
    de modo que una representación del estímulo no gane nada por llevar solo información de posición."""
    def bumps(centres):
        d = (TIMES[:, None] - centres[None, :]) / width
        return np.where(np.abs(d) < 1, 0.5 * (1 + np.cos(np.pi * d)), 0.0)
    onset = bumps(np.arange(0.0, 3.5 + 1e-9, step))
    return Raw({s: np.hstack([onset, bumps(dur + np.arange(-1.0, 0.5 + 1e-9, step))]) for s, dur in durations.items()})


def lagged(feat, n_t=N_T):
    """Rasgos (T_stim x F) -> matriz de diseño en el eje de la época (n_t x F * len(LAGS)), con silencio = 0."""
    feat = np.atleast_2d(feat.T).T
    x = np.zeros((n_t, feat.shape[1]))
    n = min(len(feat), n_t - I0)
    x[I0:I0 + n] = feat[:n]
    x = np.apply_along_axis(lambda v: np.convolve(v, SMOOTH, mode="same"), 0, x)
    out = np.zeros((n_t, feat.shape[1], len(LAGS)))
    for j, lag in enumerate(LAGS):
        out[lag:, :, j] = x[:n_t - lag] if lag else x
    return out.reshape(n_t, -1)


def score_mask(dur, stop=None):
    """Ventana de evaluación: desde 0.5 s después del inicio hasta el final de la frase (o hasta un tope fijo)."""
    return (TIMES >= SCORE_START) & (TIMES < (dur if stop is None else stop))


# ----------------------------------------------------------------------------------------------- CorrCA
@dataclass
class StimStats:
    """Sumas por estímulo sobre los participantes, en el espacio de canales."""
    S: np.ndarray       # estímulos x canales x tiempo   suma de los ensayos de todos los participantes
    Rw: np.ndarray      # estímulos x canales x canales  suma sobre participantes de la covarianza intraparticipante
    n: np.ndarray       # participantes con un ensayo retenido


def stim_stats(ds):
    n_ch = ds.eeg.shape[1]
    S = np.zeros((len(ds.stems), n_ch, N_T), np.float64)
    Rw = np.zeros((len(ds.stems), n_ch, n_ch), np.float64)
    n = np.zeros(len(ds.stems), int)
    for i, stem in enumerate(ds.stems):
        x = ds.eeg[ds.rows_of(stem)].astype(np.float64)
        S[i], n[i] = x.sum(0), len(x)
        xf = x[:, :, FIT]
        Rw[i] = np.einsum("sct,sdt->cd", xf, xf)
    return StimStats(S, Rw, n)


def corrca(stats, train, gamma, n_comp):
    """Filtros espaciales (canales x n_comp) que maximizan la covarianza entre participantes respecto de la intraparticipante."""
    Sf = stats.S[train][:, :, FIT]
    Rw = stats.Rw[train].sum(0)
    Rb = np.einsum("ict,idt->cd", Sf, Sf) - Rw                    # suma sobre pares de participantes distintos
    Rw_reg = (1 - gamma) * Rw + gamma * np.trace(Rw) / len(Rw) * np.eye(len(Rw))
    evals, evecs = linalg.eigh(Rb, Rw_reg)
    W = evecs[:, ::-1][:, :n_comp]
    return W / np.sqrt(np.einsum("cd,ce,ed->d", W, Rw / stats.n[train].sum() / FIT.sum(), W))   # varianza 1


def forward_pattern(stats, W):
    """Patrón en el cuero cabelludo de cada componente (Haufe et al. 2014): Rw W (W' Rw W)^-1."""
    Rw = stats.Rw.sum(0)
    return Rw @ W @ np.linalg.inv(W.T @ Rw @ W)


# ------------------------------------------------------------------------------------------- modelo ridge
def _solve(A, B, pen):
    return linalg.solve(A + np.diag(pen), B, assume_a="pos")


def _penalty(A, bands, lam):
    """Penalización diagonal: lam[b] por la diagonal media de la banda b (así los lambda no dependen de la escala)."""
    pen = np.zeros(len(A))
    for sl, l in zip(bands, lam):
        pen[sl] = l * np.mean(np.diag(A)[sl])
    return pen


def fit_banded(A_f, B_f, yty_f, bands, train_folds, rng, fixed=None):
    """Ridge por bandas sobre estadísticos suficientes por pliegue; las penalizaciones se eligen con validación
    cruzada interna según la varianza explicada.

    A_f, B_f, yty_f: listas indexadas por pliegue (X'X, X'Y, suma de cuadrados de Y por componente).
    fixed: {índice de banda: lambda} para las bandas cuya penalización no se busca."""
    fixed = fixed or {}
    A_tr, B_tr = sum(A_f[k] for k in train_folds), sum(B_f[k] for k in train_folds)
    inner = np.array_split(rng.permutation(train_folds), N_INNER)
    axes = [np.array([fixed[b]]) if b in fixed else LAMBDAS for b in range(len(bands))]
    grids = np.array(np.meshgrid(*axes, indexing="ij")).reshape(len(bands), -1).T
    best, best_r2 = None, -np.inf
    for lam in grids:
        sse = tot = 0.0
        for g in inner:
            A_g, B_g = sum(A_f[k] for k in g), sum(B_f[k] for k in g)
            A_in = A_tr - A_g
            w = _solve(A_in, B_tr - B_g, _penalty(A_in, bands, lam))
            sse += (sum(yty_f[k] for k in g) - 2 * np.einsum("pd,pd->d", w, B_g)
                    + np.einsum("pd,pq,qd->d", w, A_g, w)).sum()
            tot += sum(yty_f[k] for k in g).sum()
        r2 = 1 - sse / tot
        if r2 > best_r2:
            best, best_r2 = lam, r2
    return _solve(A_tr, B_tr, _penalty(A_tr, bands, best)), best


def corr_rows(a, b):
    """r de Pearson entre las columnas correspondientes de a y b (tiempo x D)."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0) + 1e-20)


# --------------------------------------------------------------------------------------------- ejecuciones
@dataclass
class Enc:
    """Resultado de un modelo de codificación con validación cruzada."""
    r_trial: np.ndarray        # ensayos x componentes: r entre el componente del participante y la predicción
    r_group: np.ndarray        # estímulos x componentes: r entre el componente promedio del grupo y la predicción
    lam: np.ndarray            # pliegues x bandas: penalizaciones elegidas
    bands: list                # columnas (slice) de cada banda en la matriz de diseño
    pred: dict                 # stem -> (N_T, componentes) predicción del estímulo que quedó fuera (solo con keep=True)
    weights: object            # pliegues x parámetros x componentes (solo con keep=True)

    def z(self):
        """Puntaje compuesto por ensayo: promedio de z de Fisher sobre los componentes."""
        return np.nanmean(np.arctanh(self.r_trial), axis=1)


def composite(r):
    """Promedio de z de Fisher sobre los componentes (el puntaje por ensayo que se usa en todo el análisis)."""
    return np.nanmean(np.arctanh(r), axis=1)


class Runner:
    """Guarda la estructura de pliegues, los filtros CorrCA de cada pliegue y los ensayos proyectados."""

    def __init__(self, ds, gamma=0.3, n_comp=3, stop=None):
        self.ds, self.n_comp, self.stop = ds, n_comp, stop
        self.stats = stim_stats(ds)
        self.fold_of = np.array([ds.table.fold.values[ds.rows_of(s)[0]] for s in ds.stems])
        self.W = [corrca(self.stats, self.fold_of != k, gamma, n_comp) for k in range(N_FOLDS)]
        # cada ensayo se proyecta con los filtros del pliegue en que queda fuera
        self.comp = np.zeros((len(ds.eeg), N_T, n_comp), np.float32)
        for k in range(N_FOLDS):
            idx = np.flatnonzero(ds.table.fold.values == k)
            self.comp[idx] = np.einsum("nct,cd->ntd", ds.eeg[idx], self.W[k])
        self.masks = {s: score_mask(ds.dur[s], stop) for s in ds.stems}

    # ---- sin modelo
    def isc(self, partial=None, pairwise=False):
        """Correlación entre oyentes (ISC) por ensayo y componente, dentro de la ventana de evaluación.

        Por defecto: correlación del componente del participante con el promedio de los demás participantes que
        oyeron el mismo estímulo. Con `pairwise=True` se obtiene el promedio de las correlaciones con cada uno de
        los otros participantes, cuyo valor esperado no depende de cuántos otros haya.
        partial: dict stem -> (N_T, D) curva temporal predicha. Si se entrega, se le resta a cada participante la
        predicción (y una constante) antes de correlacionar: queda la respuesta compartida que la predicción no
        explica. También devuelve el número de otros participantes por ensayo."""
        out = np.full((len(self.ds.eeg), self.n_comp), np.nan)
        n_others = np.zeros(len(self.ds.eeg), int)
        for s in self.ds.stems:
            rows, m = self.ds.rows_of(s), self.masks[s]
            c = self.comp[rows][:, m].astype(np.float64)
            n_others[rows] = len(rows) - 1
            if len(rows) < 3:
                continue
            if partial is not None:
                for d in range(self.n_comp):
                    Z = np.column_stack([np.ones(m.sum()), partial[s][m, d]])
                    c[:, :, d] -= (Z @ np.linalg.lstsq(Z, c[:, :, d].T, rcond=None)[0]).T
            if pairwise:
                z = c - c.mean(1, keepdims=True)
                z /= np.sqrt((z ** 2).sum(1, keepdims=True)) + 1e-20
                total = z.sum(0)
                out[rows] = np.einsum("ntd,ntd->nd", z, total[None] - z) / (len(rows) - 1)
            else:
                total = c.sum(0)
                for j, r in enumerate(rows):
                    out[r] = corr_rows(c[j], (total - c[j]) / (len(rows) - 1))
        return out, n_others

    # ---- codificación
    def design(self, feats):
        """feats: lista de dicts stem -> arreglo, uno por banda. Un dict normal contiene rasgos (T_stim, F) que
        parten en el inicio de la frase y se expanden con retardos; un dict `Raw` contiene regresores (N_T, F) ya
        en el eje de la época y se usa tal cual. Devuelve las matrices de diseño por estímulo y las columnas
        (slice) de cada banda."""
        X, bands, start = {}, [], 0
        for s in self.ds.stems:
            X[s] = np.hstack([f[s] if isinstance(f, Raw) else lagged(f[s]) for f in feats])
        for f in feats:
            first = f[self.ds.stems[0]]
            width = first.shape[1] if isinstance(f, Raw) else np.atleast_2d(first.T).T.shape[1] * len(LAGS)
            bands.append(slice(start, start + width))
            start += width
        return X, bands

    def encode(self, feats, seed=SEED, train_rows=None, lam_fixed=None, lam_from=None, keep=False):
        """Modelo de codificación de grupo con validación cruzada. Devuelve un objeto `Enc`.

        lam_from: penalizaciones (pliegues x bandas) de un modelo más pequeño ya ajustado; se reutilizan para las
        primeras bandas de este modelo y solo se buscan las bandas restantes.
        train_rows: booleano por ensayo; restringe los datos de *entrenamiento* (por ejemplo a una dirección).
        Todos los ensayos se evalúan.
        keep: devuelve además la predicción de cada estímulo que quedó fuera y los pesos de cada pliegue."""
        ds, st = self.ds, self.stats
        X, bands = self.design(feats)
        rng = np.random.default_rng(seed)
        r_trial = np.full((len(ds.eeg), self.n_comp), np.nan)
        r_group = np.full((len(ds.stems), self.n_comp), np.nan)
        lams, weights, preds = [], [], {}
        if train_rows is None:
            S, n, Rw = st.S, st.n, st.Rw
        else:                                               # las sumas se recalculan solo con los ensayos permitidos
            S, n, Rw = np.zeros_like(st.S), np.zeros_like(st.n), np.zeros_like(st.Rw)
            for i, s in enumerate(ds.stems):
                x = ds.eeg[ds.rows_of(s)[train_rows[ds.rows_of(s)]]].astype(np.float64)
                S[i], n[i] = x.sum(0), len(x)
                Rw[i] = np.einsum("sct,sdt->cd", x[:, :, FIT], x[:, :, FIT])
        folds = [np.flatnonzero(self.fold_of == j) for j in range(N_FOLDS)]
        A_f = [sum(n[i] * (X[ds.stems[i]][FIT].T @ X[ds.stems[i]][FIT]) for i in idx) for idx in folds]
        C_f = [sum(X[ds.stems[i]][FIT].T @ S[i][:, FIT].T for i in idx) for idx in folds]        # P x canales
        Rw_f = [Rw[idx].sum(0) for idx in folds]
        for k in range(N_FOLDS):
            W = self.W[k]
            B_f = [C @ W for C in C_f]
            yty_f = [np.einsum("cd,ce,ed->d", W, R, W) for R in Rw_f]
            train_folds = np.array([j for j in range(N_FOLDS) if j != k])
            if lam_fixed is None:
                fixed = None if lam_from is None else dict(enumerate(lam_from[k]))
                w, lam = fit_banded(A_f, B_f, yty_f, bands, train_folds, rng, fixed)
            else:
                A_tr, B_tr = sum(A_f[j] for j in train_folds), sum(B_f[j] for j in train_folds)
                w, lam = _solve(A_tr, B_tr, _penalty(A_tr, bands, lam_fixed)), np.array(lam_fixed, float)
            lams.append(lam)
            if keep:
                weights.append(w)
            for i in folds[k]:
                s = ds.stems[i]
                rows, m = ds.rows_of(s), self.masks[s]
                full = X[s] @ w                            # predicción del estímulo que quedó fuera, sobre toda la época
                if keep:
                    preds[s] = full
                actual = self.comp[rows][:, m].astype(np.float64)
                for j, r in enumerate(rows):
                    r_trial[r] = corr_rows(actual[j], full[m])
                r_group[i] = corr_rows(actual.mean(0), full[m])
        return Enc(r_trial, r_group, np.array(lams), bands, preds, np.array(weights) if keep else None)

    def null_encode(self, feats, n_perm=20, seed=SEED, **kw):
        """Nivel de azar: los mismos modelos con los rasgos del estímulo reasignados entre estímulos del mismo pliegue
        (la misma reasignación para todas las bandas con retardos). Los regresores de posición (bandas `Raw`)
        conservan su propio estímulo, así que el nulo mantiene todo lo que depende solo del tiempo dentro de la frase."""
        rng = np.random.default_rng(seed + 7)
        out = []
        for _ in range(n_perm):
            perm = {}
            for k in range(N_FOLDS):
                idx = np.flatnonzero(self.fold_of == k)
                shuffled = rng.permutation(idx)
                while np.any(shuffled == idx):
                    shuffled = rng.permutation(idx)
                perm.update({self.ds.stems[a]: self.ds.stems[b] for a, b in zip(idx, shuffled)})
            fake = [f if isinstance(f, Raw) else {s: f[perm[s]] for s in self.ds.stems} for f in feats]
            out.append(self.encode(fake, **kw).r_trial)
        return np.array(out)
