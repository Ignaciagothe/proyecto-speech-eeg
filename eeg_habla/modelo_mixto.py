"""Modelo mixto de componentes de varianza cruzados, ajustado por REML perfilado en numpy/scipy (sin R).

    y ~ medias por celda (idioma x dirección) + covariables
        + (1 | participante) + (1 | participante:idioma) + (1 | participante:dirección)
        + (1 | participante:idioma:dirección) + (1 | frase) + (1 | estímulo)

Por qué estos términos. Todos los participantes oyen todos los estímulos, así que participantes y estímulos están
cruzados. El idioma varía entre frases y dentro de los participantes; la dirección varía dentro de ambos. Los
interceptos de participante por condición hacen el papel de las pendientes aleatorias de un diseño de medidas
repetidas, escritas como componentes de varianza: con ellos, el error de un contraste idioma x dirección incluye la
variabilidad entre participantes de ese contraste. El intercepto de estímulo (frase x dirección) importa para la
correlación entre oyentes, donde los valores de todos los participantes para un mismo estímulo comparten la misma
señal de referencia.

El ajuste sigue a Bates et al. (2015): cada término aleatorio tiene una desviación estándar relativa theta; dados los
theta, los efectos fijos tienen forma cerrada y el criterio REML se minimiza solo sobre los theta.
Los contrastes son pruebas de Wald con gl = participantes - 1 (conservador).
"""
import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

CELLS = ["itfw", "itbw", "spfw", "spbw", "jafw", "jabw"]
RANDOM_TERMS = ["participant", "participant:language", "participant:direction", "participant:cell",
                "sentence", "stimulus"]

# Contrastes sobre las seis medias por celda. delta = frase normal menos invertida.
CONTRASTS = {
    "delta_it": {"itfw": 1, "itbw": -1},
    "delta_sp": {"spfw": 1, "spbw": -1},
    "delta_ja": {"jafw": 1, "jabw": -1},
    "it_minus_ja": {"itfw": 1, "itbw": -1, "jafw": -1, "jabw": 1},
    "sp_minus_ja": {"spfw": 1, "spbw": -1, "jafw": -1, "jabw": 1},
    "it_minus_sp": {"itfw": 1, "itbw": -1, "spfw": -1, "spbw": 1},
    "sp_minus_midpoint": {"spfw": 1, "spbw": -1, "itfw": -.5, "itbw": .5, "jafw": -.5, "jabw": .5},
    "direction_main": {c: (1 / 3 if c.endswith("fw") else -1 / 3) for c in CELLS},
    "grand_mean": {c: 1 / 6 for c in CELLS},
    **{f"mean_{c}": {c: 1} for c in CELLS},
}


def _indicator(labels):
    codes, levels = pd.factorize(labels, sort=True)
    Z = np.zeros((len(labels), len(levels)))
    Z[np.arange(len(labels)), codes] = 1.0
    return Z


class VarCompFit:
    """Ajuste REML de y = X beta + sum_k Z_k b_k + e, con b_k ~ N(0, theta_k^2 sigma^2 I)."""

    def __init__(self, y, X, Zs, starts=(1.0, 0.2, 0.05)):
        self.y, self.X, self.n, self.p = y, X, len(y), X.shape[1]
        Z = np.hstack(Zs)
        self.sizes = [z.shape[1] for z in Zs]
        self.ZtZ, self.ZtX, self.Zty = Z.T @ Z, Z.T @ X, Z.T @ y
        self.XtX, self.Xty, self.yty = X.T @ X, X.T @ y, y @ y
        k = len(Zs)
        settings = {"xatol": 1e-7, "fatol": 1e-9, "maxiter": 20000, "maxfev": 20000}
        runs = []
        for s in starts:
            r = optimize.minimize(self._deviance, np.full(k, s), method="Nelder-Mead",
                                  bounds=[(0, 100.0)] * k, options=settings)
            nudged = np.maximum(r.x, 0.02)        # el criterio es plano en cero: se reinicia desde el interior
            r2 = optimize.minimize(self._deviance, nudged, method="Nelder-Mead",
                                   bounds=[(0, 100.0)] * k, options=settings)
            runs.append(min(r, r2, key=lambda q: q.fun))
        best = min(runs, key=lambda q: q.fun)
        self.theta, self.reml = best.x, best.fun
        self.starts_agree = (max(q.fun for q in runs) - best.fun) < 1e-4
        self._deviance(self.theta, keep=True)

    def _scale(self, theta):
        return np.repeat(theta, self.sizes)

    def _deviance(self, theta, keep=False):
        d = self._scale(np.abs(theta))
        M = self.ZtZ * d[:, None] * d[None, :]
        M[np.diag_indices_from(M)] += 1.0
        L = linalg.cholesky(M, lower=True)
        RZX = linalg.solve_triangular(L, d[:, None] * self.ZtX, lower=True)
        cu = linalg.solve_triangular(L, d * self.Zty, lower=True)
        RX = linalg.cholesky(self.XtX - RZX.T @ RZX, lower=False)
        beta = linalg.cho_solve((RX, False), self.Xty - RZX.T @ cu)
        # suma de cuadrados residual penalizada, a partir de los estadísticos suficientes
        pwrss = self.yty - cu @ cu - beta @ (self.Xty - RZX.T @ cu)
        pwrss = max(pwrss, 1e-12)
        if keep:
            self.beta, self.sigma2 = beta, pwrss / (self.n - self.p)
            self.vcov = self.sigma2 * linalg.cho_solve((RX, False), np.eye(self.p))
        return (2 * np.log(np.diag(L)).sum() + 2 * np.log(np.diag(RX)).sum()
                + (self.n - self.p) * (1 + np.log(2 * np.pi * pwrss / (self.n - self.p))))

    def sds(self):
        return np.sqrt(self.sigma2) * np.abs(self.theta), np.sqrt(self.sigma2)


def design(table, covariates=("dur",)):
    """Codificación por medias de celda: una columna por condición, más las covariables centradas."""
    cols = {c: (table["cond"].values == c).astype(float) for c in CELLS}
    for cov in covariates:
        v = table[cov].values.astype(float)
        cols[cov] = v - v.mean()
    return pd.DataFrame(cols)


def fit(table, column, covariates=("dur",), terms=RANDOM_TERMS, analysis="", contrasts=CONTRASTS):
    """Ajusta el modelo a `table[column]`; una fila por contraste (estimación, EE, t, p, IC al 95% y al 90%)."""
    table = table.dropna(subset=[column] + list(covariates))
    Xd = design(table, covariates)
    y, X = table[column].values.astype(float), Xd.values
    sub, lang, direc = table["subject"].astype(str), table["language"].astype(str), table["direction"].astype(str)
    keys = {"participant": sub, "participant:language": sub + ":" + lang, "participant:direction": sub + ":" + direc,
            "participant:cell": sub + ":" + lang + direc, "sentence": table["sid"].astype(str),
            "stimulus": table["sid"].astype(str) + ":" + direc}
    f = VarCompFit(y, X, [_indicator(keys[t].values) for t in terms])
    df = table["subject"].nunique() - 1
    sd, resid = f.sds()
    rows = []
    for name, weights in contrasts.items():
        w = np.array([weights.get(c, 0.0) for c in Xd.columns])
        est, se = w @ f.beta, np.sqrt(w @ f.vcov @ w)
        h95, h90 = stats.t.ppf(0.975, df) * se, stats.t.ppf(0.95, df) * se
        rows.append({"analysis": analysis, "measure": column, "contrast": name, "estimate": est, "se": se, "df": df,
                     "t": est / se, "p": 2 * stats.t.sf(abs(est / se), df), "lo": est - h95, "hi": est + h95,
                     "lo90": est - h90, "hi90": est + h90})
    out = pd.DataFrame(rows).assign(n_trials=len(table), n_participants=table["subject"].nunique(),
                                    sd_residual=resid, optimiser_ok=f.starts_agree,
                                    **{f"sd_{t}": s for t, s in zip(terms, sd)},
                                    **{f"b_{c}": b for c, b in zip(Xd.columns, f.beta) if c not in CELLS})
    return out


# ------------------------------------------------------------------------------- herramientas a nivel de participante
def cell_means(table, column):
    return table.groupby(["subject", "cond"])[column].mean().unstack().reindex(columns=CELLS)


def participant_contrast(table, column, weights):
    """Un valor por participante: el contraste aplicado a las medias de condición de ese participante."""
    m = cell_means(table, column)
    return sum(w * m[c] for c, w in weights.items()).dropna()


def jzs_bf10(t, n, r=np.sqrt(2) / 2):
    """Factor de Bayes para un estadístico t de una muestra, con prior de Cauchy de escala r sobre el tamaño del efecto (Rouder et al. 2009)."""
    from scipy.integrate import quad
    nu = n - 1
    null = (1 + t ** 2 / nu) ** (-(nu + 1) / 2)
    alt = quad(lambda g: (1 + n * g * r ** 2) ** -0.5
               * (1 + t ** 2 / ((1 + n * g * r ** 2) * nu)) ** (-(nu + 1) / 2)
               * (2 * np.pi) ** -0.5 * g ** -1.5 * np.exp(-1 / (2 * g)), 0, np.inf)[0]
    return alt / null


def participant_test(x, rng, n_perm=10_000):
    """Media, IC al 95%, d_z, t, p por permutación de signos y factor de Bayes JZS de un contraste por participante."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n, mean, sd = len(x), x.mean(), x.std(ddof=1)
    t = mean / (sd / np.sqrt(n))
    null = (rng.choice([-1.0, 1.0], size=(n_perm, n)) * x).mean(axis=1)
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return {"n": n, "mean": mean, "lo": mean - half, "hi": mean + half, "d_z": mean / sd, "t": t,
            "p_t": 2 * stats.t.sf(abs(t), n - 1),
            "p_signflip": (1 + np.sum(np.abs(null) >= abs(mean))) / (n_perm + 1), "bf10": jzs_bf10(t, n)}
