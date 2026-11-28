"""Medida de reconstrucción de la envolvente del plan de análisis.

Reproduce línea por línea las funciones del cuaderno de análisis, con los mismos parámetros:
filtro pasabanda, 50 Hz, 32 componentes principales blanqueadas por participante, decodificador ridge con retardos
de 0 a 400 ms y lambda = 0.1, un decodificador genérico por participante, validación cruzada dejando una frase
fuera y r de Pearson desde 0.5 s hasta el final de la frase. Nada de esto se reajustó.
"""
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import stats
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

from .config import BANDS, FS_EEG, N_T100, ROI_LABELS, T_MIN, TIMES100
from .datos import load_channels, load_subject, load_trials
from .rasgos_acusticos import audio_files

LAM, N_PC = 0.1, 32
DEC_LAGS = np.arange(0, 21)                 # 0-400 ms a 50 Hz
FIT_LAGS = np.arange(-30, 81)               # modelo directo: -300 a 800 ms a 100 Hz
T50 = TIMES100[::2]


def bandpass(x, band, axis=-1):
    return sosfiltfilt(butter(3, band, btype="band", fs=FS_EEG, output="sos"), x, axis=axis)


def edge_asymmetry(env):
    """Asimetría (skewness) de la pendiente de la envolvente tras suavizar a 10 Hz: > 0 significa que las subidas son más abruptas que las bajadas."""
    return stats.skew(np.diff(sosfiltfilt(butter(3, 10, fs=FS_EEG, output="sos"), env)))


def stimulus_table():
    """Envolvente (100 Hz), duración y asimetría de bordes de cada archivo de audio."""
    env, dur, asym = {}, {}, {}
    for stem, path in audio_files().items():
        wave, sr = sf.read(path)
        env[stem] = np.clip(resample_poly(np.abs(hilbert(wave)) ** 0.6, 2, 441, padtype="line"), 0, None)
        dur[stem] = len(wave) / sr
        asym[stem] = edge_asymmetry(env[stem])
    return env, dur, asym


def score_all(verbose=True):
    """Puntajes por ensayo de cada participante (decodificadores genérico, de ventana fija y específico por
    dirección, y modelo directo). No se lee ninguna etiqueta de condición, salvo para entrenar los
    decodificadores específicos por dirección."""
    ENV, DUR, _ = stimulus_table()
    env_sd = np.std(np.concatenate(list(ENV.values())))
    labels, _ = load_channels()
    roi = [labels.index(c) for c in ROI_LABELS]
    trials = load_trials()

    def envelope_on_epoch(stim):
        e = np.zeros(N_T100)
        x = ENV[stim] / env_sd
        i0 = int(round(-T_MIN * FS_EEG))
        n = min(len(x), N_T100 - i0)
        e[i0:i0 + n] = x[:n]
        return e

    def decoder_inputs(eeg, stims, band):
        eeg = bandpass(eeg, band)[:, :, ::2]
        post = eeg[:, :, T50 >= 0]
        evals, evecs = np.linalg.eigh(np.einsum("ict,idt->cd", post, post))
        proj = evecs[:, ::-1][:, :N_PC] / np.sqrt(evals[::-1][:N_PC])
        X = []
        for trial in eeg:
            comp = trial.T @ proj
            lagged = np.zeros((comp.shape[0], N_PC, len(DEC_LAGS)))
            for j, lag in enumerate(DEC_LAGS):
                lagged[:comp.shape[0] - lag, :, j] = comp[lag:]
            X.append(lagged.reshape(comp.shape[0], -1))
        env = [bandpass(envelope_on_epoch(s), band)[::2] for s in stims]
        mask = [(T50 >= 0.5) & (T50 < DUR[s]) for s in stims]
        return X, env, mask

    def cv_decode(X, env, mask, A, B, groups, subset=None):
        idx = np.arange(len(X)) if subset is None else np.flatnonzero(subset)
        A_all, B_all = sum(A[i] for i in idx), sum(B[i] for i in idx)
        reg = np.eye(len(B_all)) * LAM * np.trace(A_all) / len(B_all)
        r = np.full((len(X), 2), np.nan)
        for g in np.unique(groups[idx]):
            test = idx[groups[idx] == g]
            w = np.linalg.solve(A_all - sum(A[i] for i in test) + reg, B_all - sum(B[i] for i in test))
            for i in test:
                rec = X[i] @ w
                for k, m in enumerate((mask[i], mask[i] & (T50 < 2.0))):
                    r[i, k] = np.corrcoef(rec[m], env[i][m])[0, 1]
        return r

    def forward_scores(eeg, stims, groups, band, lam=1.0):
        eeg = bandpass(eeg, band)
        eeg = (eeg / eeg[:, :, TIMES100 >= 0].std())[:, roi]
        X, Y, A, B = [], [], [], []
        for trial, stim in zip(eeg, stims):
            e = bandpass(envelope_on_epoch(stim), band)
            lagged = np.zeros((N_T100, len(FIT_LAGS)))
            for j, lag in enumerate(FIT_LAGS):
                if lag >= 0:
                    lagged[lag:, j] = e[:N_T100 - lag]
                else:
                    lagged[:lag, j] = e[-lag:]
            m = (TIMES100 >= 0.5) & (TIMES100 < DUR[stim])
            X.append(lagged[m]); Y.append(trial.T[m])
            A.append(X[-1].T @ X[-1]); B.append(X[-1].T @ Y[-1])
        A_all, B_all = sum(A), sum(B)
        reg = np.eye(len(FIT_LAGS)) * lam * np.trace(A_all) / len(FIT_LAGS)
        r = np.full(len(X), np.nan)
        for g in np.unique(groups):
            test = np.flatnonzero(groups == g)
            w = np.linalg.solve(A_all - sum(A[i] for i in test) + reg, B_all - sum(B[i] for i in test))
            for i in test:
                pred = X[i] @ w
                r[i] = np.mean([np.corrcoef(pred[:, c], Y[i][:, c])[0, 1] for c in range(len(roi))])
        return r

    parts = []
    for sub in sorted(trials.subject.unique()):
        eeg, rows = load_subject(sub, trials)
        eeg = eeg.astype(float)
        stims, sid, rev = rows.stem.tolist(), rows.sid.values, rows.rev.values
        out = rows[["subject", "trial"]].copy()
        for name, band in BANDS.items():
            X, env, mask = decoder_inputs(eeg, stims, band)
            A = [x[m].T @ x[m] for x, m in zip(X, mask)]
            B = [x[m].T @ e[m] for x, e, m in zip(X, env, mask)]
            generic = cv_decode(X, env, mask, A, B, sid)
            specific = np.where((rev == 0)[:, None], cv_decode(X, env, mask, A, B, sid, rev == 0),
                                cv_decode(X, env, mask, A, B, sid, rev == 1))
            out[f"r_gen_{name}"], out[f"r_fix_{name}"] = generic[:, 0], generic[:, 1]
            out[f"r_dir_{name}"] = specific[:, 0]
            out[f"r_fwd_{name}"] = forward_scores(eeg, stims, sid, band)
        parts.append(out)
        if verbose:
            print("decoder v1", sub, flush=True)
    return pd.concat(parts, ignore_index=True)
