"""Paso 5. Dos comprobaciones de la hipótesis categórica: la ventana de análisis y la medida clásica.

    python scripts/05_ventana_y_envolvente.py [CARPETA_AUDIO [s01 s02 ...]]

El análisis principal mide desde 0,5 s después del inicio hasta el final de la frase. En una frase invertida
esa ventana deja fuera el final de la grabación original, así que las dos direcciones no contienen el mismo
tramo de audio. Aquí se repiten las medidas con una ventana simétrica (0,5 s menos en cada extremo), en tres
partes. reconstruir_envolvente() reconstruye la envolvente con las dos ventanas (la medida clásica del campo)
y escribe results/exploratorio/dir_<participante>.csv y audio_window.csv. isc_ventana_simetrica() calcula la
ISC y la ISC residual con la ventana simétrica, sin reajustar nada, y escribe isc_sym.csv. estadistica()
ajusta el mismo modelo mixto del paso 4 a todas esas medidas y escribe modelo_mixto_ventanas.csv,
pruebas_por_participante.csv, medias_por_participante.csv y envolvente_en_la_ventana.csv (cuánta envolvente
queda en la ventana en cada dirección).

Sin argumentos usa data/audio_raw/ y todos los participantes. La primera y la tercera parte guardan resultados
intermedios (dir_<participante>.csv y lmm/<medida>.csv) y no los recalculan si ya existen.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.io import wavfile
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eeg_habla import modelo_mixto as lmm, estimulos as St  # noqa: E402
from eeg_habla.config import (AUDIO_DIR, BANDS, FS_EEG, N_T100, RESULTS, ROI_LABELS, SCORE_START, SEED, T_MIN,  # noqa: E402
                               TIMES, TIMES100)
from eeg_habla.datos import load_channels, load_subject, load_trials  # noqa: E402
from eeg_habla.modelos import composite, corr_rows  # noqa: E402


# =====================================================================================================
# 1. Reconstrucción de la envolvente con la ventana completa y con la simétrica
# =====================================================================================================
LAM, N_PC = 0.1, 32
DEC_LAGS = np.arange(0, 21)
FIT_LAGS = np.arange(-30, 81)
T50 = TIMES100[::2]
TAIL = 0.5                                   # s que se dejan fuera al final de la frase en la ventana simétrica
OUT = RESULTS / "exploratorio"


def bandpass(x, band, axis=-1):
    return sosfiltfilt(butter(3, band, btype="band", fs=FS_EEG, output="sos"), x, axis=axis)


def stimulus_table(audio_dir):
    env, dur = {}, {}
    for path in sorted(Path(audio_dir).rglob("*.wav")):
        sr, wave = wavfile.read(path)
        wave = wave.astype(float) / 32768.0
        env[path.stem] = np.clip(resample_poly(np.abs(hilbert(wave)) ** 0.6, 2, 441, padtype="line"), 0, None)
        dur[path.stem] = len(wave) / sr
    return env, dur


def reconstruir_envolvente(audio_dir, subjects):
    """Reconstrucción de la envolvente por ensayo, con la ventana completa y con la simétrica."""
    ENV, DUR = stimulus_table(audio_dir)
    trials = load_trials()
    used = sorted(trials.stem.unique())
    env_sd = np.std(np.concatenate([ENV[s] for s in sorted(ENV)]))
    labels, _ = load_channels()
    roi = [labels.index(c) for c in ROI_LABELS]

    def envelope_on_epoch(stim):
        e = np.zeros(N_T100)
        x = ENV[stim] / env_sd
        i0 = int(round(-T_MIN * FS_EEG))
        n = min(len(x), N_T100 - i0)
        e[i0:i0 + n] = x[:n]
        return e

    windows = {"plan": lambda s: (T50 >= 0.5) & (T50 < DUR[s]),
               "sym": lambda s: (T50 >= 0.5) & (T50 < DUR[s] - TAIL)}
    windows100 = {"plan": lambda s: (TIMES100 >= 0.5) & (TIMES100 < DUR[s]),
                  "sym": lambda s: (TIMES100 >= 0.5) & (TIMES100 < DUR[s] - TAIL)}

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
        return X, env

    def cv_decode(X, env, mask, A, B, groups, subset=None):
        idx = np.arange(len(X)) if subset is None else np.flatnonzero(subset)
        A_all, B_all = sum(A[i] for i in idx), sum(B[i] for i in idx)
        reg = np.eye(len(B_all)) * LAM * np.trace(A_all) / len(B_all)
        r = np.full(len(X), np.nan)
        for g in np.unique(groups[idx]):
            test = idx[groups[idx] == g]
            w = np.linalg.solve(A_all - sum(A[i] for i in test) + reg, B_all - sum(B[i] for i in test))
            for i in test:
                r[i] = np.corrcoef(X[i][mask[i]] @ w, env[i][mask[i]])[0, 1]
        return r

    def forward_scores(eeg, stims, groups, band, win, lam=1.0):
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
            m = win(stim)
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

    for sub in subjects:
        target = OUT / f"dir_{sub}.csv"
        if target.exists():
            continue
        eeg, rows = load_subject(sub, trials)
        eeg = eeg.astype(float)
        stims, sid, rev = rows.stem.tolist(), rows.sid.values, rows.rev.values
        out = rows[["subject", "trial"]].copy()
        for name, band in BANDS.items():
            X, env = decoder_inputs(eeg, stims, band)
            for wname, win in windows.items():
                mask = [win(s) for s in stims]
                A = [x[m].T @ x[m] for x, m in zip(X, mask)]
                B = [x[m].T @ e[m] for x, e, m in zip(X, env, mask)]
                out[f"r_gen_{name}_{wname}"] = cv_decode(X, env, mask, A, B, sid)
                out[f"r_dir_{name}_{wname}"] = np.where(rev == 0, cv_decode(X, env, mask, A, B, sid, rev == 0),
                                                        cv_decode(X, env, mask, A, B, sid, rev == 1))
                del A, B
                out[f"r_fwd_{name}_{wname}"] = forward_scores(eeg, stims, sid, band, windows100[wname])
            del X
        out.to_csv(target, index=False)
        print("done", sub, flush=True)

    # solo audio: tamaño de la envolvente filtrada dentro de cada ventana de medición, por estímulo
    if not (OUT / "audio_window.csv").exists():
        rec = []
        for s in used:
            for name, band in BANDS.items():
                e = bandpass(envelope_on_epoch(s), band)[::2]
                for wname, win in windows.items():
                    rec.append({"stem": s, "band": name, "window": wname, "sd": float(e[win(s)].std()),
                                "n": int(win(s).sum())})
        pd.DataFrame(rec).to_csv(OUT / "audio_window.csv", index=False)


# =====================================================================================================
# 2. ISC con la ventana simétrica
# =====================================================================================================
def isc_ventana_simetrica():
    """ISC e ISC residual con la ventana simétrica, a partir de lo que guardó el paso 3 (nada se reajusta)."""
    S = pd.read_csv(RESULTS / "medidas_por_ensayo.csv")
    comp = np.load(RESULTS / "cache" / "components.npy")                 # ensayos x tiempo x componentes, mismo orden de filas
    P = np.load(RESULTS / "cache" / "predictions.npz")
    pred = dict(zip(P["stems"].tolist(), P["ac"]))                       # frase -> (tiempo, componentes): posición + rasgos acústicos
    dur = St.durations()
    assert len(S) == len(comp)
    rows_of = {k: v.values for k, v in S.groupby("stem").groups.items()}


    def isc(mask_of, partial=None):
        out = np.full((len(S), comp.shape[2]), np.nan)
        for s, rows in rows_of.items():
            m = mask_of(s)
            c = comp[rows][:, m].astype(np.float64)
            if len(rows) < 3:
                continue
            if partial is not None:
                for d in range(c.shape[2]):
                    Z = np.column_stack([np.ones(m.sum()), partial[s][m, d]])
                    c[:, :, d] -= (Z @ np.linalg.lstsq(Z, c[:, :, d].T, rcond=None)[0]).T
            total = c.sum(0)
            for j, r in enumerate(rows):
                out[r] = corr_rows(c[j], (total - c[j]) / (len(rows) - 1))
        return composite(out)


    plan = lambda s: (TIMES >= SCORE_START) & (TIMES < dur[s])                       # noqa: E731
    sym = lambda s: (TIMES >= SCORE_START) & (TIMES < dur[s] - TAIL)                 # noqa: E731
    check = {"isc": np.abs(isc(plan) - S.isc.values).max(),
             "isc_res_ac": np.abs(isc(plan, pred) - S.isc_res_ac.values).max()}
    print("largest difference from the stored scores with the planned window:", check)
    assert max(check.values()) < 1e-5
    out = S[["subject", "trial"]].copy()
    out["isc_sym"], out["isc_res_ac_sym"] = isc(sym), isc(sym, pred)
    out.to_csv(RESULTS / "exploratorio" / "isc_sym.csv", index=False)
    print("pooled:", {c: round(float(out.groupby("subject")[c].mean().mean()), 4) for c in ["isc_sym", "isc_res_ac_sym"]})


# =====================================================================================================
# 3. Estadística: el modelo mixto del análisis principal, para todas las medidas de este paso
# =====================================================================================================
CONTRASTS = dict(lmm.CONTRASTS)
CONTRASTS["delta_unfam"] = {"spfw": .5, "spbw": -.5, "jafw": .5, "jabw": -.5}      # los dos idiomas desconocidos
NAMES = ["direction_main", "delta_it", "delta_sp", "delta_ja", "delta_unfam", "it_minus_ja", "sp_minus_ja",
         "it_minus_sp", "grand_mean"] + [f"mean_{c}" for c in lmm.CELLS]


def estadistica():
    """Modelo mixto y pruebas por participante de las medidas de las partes 1 y 2; razón de envolvente."""
    T = load_trials()
    T = T[T.kept == 1]
    S = pd.read_csv(RESULTS / "medidas_por_ensayo.csv")[["subject", "trial", "stem", "sid", "isc", "isc_res_ac"]]
    stim = pd.read_csv(RESULTS / "medidas_por_frase.csv")
    D = T[["subject", "trial", "cond", "lg", "rev"]].merge(S, on=["subject", "trial"], validate="one_to_one")
    D = D.merge(stim[["stem", "dur"]], on="stem")
    env = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUT / "dir_s*.csv")))])
    D = D.merge(env, on=["subject", "trial"], validate="one_to_one")
    D = D.merge(pd.read_csv(OUT / "isc_sym.csv"), on=["subject", "trial"], validate="one_to_one")
    D["language"], D["direction"] = D.lg, np.where(D.rev == 1, "bw", "fw")
    for c in [c for c in D.columns if c.startswith("r_")]:
        D["z" + c[1:]] = np.arctanh(D[c])
    # isc e isc_res_ac son las medidas del análisis principal; se reajustan aquí solo para agregar el contraste de los idiomas desconocidos
    MEASURES = [c for c in D.columns if c.startswith("z_")] + ["isc_sym", "isc_res_ac_sym", "isc", "isc_res_ac"]

    def fit(m):
        """Un ajuste del modelo mixto por medida, guardado en results/exploratorio/lmm/ (cada ajuste tarda de 10 a 40 s)."""
        target = OUT / "lmm" / f"{m}.csv"
        if not target.exists():
            lmm.fit(D, m, analysis="exploratory", contrasts={k: CONTRASTS[k] for k in NAMES}).to_csv(target, index=False)
        return pd.read_csv(target)

    assert len(D) == 3836 and D.subject.nunique() == 19
    (OUT / "lmm").mkdir(exist_ok=True)
    fits = [fit(m) for m in MEASURES]
    pd.concat(fits, ignore_index=True).to_csv(OUT / "modelo_mixto_ventanas.csv", index=False)

    rng = np.random.default_rng(SEED + 12)
    rows = []
    for m in MEASURES:
        for name in NAMES[:8]:
            x = lmm.participant_contrast(D, m, CONTRASTS[name])
            rows.append({"measure": m, "contrast": name, **lmm.participant_test(x, rng)})
    pd.DataFrame(rows).to_csv(OUT / "pruebas_por_participante.csv", index=False)
    pd.concat([lmm.cell_means(D, m).assign(measure=m) for m in MEASURES]).reset_index().to_csv(
        OUT / "medias_por_participante.csv", index=False)

    # solo audio: tamaño de la envolvente filtrada dentro de la ventana de medición, invertida respecto de la normal
    w = pd.read_csv(OUT / "audio_window.csv")
    w["sid"], w["rev"], w["lg"] = w.stem.str.rstrip("r"), w.stem.str.endswith("r").astype(int), w.stem.str[:2]
    p = w.pivot_table(index=["band", "window", "lg", "sid"], columns="rev", values="sd").reset_index()
    p["ratio"] = p[1] / p[0]
    p.to_csv(OUT / "envolvente_en_la_ventana_por_frase.csv", index=False)
    rec = []
    for (band, window), g in p.groupby(["band", "window"]):
        for lg, h in list(g.groupby("lg")) + [("all", g)]:
            t = stats.ttest_1samp(np.log(h.ratio), 0)
            rec.append({"band": band, "window": window, "lg": lg, "n": len(h), "ratio": h.ratio.mean(),
                        "sd": h.ratio.std(ddof=1), "t": t.statistic, "p": t.pvalue,
                        "share_above_one": float((h.ratio > 1).mean())})
    pd.DataFrame(rec).to_csv(OUT / "envolvente_en_la_ventana.csv", index=False)
    print("done", len(MEASURES), "measures")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    carpeta_audio = sys.argv[1] if len(sys.argv) > 1 else AUDIO_DIR
    participantes = sys.argv[2:] or sorted(load_trials().subject.unique())
    reconstruir_envolvente(carpeta_audio, participantes)
    isc_ventana_simetrica()
    estadistica()
