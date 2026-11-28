"""Lee las épocas EEGLAB originales y los registros de eventos, y guarda las épocas a 100 Hz y la tabla de ensayos.

La lógica es la misma de notebooks/01_revision_de_datos.ipynb (misma tabla de ensayos y mismo etiquetado de las
épocas retenidas a partir de la estructura `epoch`). Los archivos guardados difieren en dos cosas: son float32 en
vez de float16 y hay uno por participante.
"""
import re

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt

from .config import CONDS, DERIVED, EEG_DIR, FS_EEG, FS_RAW

STIM_RE = re.compile(r"(itl|sp|jal)(\d)(\d+)(r?)(?:_(\d+))?\.aiff$")
LANG_CODE = {"itl": "it", "sp": "sp", "jal": "ja"}


def _txt(value):
    if isinstance(value, np.ndarray) and value.size == 0:
        return ""
    return str(value).strip()


def parse_stim(name):
    """'itl1166r_600.aiff' -> (idioma, hablante, id de la frase, invertida, desfase en ms)."""
    prefix, speaker, number, rev, offset = STIM_RE.match(name).groups()
    return LANG_CODE[prefix], int(speaker), f"{prefix}{speaker}{number}", int(rev == "r"), offset


def _session_trials(urevent, subject):
    rows, cur = [], None
    for ev in urevent:
        code = _txt(ev.code)
        if code == "fixa":
            cur = {"subject": subject, "trial": int(_txt(ev.mffkey_trl)), "fix_lat": float(ev.latency)}
            rows.append(cur)
        elif cur is None:
            continue
        elif code == "fras":
            cur["stim"], cur["sent_lat"] = _txt(ev.mffkey_eStr), float(ev.latency)
        elif code == "trgt":
            cur["target"], cur["trgt_lat"] = _txt(ev.mffkey_eStr), float(ev.latency)
        elif code == "resp":
            cur["probe_end_lat"] = float(ev.latency)
        elif code == "RESP" and "resp_lat" not in cur and "trgt_lat" in cur:
            cur["resp_lat"], cur["rt_ms"] = float(ev.latency), float(_txt(ev.mffkey_rtim))
    return rows


def _retained_trials(epoch_struct):
    trials = []
    for ep in np.atleast_1d(epoch_struct):
        codes = [_txt(c) for c in np.atleast_1d(ep.eventcode)]
        i = codes.index("fras")
        assert abs(float(np.atleast_1d(ep.eventlatency)[i])) < 1e-6, "sentence onset is not at t = 0"
        trials.append(int(_txt(np.atleast_1d(ep.eventmffkey_trl)[i])))
    return trials


def build_cache(verbose=True):
    """Lee una vez cada par .set/.fdt y escribe derived/trials.csv, derived/channels.npz y derived/epochs/sXX.npz."""
    (DERIVED / "epochs").mkdir(parents=True, exist_ok=True)
    subjects = sorted({re.search(r"s\d\d", p.name).group(0) for p in EEG_DIR.glob("*/*.set")})
    rows, kept, quality, locs = [], [], [], None
    for sub in subjects:
        logged, eeg, trial_ids = False, [], []
        for cond in CONDS:
            path = EEG_DIR / cond / f"epch_prp_{sub}_renamed.set"
            if not path.exists():
                continue
            m = loadmat(path, squeeze_me=True, struct_as_record=False,
                        variable_names=["urevent", "epoch", "trials", "pnts", "nbchan", "chanlocs", "artifacts"])
            n_ch, n_pts, n_ep = int(m["nbchan"]), int(m["pnts"]), int(m["trials"])
            if not logged:
                rows += _session_trials(np.atleast_1d(m["urevent"]), sub)
                logged = True
            x = np.fromfile(path.with_suffix(".fdt"), dtype="<f4")
            assert x.size == n_ch * n_pts * n_ep, f"unexpected .fdt size for {sub} {cond}"
            x = x.reshape((n_ch, n_pts, n_ep), order="F").transpose(2, 0, 1).astype(float)    # épocas x canales x tiempo, uV
            trials = _retained_trials(m["epoch"])
            assert len(trials) == n_ep
            eeg.append(resample_poly(x, 1, FS_RAW // FS_EEG, axis=2, padtype="line").astype(np.float32))
            trial_ids += trials
            kept += [{"subject": sub, "trial": t, "epoch": i, "cond_file": cond} for i, t in enumerate(trials)]
            quality.append({"subject": sub, "cond": cond, "rms_uV": float(np.sqrt(np.mean(x ** 2))),
                            "frac_interpolated": float(np.asarray(m["artifacts"].CCT).mean())})
            locs = m["chanlocs"]
        np.savez(DERIVED / "epochs" / f"{sub}.npz", eeg=np.concatenate(eeg), trial=np.array(trial_ids))
        if verbose:
            print(sub, len(trial_ids), "epochs", flush=True)
    labels = [str(c.labels) for c in locs]
    labels[-1] = "Cz"
    np.savez(DERIVED / "channels.npz", labels=np.array(labels),
             xyz=np.array([[float(c.X), float(c.Y), float(c.Z)] for c in locs]))

    trials = pd.DataFrame(rows)
    sent = trials["stim"].map(parse_stim)
    trials["lg"] = [p[0] for p in sent]
    trials["speaker"] = [p[1] for p in sent]
    trials["sid"] = [p[2] for p in sent]
    trials["rev"] = [p[3] for p in sent]
    trials["cond"] = trials["lg"] + np.where(trials["rev"] == 1, "bw", "fw")
    trials["stem"] = trials["stim"].str.replace(".aiff", "", regex=False)
    probe = trials["target"].map(parse_stim)
    trials["toff"] = [int(p[4]) for p in probe]
    trials["present"] = [int(p[2] == s) for p, s in zip(probe, trials["sid"])]
    trials = trials.merge(pd.DataFrame(kept), on=["subject", "trial"], how="left")
    trials["kept"] = trials["epoch"].notna().astype(int)
    ok = trials.kept == 1
    assert (trials.loc[ok, "cond_file"] == trials.loc[ok, "cond"]).all()
    trials = trials.drop(columns="cond_file")
    trials.to_csv(DERIVED / "trials.csv", index=False)
    pd.DataFrame(quality).to_csv(DERIVED / "quality.csv", index=False)
    return trials


def load_trials():
    return pd.read_csv(DERIVED / "trials.csv")


def load_channels():
    ch = np.load(DERIVED / "channels.npz")
    return [str(c) for c in ch["labels"]], ch["xyz"]


def load_subject(sub, trials=None):
    """Épocas retenidas de un participante (uV, 100 Hz, float32) y las filas correspondientes de la tabla de ensayos."""
    trials = load_trials() if trials is None else trials
    z = np.load(DERIVED / "epochs" / f"{sub}.npz")
    rows = trials[(trials.subject == sub) & (trials.kept == 1)].set_index("trial").loc[z["trial"]].reset_index()
    return z["eeg"], rows


def bandpass(x, band, fs, axis=-1, order=3):
    """Filtro pasabanda Butterworth de fase cero."""
    return sosfiltfilt(butter(order, band, btype="band", fs=fs, output="sos"), x, axis=axis)
