"""Train LSTM / CNN / attention classifiers on daily price CSVs and export a backtest replay.

    python -I demo/build_demo.py --raw <dir with *_yahoo_1y.csv> --out docs/data.json

Target: does tomorrow's close beat today's close. The split is chronological by date
(70% train / 15% validation / 15% test) and the scaler is fit on train only, so the replay
shows out-of-sample predictions. Every number in data.json is measured here, none is typed in.
"""
import argparse, glob, json, os, re
import numpy as np, pandas as pd

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras import layers as L

WINDOW, SEED = 20, 7


def indicators(d: pd.DataFrame) -> pd.DataFrame:
    c, h, l, o, v = d.close, d.high, d.low, d.open, d.volume
    f = pd.DataFrame(index=d.index)
    r = c.pct_change()
    for n in (1, 2, 5, 10, 20): f[f"ret_{n}"] = c.pct_change(n)
    for n in range(1, 6): f[f"ret_1_lag{n}"] = r.shift(n)
    for n in (5, 10, 20, 30): f[f"close_sma{n}"] = c / c.rolling(n).mean() - 1
    for n in (12, 26): f[f"close_ema{n}"] = c / c.ewm(span=n, adjust=False).mean() - 1
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    f["macd"], f["macd_signal"], f["macd_hist"] = macd / c, sig / c, (macd - sig) / c
    for n in (7, 14):
        up, dn = r.clip(lower=0).rolling(n).mean(), (-r.clip(upper=0)).rolling(n).mean()
        f[f"rsi_{n}"] = 100 - 100 / (1 + up / (dn + 1e-12))
    m, s = c.rolling(20).mean(), c.rolling(20).std()
    f["boll_pctb"], f["boll_width"] = (c - (m - 2 * s)) / (4 * s + 1e-12), 4 * s / m
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr_14"] = tr.rolling(14).mean() / c
    lo14, hi14 = l.rolling(14).min(), h.rolling(14).max()
    f["stoch_k"] = 100 * (c - lo14) / (hi14 - lo14 + 1e-12)
    f["stoch_d"] = f.stoch_k.rolling(3).mean()
    f["williams_r"] = -100 * (hi14 - c) / (hi14 - lo14 + 1e-12)
    tp = (h + l + c) / 3
    f["cci_20"] = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).std() + 1e-12)
    obv = (np.sign(r.fillna(0)) * v).cumsum()
    f["obv_ratio"] = obv / (obv.rolling(20).mean().abs() + 1e-12)
    f["vol_ratio_20"], f["vol_chg"] = v / v.rolling(20).mean(), v.pct_change()
    mf = tp * v
    pos, neg = mf.where(tp > tp.shift(), 0).rolling(14).sum(), mf.where(tp < tp.shift(), 0).rolling(14).sum()
    f["mfi_14"] = 100 - 100 / (1 + pos / (neg + 1e-12))
    for n in (5, 10, 20): f[f"volatility_{n}"] = r.rolling(n).std()
    f["range_pct"], f["gap_pct"], f["close_in_range"] = (h - l) / c, o / c.shift() - 1, (c - l) / (h - l + 1e-12)
    f["dist_high_20"], f["dist_low_20"] = c / h.rolling(20).max() - 1, c / l.rolling(20).min() - 1
    f["weekday"] = pd.DatetimeIndex(d.index).day_of_week
    return f


def make_models(n_feat):
    def lstm():
        i = L.Input((WINDOW, n_feat)); x = L.LSTM(32)(i); return i, x
    def cnn():
        i = L.Input((WINDOW, n_feat)); x = L.Conv1D(32, 3, activation="relu")(i)
        x = L.GlobalMaxPool1D()(L.Conv1D(32, 3, activation="relu")(x)); return i, x
    def attn():
        i = L.Input((WINDOW, n_feat)); h = L.Dense(32)(i)
        a = L.MultiHeadAttention(num_heads=2, key_dim=16)(h, h)
        x = L.GlobalAveragePooling1D()(L.LayerNormalization()(h + a)); return i, x
    out = {}
    for name, fn in (("LSTM", lstm), ("CNN", cnn), ("Attention", attn)):
        tf.keras.utils.set_random_seed(SEED)
        i, x = fn()
        m = tf.keras.Model(i, L.Dense(1, activation="sigmoid")(L.Dropout(0.3)(L.Dense(16, activation="relu")(x))))
        m.compile("adam", "binary_crossentropy", metrics=["accuracy"])
        out[name] = m
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    X, Y, T, D, C = [], [], [], [], []
    for path in sorted(glob.glob(os.path.join(a.raw, "*_yahoo_1y.csv"))):
        tk = re.match(r"(.+?)_yahoo", os.path.basename(path)).group(1)
        d = pd.read_csv(path); d.index = d.Date.str[:10]
        f = indicators(d).dropna()
        assert f.shape[1] >= 40, f.shape
        close, feats = d.close.loc[f.index].values, f.values
        for t in range(WINDOW - 1, len(f) - 1):  # features use rows <= t, label is day t+1
            X.append(feats[t - WINDOW + 1:t + 1]); Y.append(float(close[t + 1] > close[t]))
            T.append(tk); D.append(f.index[t + 1]); C.append(close[t + 1])
    X, Y, T, D, C = map(np.array, (X, Y, T, D, C))
    D = D.astype("datetime64[D]")
    days = np.array(sorted(set(D))); n = len(days)
    cut1, cut2 = days[int(n * .70)], days[int(n * .85)]
    tr, va, te = D < cut1, (D >= cut1) & (D < cut2), D >= cut2
    assert D[tr].max() < D[va].min() and D[va].max() < D[te].min(), "split leaks across time"
    mu, sd = X[tr].reshape(-1, X.shape[2]).mean(0), X[tr].reshape(-1, X.shape[2]).std(0) + 1e-9
    X = ((X - mu) / sd).astype("float32")

    probs, metrics = {}, {}
    cb = tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)
    for name, m in make_models(X.shape[2]).items():
        m.fit(X[tr], Y[tr], validation_data=(X[va], Y[va]), epochs=60, batch_size=32, callbacks=[cb], verbose=0)
        probs[name] = m.predict(X[te], verbose=0).ravel()
        metrics[name] = {"params": int(m.count_params())}
    probs["Ensemble"] = np.mean([probs[k] for k in ("LSTM", "CNN", "Attention")], axis=0)
    yt, k = Y[te], int(te.sum())
    for name, p in probs.items():
        acc = float(((p >= .5) == yt).mean())
        metrics.setdefault(name, {}).update(acc=acc, ci95=float(1.96 * np.sqrt(acc * (1 - acc) / k)))
    base = float(max(yt.mean(), 1 - yt.mean()))
    Dt, Tt, Ct, pt = D[te], T[te], C[te], probs["Ensemble"]
    series = {}
    for tk in sorted(set(Tt)):
        idx = np.where(Tt == tk)[0]
        idx = idx[np.argsort(Dt[idx])]
        series[tk] = [{"d": str(Dt[i]), "c": round(float(Ct[i]), 2), "y": int(yt[i]), "p": round(float(pt[i]), 4)} for i in idx]
    json.dump({"meta": {"tickers": sorted(series), "n_features": int(X.shape[2]), "window": WINDOW,
                        "train": [str(D[tr].min()), str(D[tr].max()), int(tr.sum())],
                        "val": [str(D[va].min()), str(D[va].max()), int(va.sum())],
                        "test": [str(D[te].min()), str(D[te].max()), k],
                        "majority_baseline": base, "metrics": metrics}, "series": series},
              open(a.out, "w"), separators=(",", ":"))
    print(json.dumps({"n_features": X.shape[2], "train/val/test": [int(tr.sum()), int(va.sum()), k],
                      "baseline": round(base, 4), "metrics": metrics}, indent=1))


if __name__ == "__main__":
    main()
