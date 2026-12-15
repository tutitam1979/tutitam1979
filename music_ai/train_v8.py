#!/usr/bin/env python3
"""Musik-KI v5: Netz in reinem NumPy mit Akkord-Eingabe und Taktart (4/4, 3/4, 6/8), größer (H=1536).

Das Netz sagt die nächste Note (Tonhöhe + Dauer) vorher. Eingaben:
  - die letzten N Noten,
  - die Noten, die 2/4/6/8 Takte zuvor an derselben Stelle erklangen (Gedächtnis für Motive),
  - Modus (Dur/Moll/Dorisch/Mixolydisch/Lydisch) und Stimmung (ruhig/fröhlich/wehmütig/lebhaft),
  - Position im Takt und im 8-Takte-Abschnitt (Kadenzen).
Trainingsdaten: echte gemeinfreie Melodien (data/real_tunes.json, siehe extract.py) plus regelbasierte
Perioden als Ergänzung für selten belegte Modus/Stimmungs-Kombinationen.
Aufruf: python3 train.py   (danach: python3 build.py)
"""
import base64
import json
import os
import sys
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(11)

# ---------------------------------------------------------------- Vokabular
LOW, HIGH = 48, 84
DURS = [1, 2, 3, 4, 6, 8]           # Achtel (auch punktierte und ganze Noten)
NP = HIGH - LOW + 1
V = NP * len(DURS)
PAD = V
N, D, H = 32, 24, 1536
LAGBARS = [2, 4, 6, 8]              # Gedächtnis: 2, 4, 6, 8 Takte zurück
LAGS = LAGBARS                       # nur für die Eingabegröße
BLS = [8, 6, 6]                      # Achtel pro Takt: 0 = 4/4, 1 = 3/4, 2 = 6/8
DC = 8                              # Embedding-Größe der Zusatzeingaben
NCF = 36                            # Akkord-Eingabe: Töne+Grundton des aktuellen Akkords, Töne des nächsten Takts
NST = 8                             # Stile: 0 allgemein, 1 irisch, 2 schottisch, 3 deutsch, 4 chinesisch, 5 französisch, 6 renaissance, 7 choral
IN = N * D + len(LAGS) * D + 5 * DC + NCF + DC
PX, PH, WD = 0.15, 0.35, 0.05          # Dropout (Eingabe, versteckt), Gewichtsabnahme


def tok(p, d):
    return (p - LOW) * len(DURS) + DURS.index(d)


def untok(t):
    return LOW + t // len(DURS), DURS[t % len(DURS)]


# ------------------------------------------------------------ Musiktheorie
MODES = {
    "dur": [0, 2, 4, 5, 7, 9, 11],
    "moll": [0, 2, 3, 5, 7, 8, 10],
    "dorisch": [0, 2, 3, 5, 7, 9, 10],
    "mixolydisch": [0, 2, 4, 5, 7, 9, 10],
    "lydisch": [0, 2, 4, 6, 7, 9, 11],
}
MODE_NAMES = list(MODES)
PROGS = {   # Akkord-Stufen (0 = Tonika) für die vier Takte einer Zweitakt-Gruppe
    "dur": [[0, 4, 5, 3], [0, 3, 4, 0], [0, 5, 3, 4]],
    "moll": [[0, 5, 2, 6], [0, 3, 4, 0], [0, 6, 5, 4]],
    "dorisch": [[0, 3, 0, 6], [0, 6, 3, 0], [0, 3, 6, 0]],
    "mixolydisch": [[0, 6, 3, 0], [0, 6, 4, 0], [0, 3, 6, 0]],
    "lydisch": [[0, 1, 0, 4], [0, 1, 4, 0], [0, 4, 1, 0]],
}
# Stimmungen: Rhythmen, Schrittverteilung (-3..+3 Stufen), Tonraum, Mitte
MOODS = {
    "ruhig": dict(rhy=[[4, 4], [4, 2, 2], [2, 2, 4], [2, 2, 2, 2]],
                  p=[0, .04, .40, .14, .36, .05, .01], lo=5, hi=14, c=9),
    "fröhlich": dict(rhy=[[2, 2, 2, 2], [2, 1, 1, 2, 2], [1, 1, 2, 2, 2], [2, 2, 1, 1, 2], [2, 2, 2, 1, 1]],
                     p=[.03, .12, .25, .10, .28, .18, .04], lo=6, hi=16, c=11),
    "wehmütig": dict(rhy=[[4, 2, 2], [2, 2, 4], [2, 1, 1, 2, 2], [4, 4], [2, 2, 2, 2]],
                     p=[.05, .12, .45, .08, .22, .07, .01], lo=3, hi=13, c=8),
    "lebhaft": dict(rhy=[[1, 1, 1, 1, 2, 2], [1, 1, 2, 1, 1, 2], [2, 1, 1, 1, 1, 2], [1, 1, 1, 1, 1, 1, 2],
                         [2, 2, 1, 1, 2]],
                    p=[.04, .14, .24, .06, .26, .20, .06], lo=5, hi=17, c=11),
}
MOOD_NAMES = list(MOODS)
FINAL_BARS = [[4, 4], [2, 2, 4], [4, 2, 2]]
DELTAS = [-3, -2, -1, 0, 1, 2, 3]


def snap(idx, classes, lo, hi):
    c = [i for i in range(lo, hi + 1) if i % 7 in classes]
    return min(c, key=lambda i: (abs(i - idx), rng.random()))


def clip(i, lo, hi):
    return min(max(i, lo), hi)


def rand_deltas(n, mood):
    p = np.array(MOODS[mood]["p"], dtype=float)
    return [0] + [int(rng.choice(DELTAS, p=p / p.sum())) for _ in range(n - 1)]


def make_period(mode, mood, motif=None, start=None):
    """8 Takte: Motiv (T1-2), Variante mit Halbschluss (T3-4), Kontrast (T5-6), Rückkehr + Schluss (T7-8)."""
    sc = [60 + 12 * o + s for o in (-1, 0, 1) for s in MODES[mode]]
    m = MOODS[mood]
    lo, hi = m["lo"], m["hi"]
    if motif is None:
        ra = m["rhy"][rng.integers(len(m["rhy"]))]
        rb = [r for r in m["rhy"] if r[-1] >= 2]
        rb = rb[rng.integers(len(rb))]
        motif = dict(ra=ra, rb=rb, da=rand_deltas(len(ra), mood), db=rand_deltas(len(rb) + 1, mood)[1:])
    ra, rb, da, db = motif["ra"], motif["rb"], motif["da"], motif["db"]
    if start is None:
        start = snap(m["c"] + int(rng.integers(-1, 2)), {0, 2, 4}, lo, hi)

    def phrase(st, sign, end_classes, bar_b=None, final=False, vary=False):
        rbb = bar_b if bar_b is not None else rb
        dbb = db if bar_b is None else rand_deltas(len(bar_b) + 1, mood)[1:]
        dd = list(da) + list(dbb)
        if vary and len(dd) > 3 and rng.random() < 0.5:
            k = int(rng.integers(1, len(dd) - 1))
            dd[k] += int(rng.choice([-1, 1]))
        idx = [clip(st, lo, hi)]
        for d in dd[1:]:
            idx.append(clip(idx[-1] + sign * d, lo, hi))
        last = snap(idx[-1], end_classes, lo, hi)
        if final and len(idx) >= 2:
            idx[-2] = clip(last + (1 if idx[-2] >= last else -1), lo, hi)
        idx[-1] = last
        return idx, list(ra) + list(rbb)

    sign3 = int(rng.choice([1, -1]))
    shift3 = int(rng.choice([2, 3, -2])) if mood != "wehmütig" else int(rng.choice([-2, 2]))
    final_bar = FINAL_BARS[rng.integers(len(FINAL_BARS))]
    parts = [
        phrase(start, 1, {0, 2, 4}),
        phrase(start, 1, {1, 4}, vary=True),
        phrase(start + shift3, sign3, {2, 4, 0}, vary=True),
        phrase(start, 1, {0}, bar_b=final_bar, final=True),
    ]
    out = []
    for idxs, durs in parts:
        for i, d in zip(idxs, durs):
            out.append(tok(sc[i], d))
    return out, motif, start


def make_tune(mode, mood, bars=16):
    t, motif, start = make_period(mode, mood)
    if bars >= 16:
        if rng.random() < 0.5:           # zweite Periode: dasselbe Motiv, andere Variation
            t2, _, _ = make_period(mode, mood, motif=motif, start=start)
        else:                            # oder neues Motiv
            t2, _, _ = make_period(mode, mood)
        t = t + t2
    return t


MODE_OF = {}


def timeline(toks):
    return np.repeat(np.array(toks, dtype=np.int32), [untok(t)[1] for t in toks])


SCALES = [MODES[m] for m in MODE_NAMES]


def triads(m):
    sc, out = SCALES[m], []
    for d in range(7):
        r = sc[d]
        t = sc[(d + 2) % 7] + (12 if d + 2 >= 7 else 0)
        f = sc[(d + 4) % 7] + (12 if d + 4 >= 7 else 0)
        if f - r == 7:
            out.append((d, r, t - r))
    return out


PRIOR = [.15, 0, .02, .08, .1, .05, 0]


def harmonize(t, m, bl=8):
    """Je Takt der passende Dreiklang (Viterbi): (Stufe, Grundton, Terz-Abstand)."""
    CH = triads(m)
    total = sum(untok(k)[1] for k in t)
    nb = max(1, round(total / bl))
    wt = np.zeros((nb, 12))
    c = 0
    for k in t:
        p, d = untok(k)
        pc = (p - 60) % 12
        for u in range(c, c + d):
            b = u // bl
            if b < nb:
                wt[b, pc] += 1.5 if u % bl in (0, bl // 2) else 1.0
        c += d

    def local(b, ch):
        w = wt[b]
        tot = w.sum()
        if tot == 0:
            return 0.0
        s = [ch[1] % 12, (ch[1] + ch[2]) % 12, (ch[1] + 7) % 12]
        return (w[s].sum() + 0.3 * w[s[0]]) / tot + PRIOR[ch[0]]

    def trans(x, y):
        if x[0] == y[0]:
            return .05
        iv = (y[0] - x[0]) % 7
        return .12 if iv == 3 else .06 if iv in (1, 6) else .04 if iv in (2, 5) else 0.0

    NEG = -1e9
    dp = np.full((nb, len(CH)), NEG)
    bk = np.zeros((nb, len(CH)), int)
    for b in range(nb):
        for i, ch in enumerate(CH):
            if (b == 0 or b == nb - 1) and ch[0] != 0:
                continue
            ls = local(b, ch) + (.2 if b == nb - 2 and ch[0] in (3, 4) else 0)
            if b == 0:
                dp[b, i] = ls
                continue
            best, bi = NEG, -1
            for j, pc in enumerate(CH):
                if dp[b - 1, j] <= NEG / 2:
                    continue
                v = dp[b - 1, j] + trans(pc, ch)
                if v > best:
                    best, bi = v, j
            if bi >= 0:
                dp[b, i] = best + ls
                bk[b, i] = bi
    i = int(np.argmax(dp[nb - 1]))
    out = [None] * nb
    for b in range(nb - 1, -1, -1):
        out[b] = CH[i]
        i = bk[b, i]
    return out


def chord_feat(cur, nxt):
    f = np.zeros(NCF, np.int8)
    for p in (cur[1] % 12, (cur[1] + cur[2]) % 12, (cur[1] + 7) % 12):
        f[p] = 1
    f[12 + cur[1] % 12] = 1
    for p in (nxt[1] % 12, (nxt[1] + nxt[2]) % 12, (nxt[1] + 7) % 12):
        f[24 + p] = 1
    return f


def chord_rows(chords, starts, bl=8):
    nb = len(chords)
    cf = np.zeros((len(starts), NCF), np.int8)
    for i, s in enumerate(starts):
        b = min(int(s) // bl, nb - 1)
        cf[i] = chord_feat(chords[b], chords[min(b + 1, nb - 1)])
    return cf


def features(toks, bl=8, mode=0):
    """Eingaben für jede Position einer Melodie."""
    n = len(toks)
    durs = np.array([untok(t)[1] for t in toks])
    starts = np.concatenate([[0], np.cumsum(durs)[:-1]])
    tl = np.repeat(np.array(toks, dtype=np.int32), durs)
    padded = np.concatenate([np.full(N, PAD, np.int32), np.array(toks, np.int32)])
    ctx = sliding_window_view(padded, N)[:n]
    lb = np.stack([np.where(starts - L * bl >= 0, tl[np.clip(starts - L * bl, 0, None)], PAD) for L in LAGBARS], 1)
    return ctx, lb, starts % bl, (starts // bl) % 8, chord_rows(harmonize(toks, mode, bl), starts, bl)


def build(tunes, labels):
    X, LB, C, Y, CF = [], [], [], [], []
    cache = {}
    for t, (mo, mdi, mt, st) in zip(tunes, labels):
        key = (id(t), mo, mt)
        if key not in cache:
            cache[key] = features(t, BLS[mt], mo)
        ctx, lb, pos, bar8, cf = cache[key]
        CF.append(cf)
        X.append(ctx)
        LB.append(lb)
        C.append(np.stack([np.full(len(t), mo), np.full(len(t), mdi), pos, bar8, np.full(len(t), mt), np.full(len(t), st)], 1))
        Y.append(np.array(t))
    return (np.concatenate(X).astype(np.int16), np.concatenate(LB).astype(np.int16),
            np.concatenate(C).astype(np.int8), np.concatenate(Y).astype(np.int16), np.concatenate(CF))


# ------------------------------------------------------------------- Modell
def init():
    f = np.float32
    r = lambda *s: rng.standard_normal(s)
    return {
        "E": (r(V + 1, D) * 0.1).astype(f),
        "Em": (r(len(MODES), DC) * 0.1).astype(f), "Eo": (r(len(MOODS), DC) * 0.1).astype(f),
        "Ep": (r(8, DC) * 0.1).astype(f), "Eb": (r(8, DC) * 0.1).astype(f), "Et": (r(3, DC) * 0.1).astype(f), "Es": (r(NST, DC) * 0.1).astype(f),
        "W1": (r(IN, H) * np.sqrt(1.0 / IN)).astype(f), "b1": np.zeros(H, f),
        "W2": (r(H, V) * np.sqrt(1.0 / H)).astype(f), "b2": np.zeros(V, f),
    }


def forward(P, X, LB, C, CF):
    n = len(X)
    x = np.concatenate([P["E"][X].reshape(n, -1), P["E"][LB].reshape(n, -1),
                        P["Em"][C[:, 0]], P["Eo"][C[:, 1]], P["Ep"][C[:, 2]], P["Eb"][C[:, 3]], P["Et"][C[:, 4]], CF.astype(np.float32), P["Es"][C[:, 5]]], 1)
    h = np.tanh(x @ P["W1"] + P["b1"])
    return x, h, h @ P["W2"] + P["b2"]


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def loss_acc(P, data):
    X, LB, C, Y, CF = data
    tot, cor = 0.0, 0
    for i in range(0, len(X), 4096):
        s = slice(i, i + 4096)
        p = softmax(forward(P, X[s], LB[s], C[s], CF[s])[2])
        tot += -np.log(p[np.arange(len(p)), Y[s]] + 1e-9).sum()
        cor += (p.argmax(1) == Y[s]).sum()
    return tot / len(X), cor / len(X)


def train(P, tr, va, steps, B=256, lr0=float(os.environ.get('LR0', '3e-3')), lr1=1e-4):
    f = np.float32
    X, LB, C, Y, CF = tr
    m = {k: np.zeros_like(v) for k, v in P.items()}
    v = {k: np.zeros_like(x) for k, x in P.items()}
    best = (1e9, None)
    t0 = time.time()
    s0 = 0
    ck = os.path.join(HERE, "build", os.environ.get("CKPT", "ckpt_v8.npz"))
    TL = float(os.environ.get("TLIMIT", "0"))
    if os.path.exists(ck):                                    # Fortsetzen
        z = np.load(ck)
        for k in P:
            P[k][...] = z["P_" + k]
            m[k][...] = z["m_" + k]
            v[k][...] = z["v_" + k]
        s0 = int(z["s"])
        best = (float(z["bl"]), {k: z["B_" + k] for k in P})
        print(f"Fortsetzung ab Schritt {s0}", flush=True)
    for s in range(s0 + 1, steps + 1):
        if TL and time.time() - t0 > TL:
            np.savez(ck, s=s - 1, bl=best[0], **{"P_" + k: P[k] for k in P}, **{"m_" + k: m[k] for k in P},
                     **{"v_" + k: v[k] for k in P}, **{"B_" + k: (best[1] or P)[k] for k in P})
            print("Zwischenstand gesichert, bitte erneut starten", flush=True)
            sys.exit(3)
        lr = lr1 + 0.5 * (lr0 - lr1) * (1 + np.cos(np.pi * s / steps))
        ix = rng.integers(0, len(X), B)
        xb, lb, cb, yb = X[ix], LB[ix], C[ix], Y[ix]
        x, h0, _ = forward(P, xb, lb, cb, CF[ix])
        n_ = len(xb)
        mx = (rng.random(x.shape) > PX).astype(f) / (1 - PX)        # Dropout auf den Eingaben
        x = x * mx
        h = np.tanh(x @ P["W1"] + P["b1"])
        mh = (rng.random(h.shape) > PH).astype(f) / (1 - PH)        # Dropout auf der versteckten Schicht
        hd = h * mh
        lg = hd @ P["W2"] + P["b2"]
        d = softmax(lg)
        d[np.arange(B), yb] -= 1
        d = (d / B).astype(f)
        g = {"W2": hd.T @ d, "b2": d.sum(0)}
        dz = ((d @ P["W2"].T) * mh) * (1 - h * h)
        g["W1"], g["b1"] = x.T @ dz, dz.sum(0)
        dx = (dz @ P["W1"].T) * mx
        a, b_ = N * D, N * D + len(LAGS) * D
        gE = np.zeros_like(P["E"])
        np.add.at(gE, xb, dx[:, :a].reshape(B, N, D))
        np.add.at(gE, lb, dx[:, a:b_].reshape(B, len(LAGS), D))
        g["E"] = gE
        for k, name, col in (("Em", 0, b_), ("Eo", 1, b_ + DC), ("Ep", 2, b_ + 2 * DC), ("Eb", 3, b_ + 3 * DC), ("Et", 4, b_ + 4 * DC), ("Es", 5, b_ + 5 * DC + NCF)):
            gg = np.zeros_like(P[k])
            np.add.at(gg, cb[:, name], dx[:, col:col + DC])
            g[k] = gg
        for k in P:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
            P[k] -= (lr * (m[k] / (1 - 0.9 ** s)) / (np.sqrt(v[k] / (1 - 0.999 ** s)) + 1e-8)).astype(f)
            if k in ("W1", "W2", "E"):
                P[k] *= f(1 - lr * WD)                                 # Gewichtsabnahme
        if s % 250 == 0:
            vl, va_ = loss_acc(P, va)
            if vl < best[0]:
                best = (vl, {k: x.copy() for k, x in P.items()})
            if s % 1000 == 0:
                print(f"Schritt {s:5d}  val-loss {vl:.3f}  val-acc {va_:.3f}  bester {best[0]:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    for k in P:
        P[k][...] = best[1][k]


# ----------------------------------------------------------- Erzeugen / Test
CYC = [[[0, 4, 5, 3], [0, 5, 3, 4], [0, 3, 4, 0], [0, 3, 0, 4]], [[0, 5, 2, 6], [0, 6, 5, 4], [0, 3, 6, 2], [0, 5, 3, 6]],
       [[0, 3, 0, 6], [0, 6, 3, 0], [0, 3, 6, 0]], [[0, 6, 3, 0], [0, 3, 6, 0], [0, 3, 0, 6]],
       [[0, 1, 0, 4], [0, 1, 4, 0], [0, 4, 1, 0]]]


def make_prog(m, nbars):
    CH = {c[0]: c for c in triads(m)}
    opts = [c for c in CYC[m] if all(d in CH for d in c)]
    cyc = opts[rng.integers(len(opts))]
    pr = [CH[cyc[b % 4]] for b in range(nbars)]
    pr[-1] = CH[0]
    if nbars > 2:
        pr[-2] = CH[4] if 4 in CH else CH[3]
    return pr


def generate(P, mode, mood, meter, seed, bars, chords=None, temp=0.8, topk=12, style=0):
    bl = BLS[meter]
    chords = chords or make_prog(mode, bars)
    toks = list(seed)
    tl = list(timeline(toks))
    total = bars * bl
    cum = len(tl)
    while cum < total:
        ctx = np.array([([PAD] * N + toks)[-N:]], np.int16)
        lb = np.array([[tl[cum - L * bl] if cum - L * bl >= 0 else PAD for L in LAGBARS]], np.int16)
        c = np.array([[mode, mood, cum % bl, (cum // bl) % 8, meter, style]], np.int8)
        b_ = min(cum // bl, len(chords) - 1)
        cf = chord_feat(chords[b_], chords[min(b_ + 1, len(chords) - 1)])[None]
        lg = forward(P, ctx, lb, c, cf)[2][0] / temp
        room = total - cum
        pp = untok(toks[-1])[0] if toks else -1
        p2 = untok(toks[-2])[0] if len(toks) > 1 else -2
        for t in range(V):
            p_, d_ = untok(t)
            if d_ > room or (cum + d_ == total and (p_ - 60) % 12 != 0):
                lg[t] = -1e9
            elif p_ == pp:
                lg[t] = -1e9 if pp == p2 else lg[t] - 0.8 / temp
        lg[lg < np.sort(lg)[-topk]] = -1e9
        pr = np.exp(lg - lg.max())
        pr /= pr.sum()
        t = int(rng.choice(V, p=pr))
        toks.append(t)
        tl += [t] * untok(t)[1]
        cum += untok(t)[1]
    return toks


STYLE_NAMES = ["allgemein", "irisch", "schottisch", "deutsch", "chinesisch", "französisch", "renaissance", "choral"]


def style_of(r):
    s, f = r["src"], (r.get("file") or "")
    if s in ("oneills1850", "ryansMammoth") or f.startswith("irl"):
        return 1
    if s == "airdsAirs":
        return 2
    if s == "essenFolksong":
        if f.startswith(("erk", "boehme", "fink", "altdeu", "kinder", "ballad", "zuccal")):
            return 3
        if f.startswith("han"):
            return 4
        if f.startswith(("lot", "lux")):
            return 5
        return 0
    if s in ("palestrina", "josquin", "monteverdi", "trecento", "ciconia"):
        return 6
    if s == "bach":
        return 7
    return 0


def load_real():
    """Echte Melodien -> Token, Modus und Stimmung (Stimmung aus Dichte, Tonhöhe und Sprüngen)."""
    raw = json.load(open(os.path.join(HERE, "data", "real_tunes.json"))) + json.load(open(os.path.join(HERE, "data", "real_tunes_pop909.json")))
    feats = []
    for r in raw:
        notes = [(m, d) for m, d in r["notes"]]
        bl = r.get("bl", 8)
        bars = sum(d for _, d in notes) / bl
        ps = [m for m, _ in notes]
        leaps = np.mean([abs(a - b) > 2 for a, b in zip(ps, ps[1:])])
        feats.append((len(notes) / bars * 8 / bl, np.mean(ps), leaps))
    f = np.array(feats)
    # Stimmung nach absoluter Notendichte: Reels (>= 6,5 Noten/Takt, Achtelketten) sind "lebhaft";
    # die singbaren Melodien (Choräle, langsamere Tänze) teilen sich auf ruhig/fröhlich/wehmütig auf.
    calm = f[:, 0] < 6.5
    t1 = np.percentile(f[calm, 0], 33)
    mid = f[calm & (f[:, 0] > t1)]
    z = lambda col, x: (x - mid[:, col].mean()) / (mid[:, col].std() + 1e-9)
    tunes, labels, srcs = [], [], []
    for r, (dens, pitch, leaps) in zip(raw, feats):
        if dens >= 6.5:
            mood = "lebhaft"
        elif dens <= t1:
            mood = "ruhig"
        else:
            mood = "fröhlich" if z(1, pitch) + z(2, leaps) >= 0 else "wehmütig"
        tunes.append([tok(m, d) for m, d in r["notes"]])
        labels.append((MODE_NAMES.index(r["mode"]), MOOD_NAMES.index(mood), r.get("meter", 0), style_of(r)))
        srcs.append(r["src"])
    return tunes, labels, srcs


def ngrams(tunes, n=10):
    s = set()
    for t in tunes:
        for i in range(len(t) - n + 1):
            s.add(tuple(t[i:i + n]))
    return s


def chord_hit(tunes, mode, chords_list=None, bl=8):
    """Anteil der Töne auf betonten Zeiten (Viertelschlag), die zum Akkord gehören."""
    hit = n = 0
    for i, t in enumerate(tunes):
        ch = chords_list[i] if chords_list else harmonize(t, mode, bl)
        c = 0
        for k in t:
            p, d = untok(k)
            if c % (bl // 2) == 0:
                x = ch[min(c // bl, len(ch) - 1)]
                n += 1
                hit += (p - 60) % 12 in (x[1] % 12, (x[1] + x[2]) % 12, (x[1] + 7) % 12)
            c += d
    return hit / max(n, 1)


def stats(tunes, mode, bl=8):
    iv = set(MODES[mode])
    n = ins = step = pairs = rep = repn = endton = 0
    notes_per_bar, pitches = [], []
    for t in tunes:
        cum, prev = 0, None
        tl = timeline(t)
        for k in t:
            p, d = untok(k)
            n += 1
            ins += (p - 60) % 12 in iv
            if prev is not None:
                pairs += 1
                step += abs(p - prev) <= 2
            if cum >= 2 * bl:
                repn += 1
                rep += untok(int(tl[cum - 2 * bl]))[0] == p
            prev = p
            cum += d
            pitches.append(p)
        notes_per_bar.append(len(t) / (cum / bl))
        endton += (untok(t[-1])[0] - 60) % 12 == 0
    return dict(scale=ins / n, step=step / pairs, rep=rep / max(repn, 1), npb=np.mean(notes_per_bar),
                pitch=np.mean(pitches), tonic=endton / len(tunes))


def export(P, seeds, path):
    out = {"N": N, "D": D, "H": H, "V": V, "PAD": PAD, "LOW": LOW, "DURS": DURS, "LAGS": LAGBARS, "DC": DC,
           "NCF": NCF, "NST": NST, "styles": STYLE_NAMES, "BLS": BLS, "LAGBARS": LAGBARS, "modes": MODE_NAMES, "moods": MOOD_NAMES, "seeds": seeds}
    for k in P:
        out[k] = base64.b64encode(P[k].astype("<f4").tobytes()).decode()
    with open(path, "w") as fh:
        json.dump(out, fh, separators=(",", ":"))


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
    synth = int(sys.argv[2]) if len(sys.argv) > 2 else 80
    rep = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    t0 = time.time()
    rt, rl, rs = load_real()
    order = rng.permutation(len(rt))
    nva = max(60, len(rt) // 10)
    va_i, tr_i = order[:nva], order[nva:]
    print(f"Echte Melodien: {len(rt)} ({len(tr_i)} Training, {nva} Test, noch nie gesehen); Töne: {sum(map(len, rt))}")
    print("Taktarten (4/4, 3/4, 6/8):", np.bincount([l[2] for l in rl], minlength=3))
    cnt = np.zeros((len(MODES), len(MOODS)), int)
    for (a_, b_, *_) in rl:
        cnt[a_, b_] += 1
    print("Echte Melodien je Modus (Zeilen) und Stimmung (ruhig, fröhlich, wehmütig, lebhaft):")
    for i, m in enumerate(MODE_NAMES):
        print(f"  {m:12s}", cnt[i])
    LIVELY = MOOD_NAMES.index("lebhaft")
    tunes, labels = [], []
    nd = 0
    ND = len(DURS)
    for i in tr_i:
        k = 1 if rl[i][1] == LIVELY else rep
        tunes += [rt[i]] * k
        labels += [rl[i]] * k
        ps = [untok(x)[0] for x in rt[i]]
        for sh in (-12, 12):                                   # Oktavversetzte Kopien (Grundton bleibt) -> mehr Tonlagen-Vielfalt
            if LOW <= min(ps) + sh and max(ps) + sh <= LOW + 36:
                tunes.append([x + sh * ND for x in rt[i]])
                labels.append(rl[i])
                nd += 1
    print(f"Oktavversetzte Zusatzkopien: {nd}", flush=True)
    nsyn = 0
    for mi, mode in enumerate(MODE_NAMES):
        for oi, mood in enumerate(MOOD_NAMES):
            for _ in range(synth):
                tunes.append(make_tune(mode, mood))
                labels.append((mi, oi, 0, 0))
                nsyn += 1
    tr = build(tunes, labels)
    vt, vl_ = [rt[i] for i in va_i], [rl[i] for i in va_i]
    va = build(vt, vl_)
    P = init()
    if os.environ.get('INIT'):                                  # Weitertraining ab vorhandenen Gewichten
        z = np.load(os.environ['INIT'])
        for k in P:
            if k not in z.files:
                continue
            if P[k].shape == z[k].shape:
                P[k][...] = z[k]
            elif k == "W1":
                P[k][:z[k].shape[0]] = z[k]                      # neue Stil-Zeilen starten bei 0
                P[k][z[k].shape[0]:] = 0
    nparams = sum(v.size for v in P.values())
    print(f"Daten: {len(tr[0])} Trainings-, {len(va[0])} Testbeispiele; Parameter: {nparams}", flush=True)
    train(P, tr, va, steps)
    os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
    np.savez(os.path.join(HERE, "build", "weights_v8.npz"), **P)       # sofort sichern
    vl, vacc = loss_acc(P, va)
    print(f"Endergebnis auf unbekannten echten Melodien: loss {vl:.3f}, Trefferquote {vacc:.3f}", flush=True)
    for mt, nm in enumerate(["4/4", "3/4", "6/8"]):
        idx = [i for i, l in enumerate(vl_) if l[2] == mt]
        if len(idx) >= 5:
            sub = build([vt[i] for i in idx], [vl_[i] for i in idx])
            l_, a_ = loss_acc(P, sub)
            print(f"  Taktart {nm}: {len(idx)} Melodien, loss {l_:.3f}, Trefferquote {a_:.3f}", flush=True)

    for st, nm in enumerate(STYLE_NAMES):
        idx = [i for i, l in enumerate(vl_) if l[3] == st]
        if len(idx) >= 5:
            l_, a_ = loss_acc(P, build([vt[i] for i in idx], [vl_[i] for i in idx]))
            print(f"  Stil {nm}: {len(idx)} Melodien, loss {l_:.3f}, Trefferquote {a_:.3f}", flush=True)
    seen = ngrams([rt[i] for i in tr_i])
    seeds = [[{m: {o: [] for o in MOOD_NAMES} for m in MODE_NAMES} for _ in range(3)] for _ in range(NST)]
    pool = [(rt[i], rl[i]) for i in tr_i] + list(zip(tunes[-nsyn:], labels[-nsyn:]))
    for src_t, (mi, oi, mt, st) in pool:
        s = seeds[st][mt][MODE_NAMES[mi]][MOOD_NAMES[oi]]
        bl = BLS[mt]
        if len(s) < (40 if st == 0 else 24):
            bar, cum = [], 0
            for k in src_t:
                bar.append(k)
                cum += untok(k)[1]
                if cum >= bl:
                    break
            if cum == bl:
                s.append(bar)

    print("\nQualität erzeugter Melodien (16 Takte, Kreativität 0.8) | echte Melodien der Zelle:")
    print("Tonleiter, Schritte, Wiederholung nach 2 Takten, Noten/Takt, mittl. Tonhöhe, Schluss auf Grundton, Akkordtöne auf betonten Zeiten, Auswendig-Anteil")
    tot_copy = tot_n = 0
    cells = [(0, mi, oi) for mi in range(5) for oi in range(4)] + [(mt, mi, oi) for mt in (1, 2) for mi in (0, 1) for oi in range(4)]
    for mt, mi, oi in cells:
        mode, mood, bl = MODE_NAMES[mi], MOOD_NAMES[oi], BLS[mt]
        if not seeds[0][mt][mode][mood]:
            continue
        chs = [make_prog(mi, 16) for _ in range(10)]
        gen = [generate(P, mi, oi, mt, seeds[0][mt][mode][mood][i % len(seeds[0][mt][mode][mood])], 16, chs[i]) for i in range(10)]
        ref = [rt[i] for i in tr_i if rl[i][:3] == (mi, oi, mt)][:40]
        g = stats(gen, mode, bl)
        g['hit'] = chord_hit(gen, mi, chs, bl)
        cp = sum(tuple(t[j:j + 10]) in seen for t in gen for j in range(len(t) - 9))
        nn = sum(len(t) - 9 for t in gen)
        tot_copy += cp
        tot_n += nn
        r = stats(ref, mode, bl) if len(ref) >= 3 else None
        rs_ = f"{r['scale']:.0%} {r['step']:.0%} {r['rep']:.0%} {r['npb']:.1f} {r['pitch']:.0f} {r['tonic']:.0%} akkord {chord_hit(ref, mi, None, bl):.0%}" if r else f"(nur {len(ref)} echte)"
        print(f"{['4/4','3/4','6/8'][mt]} {mode:12s} {mood:9s} | {g['scale']:.0%} {g['step']:.0%} {g['rep']:.0%} {g['npb']:.1f} {g['pitch']:.0f} {g['tonic']:.0%} akkord {g['hit']:.0%} auswendig {cp / nn:.0%} | {rs_}", flush=True)
    print(f"\nAuswendig gespielt insgesamt: {tot_copy / tot_n:.1%} aller 10-Noten-Folgen")
    export(P, seeds, os.path.join(HERE, "build", "weights_v8.json"))
    print(f"\nFertig in {time.time() - t0:.0f}s, Gewichte: {nparams * 4 / 1e6:.2f} MB (float32), {nparams} Parameter")


if __name__ == "__main__":
    main()
