#!/usr/bin/env python3
"""Musik-KI: Mini-Netz in reinem NumPy (Training von Hand per Backpropagation).

Ablauf: Trainingsmelodien erzeugen -> Netz trainieren -> Gewichte exportieren
-> Web-App (web/index.html) bauen. Aufruf: python3 train.py
"""
import base64
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- Vokabular
LOW, HIGH = 48, 84                 # MIDI-Tonraum
DURS = [1, 2, 4]                   # Dauer in Achteln
NP = HIGH - LOW + 1
V = NP * len(DURS)                 # Token = (Tonhöhe, Dauer)
PAD = V                            # Füll-Token für den Melodieanfang
N, D, H = 32, 24, 384              # Kontextlänge, Embedding, versteckte Schicht


def tok(p, d):
    return (p - LOW) * len(DURS) + DURS.index(d)


def untok(t):
    return LOW + t // len(DURS), DURS[t % len(DURS)]


# ---------------------------------------------------- Trainingsdaten (Regeln)
MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 10]
PROGS = [[0, 4, 5, 3], [0, 5, 3, 4], [0, 3, 4, 0], [5, 3, 0, 4], [0, 3, 5, 4], [0, 4, 3, 4]]
RHY = [[2, 2, 2, 2], [1, 1, 2, 2, 2], [4, 2, 2], [2, 2, 4], [2, 1, 1, 2, 2],
       [1, 1, 1, 1, 2, 2], [4, 4], [2, 2, 2, 1, 1], [2, 2, 1, 1, 2]]
IDX_LO, IDX_HI = 2, 18


def make_tune(minor, bars=16):
    sc = [60 + 12 * o + s for o in (-1, 0, 1) for s in (MINOR if minor else MAJOR)]
    prog = PROGS[rng.integers(len(PROGS))]
    base = [RHY[rng.integers(len(RHY))] for _ in range(4)]
    idx = 7 + int(rng.choice([0, 2, 4]))
    out = []
    for b in range(bars):
        deg = prog[b % 4]
        chord = [i for i in range(IDX_LO, IDX_HI + 1) if (i - deg) % 7 in (0, 2, 4)]
        rhy = base[b % 4] if rng.random() < 0.7 else RHY[rng.integers(len(RHY))]
        phrase_end = b % 8 == 7
        if phrase_end:
            rhy = [[4, 4], [2, 2, 4], [2, 2, 2, 2]][rng.integers(3)]
        t = 0
        for j, d in enumerate(rhy):
            last = phrase_end and j == len(rhy) - 1
            if last:
                cands = [i for i in range(IDX_LO, IDX_HI + 1) if i % 7 == 0]
                idx = min(cands, key=lambda i: (abs(i - idx), rng.random()))
            elif j == 0 or (t % 4 == 0 and rng.random() < 0.6):
                idx = min(chord, key=lambda i: (abs(i - idx), rng.random()))
            else:
                step = int(rng.choice([-2, -1, 0, 1, 2], p=[.12, .30, .16, .30, .12]))
                if idx > 15:
                    step -= int(rng.random() < 0.4)
                if idx < 5:
                    step += int(rng.random() < 0.4)
                idx = min(max(idx + step, IDX_LO), IDX_HI)
            out.append(tok(sc[idx], d))
            t += d
    return out


def build(tunes):
    X, Y = [], []
    for t in tunes:
        seq = [PAD] * N + t
        for i in range(N, len(seq)):
            X.append(seq[i - N:i])
            Y.append(seq[i])
    return np.array(X, dtype=np.int32), np.array(Y, dtype=np.int32)


# ------------------------------------------------------------------- Modell
def init():
    f = np.float32
    return {
        "E": (rng.standard_normal((V + 1, D)) * 0.1).astype(f),
        "W1": (rng.standard_normal((N * D, H)) * np.sqrt(1.0 / (N * D))).astype(f),
        "b1": np.zeros(H, f),
        "W2": (rng.standard_normal((H, V)) * np.sqrt(1.0 / H)).astype(f),
        "b2": np.zeros(V, f),
    }


def forward(P, X):
    x = P["E"][X].reshape(len(X), -1)
    h = np.tanh(x @ P["W1"] + P["b1"])
    return x, h, h @ P["W2"] + P["b2"]


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def loss_acc(P, X, Y):
    tot, cor = 0.0, 0
    for i in range(0, len(X), 4096):
        _, _, lg = forward(P, X[i:i + 4096])
        p = softmax(lg)
        tot += -np.log(p[np.arange(len(p)), Y[i:i + 4096]] + 1e-9).sum()
        cor += (p.argmax(1) == Y[i:i + 4096]).sum()
    return tot / len(X), cor / len(X)


def train(P, Xtr, Ytr, Xva, Yva, steps=14000, B=256, lr0=3e-3, lr1=1e-4):
    f = np.float32
    m = {k: np.zeros_like(v) for k, v in P.items()}
    v = {k: np.zeros_like(x) for k, x in P.items()}
    b1c, b2c, eps = 0.9, 0.999, 1e-8
    t0 = time.time()
    best = (1e9, None)
    for s in range(1, steps + 1):
        lr = lr1 + 0.5 * (lr0 - lr1) * (1 + np.cos(np.pi * s / steps))
        ix = rng.integers(0, len(Xtr), B)
        X, Y = Xtr[ix], Ytr[ix]
        x, h, lg = forward(P, X)
        d = softmax(lg)
        d[np.arange(B), Y] -= 1
        d = (d / B).astype(f)
        g = {"W2": h.T @ d, "b2": d.sum(0)}
        dz = (d @ P["W2"].T) * (1 - h * h)
        g["W1"], g["b1"] = x.T @ dz, dz.sum(0)
        dx = (dz @ P["W1"].T).reshape(B, N, D)
        gE = np.zeros_like(P["E"])
        np.add.at(gE, X, dx)
        g["E"] = gE
        for k in P:
            m[k] = b1c * m[k] + (1 - b1c) * g[k]
            v[k] = b2c * v[k] + (1 - b2c) * g[k] ** 2
            mh = m[k] / (1 - b1c ** s)
            vh = v[k] / (1 - b2c ** s)
            P[k] -= (lr * mh / (np.sqrt(vh) + eps)).astype(f)
        if s % 250 == 0:
            vl, va = loss_acc(P, Xva, Yva)
            if vl < best[0]:
                best = (vl, {k: x.copy() for k, x in P.items()})
            if s % 1000 == 0:
                print(f"Schritt {s:5d}  val-loss {vl:.3f}  val-acc {va:.3f}  bester {best[0]:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    for k in P:
        P[k][...] = best[1][k]


# ----------------------------------------------------------- Erzeugen / Test
def generate(P, seed, bars, temp=0.8, topk=12):
    toks = list(seed)
    cum = sum(untok(t)[1] for t in toks)
    total = bars * 8
    while cum < total:
        ctx = ([PAD] * N + toks)[-N:]
        _, _, lg = forward(P, np.array([ctx], dtype=np.int32))
        lg = lg[0] / temp
        room = min(8 - cum % 8, total - cum)
        for t in range(V):
            if untok(t)[1] > room:
                lg[t] = -1e9
        thr = np.sort(lg)[-topk]
        lg[lg < thr] = -1e9
        p = np.exp(lg - lg.max())
        p /= p.sum()
        t = int(rng.choice(V, p=p))
        toks.append(t)
        cum += untok(t)[1]
    return toks


def stats(tunes, minor):
    iv = set(MINOR if minor else MAJOR)
    n = ins = step = cross = pairs = 0
    for t in tunes:
        cum, prev = 0, None
        for k in t:
            p, d = untok(k)
            n += 1
            ins += (p - 60) % 12 in iv
            cross += (cum % 8) + d > 8
            if prev is not None:
                pairs += 1
                step += abs(p - prev) <= 2
            prev = p
            cum += d
    return ins / n, step / pairs, cross / n


def export(P, seeds, path):
    names = ["E", "W1", "b1", "W2", "b2"]
    out = {"N": N, "D": D, "H": H, "V": V, "PAD": PAD, "LOW": LOW, "DURS": DURS, "seeds": seeds}
    for k in names:
        out[k] = base64.b64encode(P[k].astype("<f4").tobytes()).decode()
    with open(path, "w") as fh:
        json.dump(out, fh, separators=(",", ":"))


def main():
    t0 = time.time()
    tunes = [make_tune(minor=i % 2 == 1) for i in range(8000)]
    ntr = int(len(tunes) * 0.9)
    Xtr, Ytr = build(tunes[:ntr])
    Xva, Yva = build(tunes[ntr:])
    P = init()
    nparams = sum(v.size for v in P.values())
    print(f"Daten: {len(Xtr)} Trainings-, {len(Xva)} Validierungsbeispiele; Parameter: {nparams}")
    train(P, Xtr, Ytr, Xva, Yva)
    vl, va = loss_acc(P, Xva, Yva)
    print(f"Endergebnis val-loss {vl:.3f} val-acc {va:.3f}")

    # Qualitätscheck: erzeugte Melodien vs. Trainingsdaten
    seeds = {"major": [], "minor": []}
    for i, t in enumerate(tunes[:200]):
        bar, cum = [], 0
        for k in t:
            bar.append(k)
            cum += untok(k)[1]
            if cum >= 8:
                break
        seeds["minor" if i % 2 else "major"].append(bar)
    seeds = {k: v[:40] for k, v in seeds.items()}
    for name, minor in (("Dur", False), ("Moll", True)):
        gen = [generate(P, seeds["minor" if minor else "major"][i % 40], 16) for i in range(40)]
        ref = [t for i, t in enumerate(tunes[:200]) if (i % 2 == 1) == minor]
        a, b, c = stats(gen, minor)
        ra, rb, rc = stats(ref, minor)
        print(f"{name}: in Tonleiter {a:.1%} (Daten {ra:.1%}) | Schrittbewegung {b:.1%} (Daten {rb:.1%}) | "
              f"Taktgrenze verletzt {c:.1%} (Daten {rc:.1%})")

    os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
    export(P, seeds, os.path.join(HERE, "build", "weights.json"))
    np.savez(os.path.join(HERE, "build", "weights.npz"), **P)
    print(f"Fertig in {time.time() - t0:.0f}s, Gewichte: {nparams * 4 / 1e6:.2f} MB (float32)")


if __name__ == "__main__":
    main()
