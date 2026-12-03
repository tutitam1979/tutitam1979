#!/usr/bin/env python3
"""Musik-KI v4: kleiner Transformer (JAX, CPU) statt einfachem Netz.

Decoder-only, 4 Schichten, Aufmerksamkeit über den bisherigen Verlauf mit lernbarer
Zeit-Abstands-Gewichtung (der Kopf kann gezielt "genau 2 Takte zurück" betrachten, um Motive
zu wiederholen), Modus/Stimmung/Taktposition als Zusatz-Eingaben.
Nutzt Daten und Hilfsfunktionen aus train.py. Aufruf (im venv mit jax):
    /tmp/m21env/bin/python train_tf.py [Schritte] [synth je Zelle] [Wiederholung echter singbarer Melodien]
"""
import base64
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train as T  # noqa: E402

V, BOS = T.V, T.PAD
d, HH, NL, FF, L, MAXLAG = 128, 4, 4, 512, 192, 160
DH = d // HH
DROP = 0.2


# ------------------------------------------------------------------- Modell
def init(key):
    ks = iter(jax.random.split(key, 128))
    nrm = lambda *s: jax.random.normal(next(ks), s) * 0.02
    z, o = lambda *s: jnp.zeros(s), lambda *s: jnp.ones(s)
    P = {"E": nrm(V + 1, d), "Em": nrm(len(T.MODES), d), "Eo": nrm(len(T.MOODS), d), "Ep": nrm(8, d), "Eb": nrm(8, d),
         "lnf_g": o(d), "lnf_b": z(d), "bout": z(V), "layers": []}
    for _ in range(NL):
        P["layers"].append(dict(
            ln1_g=o(d), ln1_b=z(d), Wq=nrm(d, d), Wk=nrm(d, d), Wv=nrm(d, d), Wo=nrm(d, d) / 2,
            lag=z(HH, MAXLAG + 1), ln2_g=o(d), ln2_b=z(d), W1=nrm(d, FF), b1=z(FF), W2=nrm(FF, d) / 2, b2=z(d)))
    return P


def ln(x, g, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + 1e-5) * g + b


def gelu(x):
    return 0.5 * x * (1 + jnp.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def drop(x, key, train):
    if not train:
        return x
    return jnp.where(jax.random.uniform(key, x.shape) > DROP, x / (1 - DROP), 0.0)


def forward(P, tin, pos, bar8, mode, mood, qt, kt, train=False, key=None):
    B, Lw = tin.shape
    x = P["E"][tin] + P["Ep"][pos] + P["Eb"][bar8] + (P["Em"][mode] + P["Eo"][mood])[:, None]
    lag = jnp.clip(qt[:, :, None] - kt[:, None, :], 0, MAXLAG)               # (B, L, L) in Achteln
    causal = jnp.tril(jnp.ones((Lw, Lw), bool))
    keys = jax.random.split(key, 2 * NL + 1) if train else [None] * (2 * NL + 1)
    for li, l in enumerate(P["layers"]):
        h = ln(x, l["ln1_g"], l["ln1_b"])
        q = (h @ l["Wq"]).reshape(B, Lw, HH, DH).transpose(0, 2, 1, 3)
        k = (h @ l["Wk"]).reshape(B, Lw, HH, DH).transpose(0, 2, 1, 3)
        v = (h @ l["Wv"]).reshape(B, Lw, HH, DH).transpose(0, 2, 1, 3)
        sc = q @ k.transpose(0, 1, 3, 2) / np.sqrt(DH) + l["lag"][:, lag].transpose(1, 0, 2, 3)
        sc = jnp.where(causal, sc, -1e9)
        a = jax.nn.softmax(sc, -1) @ v
        x = x + drop(a.transpose(0, 2, 1, 3).reshape(B, Lw, d) @ l["Wo"], keys[2 * li], train)
        h = ln(x, l["ln2_g"], l["ln2_b"])
        x = x + drop(gelu(h @ l["W1"] + l["b1"]) @ l["W2"] + l["b2"], keys[2 * li + 1], train)
    return ln(x, P["lnf_g"], P["lnf_b"]) @ P["E"][:V].T + P["bout"]


def loss_fn(P, batch, key):
    tin, pos, bar8, mode, mood, qt, kt, tgt = batch
    lg = forward(P, tin, pos, bar8, mode, mood, qt, kt, True, key)
    lp = jax.nn.log_softmax(lg, -1)
    ok = tgt >= 0
    nll = -jnp.take_along_axis(lp, jnp.clip(tgt, 0)[..., None], -1)[..., 0]
    return (nll * ok).sum() / ok.sum()


@jax.jit
def eval_fn(P, batch):
    tin, pos, bar8, mode, mood, qt, kt, tgt = batch
    lg = forward(P, tin, pos, bar8, mode, mood, qt, kt)
    lp = jax.nn.log_softmax(lg, -1)
    ok = tgt >= 0
    nll = -jnp.take_along_axis(lp, jnp.clip(tgt, 0)[..., None], -1)[..., 0]
    acc = (lg.argmax(-1) == tgt) & ok
    return (nll * ok).sum(), acc.sum(), ok.sum()


# ------------------------------------------------------------------- Daten
def prep(toks, mi, oi):
    toks = np.array(toks, np.int32)
    dur = np.array([T.untok(int(t))[1] for t in toks])
    st = np.concatenate([[0], np.cumsum(dur)])          # st[n] = Ende
    return dict(toks=toks, st=st, mode=mi, mood=oi, n=len(toks))


def window(tu, i0):
    n, toks, st = tu["n"], tu["toks"], tu["st"]
    idx = i0 + np.arange(L)
    prev = idx - 1
    valid = idx < n
    tin = np.where(prev >= 0, toks[np.clip(prev, 0, n - 1)], BOS)
    tin = np.where(idx <= n, tin, BOS)
    tgt = np.where(valid, toks[np.clip(idx, 0, n - 1)], -1)
    qt = st[np.clip(idx, 0, n)]
    kt = np.where(prev >= 0, st[np.clip(prev, 0, n)], -8)
    return tin, (qt % 8), ((qt // 8) % 8), qt, kt, tgt


def batch_of(items):
    cols = list(zip(*[window(tu, i0) for tu, i0 in items]))
    tin, pos, bar8, qt, kt, tgt = [np.stack(c) for c in cols]
    mode = np.array([tu["mode"] for tu, _ in items])
    mood = np.array([tu["mood"] for tu, _ in items])
    return tuple(jnp.asarray(a) for a in (tin, pos, bar8, mode, mood, qt, kt, tgt))


def sampler(tunes, weights, rng, B):
    p = np.array([w * t["n"] for t, w in zip(tunes, weights)], float)
    p /= p.sum()
    starts = [np.where(t["st"][:-1] % 8 == 0)[0] for t in tunes]
    while True:
        ids = rng.choice(len(tunes), B, p=p)
        items = []
        for i in ids:
            s = starts[i]
            s = s[s <= max(tunes[i]["n"] - 32, 0)] if len(s) else np.array([0])
            items.append((tunes[i], int(rng.choice(s)) if len(s) else 0))
        yield batch_of(items)


# ------------------------------------------------------------ Erzeugen / Test
def gen_logits(P, toks, st_end, mode, mood):
    """Logits für das nächste Token nach `toks` (Fenster der letzten L Eingaben)."""
    n = len(toks)
    tu = prep(toks, mode, mood)
    tu["toks"] = np.array(list(toks) + [0], np.int32)          # Platzhalter für Slot n
    tu["n"] = n + 1
    dur = [T.untok(t)[1] for t in toks]
    tu["st"] = np.concatenate([[0], np.cumsum(dur), [0]])[: n + 2]
    i0 = max(0, n + 1 - L)
    b = batch_of([(tu, i0)])
    lg = fwd_jit(P, b[0], b[1], b[2], b[3], b[4], b[5], b[6])
    return np.array(lg[0, n - i0])


fwd_jit = jax.jit(lambda P, tin, pos, bar8, mode, mood, qt, kt: forward(P, tin, pos, bar8, mode, mood, qt, kt))


def generate(P, mode, mood, seed, bars, rng, temp=0.6, topk=8):
    toks = list(seed)
    cum = sum(T.untok(t)[1] for t in toks)
    total = bars * 8
    while cum < total:
        lg = gen_logits(P, toks, cum, mode, mood) / temp
        room = min(8 - cum % 8, total - cum)
        for t in range(V):
            p_, d_ = T.untok(t)
            if d_ > room or (cum + d_ == total and (p_ - 60) % 12 != 0):
                lg[t] = -1e9
        lg[lg < np.sort(lg)[-topk]] = -1e9
        pr = np.exp(lg - lg.max())
        pr /= pr.sum()
        t = int(rng.choice(V, p=pr))
        toks.append(t)
        cum += T.untok(t)[1]
    return toks


def export(P, seeds, path):
    out = {"d": d, "H": HH, "NL": NL, "FF": FF, "V": V, "PAD": BOS, "LOW": T.LOW, "DURS": T.DURS, "L": L,
           "MAXLAG": MAXLAG, "modes": T.MODE_NAMES, "moods": T.MOOD_NAMES, "seeds": seeds}
    enc = lambda a: base64.b64encode(np.asarray(a, "<f4").tobytes()).decode()
    for k in ("E", "Em", "Eo", "Ep", "Eb", "lnf_g", "lnf_b", "bout"):
        out[k] = enc(P[k])
    for i, l in enumerate(P["layers"]):
        for k, v in l.items():
            out[f"l{i}_{k}"] = enc(v)
    with open(path, "w") as fh:
        json.dump(out, fh, separators=(",", ":"))


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
    synth = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    rep = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    B = 24
    n_eval = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    t0 = time.time()
    # gleiche Aufteilung wie beim einfachen Netz (gleiche Testmelodien -> fairer Vergleich)
    T.rng = np.random.default_rng(11)
    rt, rl, rs = T.load_real()
    order = T.rng.permutation(len(rt))
    nva = max(60, len(rt) // 10)
    va_i, tr_i = order[:nva], order[nva:]
    LIVELY = T.MOOD_NAMES.index("lebhaft")
    tunes, weights = [], []
    for i in tr_i:
        tunes.append(prep(rt[i], *rl[i]))
        weights.append(1.0 if rl[i][1] == LIVELY else float(rep))
    for mi, mode in enumerate(T.MODE_NAMES):
        for oi, mood in enumerate(T.MOOD_NAMES):
            for _ in range(synth):
                tunes.append(prep(T.make_tune(mode, mood), mi, oi))
                weights.append(1.0)
    val = [prep(rt[i], *rl[i]) for i in va_i]
    vb = batch_of([(tu, 0) for tu in val])
    print(f"Echte Melodien: {len(rt)} ({len(tr_i)} Training, {nva} Test); Trainingsmelodien gesamt: {len(tunes)}", flush=True)

    # Vergleichswert: das einfache Netz auf denselben Testmelodien (erste L Töne)
    Pm = dict(np.load(os.path.join(HERE, "build", "weights.npz")))
    vt = [rt[i][:L] for i in va_i]
    tr_m = T.build(vt, [rl[i] for i in va_i])
    mlp_loss, mlp_acc = T.loss_acc(Pm, tr_m)
    print(f"Vergleich einfaches Netz (alter Stand) auf denselben Testmelodien: loss {mlp_loss:.3f}, Trefferquote {mlp_acc:.3f}", flush=True)

    key = jax.random.PRNGKey(0)
    P = init(key)
    n_par = sum(x.size for x in jax.tree_util.tree_leaves(P))
    print(f"Transformer: {n_par} Parameter ({n_par * 4 / 1e6:.1f} MB)", flush=True)
    m = jax.tree_util.tree_map(jnp.zeros_like, P)
    v = jax.tree_util.tree_map(jnp.zeros_like, P)
    LR, WD = 1e-3, 0.05

    @jax.jit
    def step(P, m, v, batch, key, s, lr):
        l, g = jax.value_and_grad(loss_fn)(P, batch, key)
        b1, b2 = 0.9, 0.98
        m = jax.tree_util.tree_map(lambda a, b: b1 * a + (1 - b1) * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: b2 * a + (1 - b2) * b * b, v, g)
        P = jax.tree_util.tree_map(
            lambda p, a, b: p - lr * ((a / (1 - b1 ** s)) / (jnp.sqrt(b / (1 - b2 ** s)) + 1e-8) + WD * p * (p.ndim >= 2)),
            P, m, v)
        return P, m, v, l

    rng = np.random.default_rng(5)
    it = sampler(tunes, weights, rng, B)
    best = (1e9, None)
    for s in range(1, steps + 1):
        lr = LR * min(1, s / 300) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * s / steps)))
        key, sub = jax.random.split(key)
        P, m, v, l = step(P, m, v, next(it), sub, jnp.float32(s), jnp.float32(lr))
        if s % 500 == 0 or s == steps:
            nll, acc, nn = eval_fn(P, vb)
            vl = float(nll / nn)
            if vl < best[0]:
                best = (vl, jax.tree_util.tree_map(lambda a: np.array(a), P))
            print(f"Schritt {s:5d}  train {float(l):.3f}  val-loss {vl:.3f}  val-acc {float(acc / nn):.3f}  bester {best[0]:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    P = jax.tree_util.tree_map(jnp.asarray, best[1])
    print(f"\nEndergebnis Transformer: loss {best[0]:.3f} (einfaches Netz: {mlp_loss:.3f})", flush=True)

    seeds = json.load(open(os.path.join(HERE, "build", "weights.json")))["seeds"]
    import critic as C
    vocab = {k for k, c in C.bar_patterns(rt).items() if c >= 5}
    grng = np.random.default_rng(3)
    print("\nErzeugte Melodien (Kreativität 0.6): Prüfnote, Noten/Takt, Sprünge>2, Schluss; einfaches Netz zum Vergleich")
    Pn = {k: (np.array(v_) if not isinstance(v_, list) else v_) for k, v_ in Pm.items()}
    for oi, mood in enumerate(T.MOOD_NAMES):
        sc, npb, lp, ton = [], [], [], 0
        sm = []
        for mi in (0, 1):
            for i in range(n_eval):
                sd = seeds[T.MODE_NAMES[mi]][mood][i % len(seeds[T.MODE_NAMES[mi]][mood])]
                g = generate(P, mi, oi, sd, 16, grng)
                sc.append(C.score(g, vocab)[0])
                ps = [T.untok(k)[0] for k in g]
                npb.append(len(g) / 16)
                lp.append(np.mean([abs(a - b) > 2 for a, b in zip(ps, ps[1:])]))
                ton += (ps[-1] - 60) % 12 == 0
                g2 = T.generate(Pn, mi, oi, sd, 16, 0.6, 8)
                sm.append(C.score(g2, vocab)[0])
        print(f"  {mood:9s} Transformer: Prüfnote {np.mean(sc):.2f}, Noten/Takt {np.mean(npb):.1f}, Sprünge {np.mean(lp):.0%}, Schluss auf Grundton {ton}/{2 * n_eval}  |  einfaches Netz: Prüfnote {np.mean(sm):.2f}", flush=True)

    os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
    export(P, seeds, os.path.join(HERE, "build", "weights_tf.json"))
    np.savez(os.path.join(HERE, "build", "weights_tf.npz"), **{k: np.array(v) for k, v in {
        **{k: P[k] for k in ("E", "Em", "Eo", "Ep", "Eb", "lnf_g", "lnf_b", "bout")},
        **{f"l{i}_{k}": v for i, l in enumerate(P["layers"]) for k, v in l.items()}}.items()})
    print(f"\nFertig in {time.time() - t0:.0f}s, {n_par} Parameter")


if __name__ == "__main__":
    main()
