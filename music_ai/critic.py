"""Regelbasierter Prüfer für Melodien: misst typische Fehler, gibt eine Note (1 = fehlerfrei)."""
import collections
import numpy as np
import train as T


def bar_patterns(tunes):
    c = collections.Counter()
    for t in tunes:
        cur, cum = [], 0
        for k in t:
            d = T.untok(k)[1]
            cur.append(d)
            cum += d
            if cum % 8 == 0:
                c[",".join(map(str, cur))] += 1
                cur = []
    return c


def score(t, vocab):
    ps = [T.untok(k)[0] for k in t]
    ds = [T.untok(k)[1] for k in t]
    iv = np.diff(ps)
    big = np.abs(iv) > 5
    unrec = sum(1 for i in range(len(iv) - 1) if big[i] and not (iv[i] * iv[i + 1] < 0 and abs(iv[i + 1]) <= 4)) / max(1, big.sum())
    huge = (np.abs(iv) > 9).mean()
    rng = max(ps) - min(ps)
    run = best = 1
    for a, b in zip(ps, ps[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    zig = zbest = 0
    for a, b in zip(iv, iv[1:]):
        zig = zig + 1 if a * b < 0 else 0
        zbest = max(zbest, zig)
    end_ok = abs(ps[-1] - ps[-2]) <= 2 and (ps[-1] - 60) % 12 == 0
    var = len({p % 12 for p in ps})
    tl = T.timeline(t)
    cum, m, n = 0, 0, 0
    for k, d in zip(t, ds):
        if cum >= 16:
            n += 1
            m += T.untok(int(tl[cum - 16]))[0] == T.untok(k)[0]
        cum += d
    rep = m / max(n, 1)
    bars, cur, cum = 0, [], 0
    okb = 0
    for d in ds:
        cur.append(d); cum += d
        if cum % 8 == 0:
            bars += 1
            okb += ",".join(map(str, cur)) in vocab
            cur = []
    rhy = okb / max(bars, 1)
    pen = dict(
        sprung=0.25 * unrec, riesig=3 * huge, umfang=0.05 * max(0, rng - 14), wiederholt=0.1 * max(0, best - 3),
        zickzack=0.05 * max(0, zbest - 6), rhythmus=0.3 * (1 - rhy), schluss=0.0 if end_ok else 0.2,
        vielfalt=0.1 if var < 5 else 0.0, motiv=0.15 * max(0, 0.2 - rep) / 0.2)
    return 1 - sum(pen.values()), pen
