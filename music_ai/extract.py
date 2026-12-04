#!/usr/bin/env python3
"""Zieht echte, gemeinfreie Melodien aus dem music21-Korpus nach data/real_tunes.json.

Quellen: Volks- und Tanzmelodien (Ryan's Mammoth, O'Neill's, Essen, Aird's Airs, auch Sammelbände mit
vielen Liedern pro Datei), Bach-Choräle, Renaissance (Palestrina, Monteverdi, Josquin, Trecento).
Jede Melodie: oberste Stimme, auf Achtel quantisiert, Takte zu 8 Achteln (4/4, 2/4, 2/2; 4/2 wird
halbiert) oder zu 6 Achteln (3/4 und 6/8; Feld "meter"), lange Pausen trennen Phrasen, lange Stücke werden in 16-Takte-Abschnitte geteilt,
Grundton = Schlusston, auf C transponiert.

Benötigt music21:  python3 -m venv /tmp/m21env && /tmp/m21env/bin/pip install music21
Aufruf: /tmp/m21env/bin/python extract.py
"""
import collections
import json
import os
import signal
import sys
import time

from music21 import converter, corpus, meter, stream

HERE = os.path.dirname(os.path.abspath(__file__))
DURS_ALL = [8, 6, 4, 3, 2, 1]
MODES = {
    "dur": [0, 2, 4, 5, 7, 9, 11], "moll": [0, 2, 3, 5, 7, 8, 10], "dorisch": [0, 2, 3, 5, 7, 9, 10],
    "mixolydisch": [0, 2, 4, 5, 7, 9, 10], "lydisch": [0, 2, 4, 6, 7, 9, 11],
}
SOURCES = ("ryansMammoth", "oneills1850", "essenFolksong", "airdsAirs", "palestrina", "monteverdi", "josquin",
           "trecento", "ciconia", "johnson_j_r", "schumann_robert", "schumann_clara", "nottingham-dataset", "miscFolk")
THR = {"bach": 0.90, "palestrina": 0.95, "monteverdi": 0.95, "josquin": 0.95, "trecento": 0.95}


def split_dur(d):
    out = []
    for x in DURS_ALL:
        while d >= x:
            out.append(x)
            d -= x
    return out


def bar_scale(part):
    """(Takt in Vierteln, Faktor Viertel -> Achtel, Taktlänge in Achteln, Taktart 0=4/4 1=3/4 2=6/8) oder None."""
    tss = list(part.recurse().getElementsByClass(meter.TimeSignature))
    bars = {round(float(t.barDuration.quarterLength), 3) for t in tss}
    if len(bars) != 1:
        return None
    bar = bars.pop()
    if bar == 8.0:
        return bar, 1, 8, 0    # 4/2: halbe Notenwerte, Takt = 8 Achtel
    if bar in (4.0, 2.0):
        return bar, 2, 8, 0
    if bar == 3.0:             # 3/4 oder 6/8: 6 Achtel pro Takt
        den = {t.denominator for t in tss}
        return bar, 2, 6, (2 if den == {8} else 1)
    return None


def melody_events(part, k):
    ev = []
    for n in part.flatten().notes:
        midi = max(p.midi for p in n.pitches) if n.isChord else n.pitch.midi
        s = round(float(n.offset) * k)
        e = round(float(n.offset + n.quarterLength) * k)
        tie = n.tie.type if n.tie is not None else None
        if tie in ("stop", "continue") and ev and ev[-1][2] == midi:
            ev[-1][1] = max(ev[-1][1], e)
            continue
        if e > s:
            ev.append([s, e, midi])
    ev.sort(key=lambda x: (x[0], -x[2]))
    out = []
    for x in ev:
        if out and out[-1][0] == x[0]:
            continue
        out.append(x)
    return out


def tile(ev, start, BL=8):
    """Zeit lückenlos mit Noten füllen ab Taktbeginn `start`; nur ganze Takte (Noten bleiben über Taktgrenzen ganz)."""
    ev = [[s - start, e - start, m] for s, e, m in ev if e - start > 0]
    ev = [[max(s, 0), e, m] for s, e, m in ev]
    for i in range(len(ev) - 1):
        ev[i][1] = ev[i + 1][0]
    ev = [x for x in ev if x[1] > x[0]]
    if not ev:
        return []
    raw = ev[-1][1]
    if raw % BL and BL - raw % BL <= BL // 2:        # verkürzter letzter Takt (Auftakt-Stücke): Schlusston verlängern
        ev[-1][1] = raw + BL - raw % BL
        raw = ev[-1][1]
    total = (raw // BL) * BL
    notes = []
    for s, e, m in ev:
        e = min(e, total)
        if e > s:                                # Noten dürfen über Taktgrenzen reichen (Synkopen, Haltebögen)
            for d in split_dur(e - s):
                notes.append((m, d))
    return notes


def detect_mode(notes):
    last = notes[-1][0] % 12
    best = None
    for name, iv in MODES.items():
        sc = {(last + i) % 12 for i in iv}
        w = sum(d for m, d in notes if m % 12 in sc) / sum(d for _, d in notes)
        if best is None or w > best[0] + 1e-9:
            best = (w, name)
    return best[1], best[0], last


def finish(notes, src, thr, BL=8, meter_id=0):
    if sum(d for _, d in notes) < 8 * BL:
        return None
    mode, frac, last = detect_mode(notes)
    if frac < thr:
        return None
    shift = -last if last <= 6 else 12 - last
    notes = [(m + shift, d) for m, d in notes]
    ps = sorted(m for m, _ in notes)
    med = ps[len(ps) // 2]
    while med > 72:
        notes = [(m - 12, d) for m, d in notes]
        med -= 12
    while med < 57:
        notes = [(m + 12, d) for m, d in notes]
        med += 12
    if min(m for m, _ in notes) < 48 or max(m for m, _ in notes) > 84:
        return None
    return dict(src=src, mode=mode, notes=notes, bl=BL, meter=meter_id)


def process(score, src, fname=''):
    """-> Liste von Melodien (leer, wenn nichts passt)."""
    parts = list(score.parts) if hasattr(score, "parts") and len(score.parts) else [score]
    if len(parts) > 1:
        def mean_pitch(p):
            ps = [max(x.midi for x in n.pitches) for n in p.flatten().notes]
            return sum(ps) / len(ps) if ps else 0
        part = max(parts, key=mean_pitch)           # oberste Stimme
    else:
        part = parts[0]
    bs = bar_scale(part)
    if not bs:
        return [], "meter"
    bar, k, BL, meter_id = bs
    ms = list(part.getElementsByClass("Measure"))
    start = 0
    if ms and ms[0].duration.quarterLength < bar - 0.01:
        start = round((ms[0].offset + ms[0].duration.quarterLength) * k)
    ev = melody_events(part, k)
    if not ev:
        return [], "leer"
    segs, cur = [], [ev[0]]
    for a, b in zip(ev, ev[1:]):
        if b[0] - a[1] > 8:                      # lange Pause trennt Phrasen
            segs.append(cur)
            cur = []
        cur.append(b)
    segs.append(cur)
    out, why = [], "kurz"
    thr = THR.get(src, 0.97)
    for seg in segs:
        g0 = max(start, start + ((seg[0][0] - start) // BL) * BL)
        if seg[0][0] > g0:                       # Pause am Phrasenanfang: erste Note bis zum Taktbeginn verlängern
            seg[0] = [g0, seg[0][1], seg[0][2]]
        notes = tile(seg, g0, BL)
        total = sum(d for _, d in notes) // BL
        chunks = [notes]
        if total > 24:                           # lange Stücke in 16-Takte-Abschnitte teilen
            chunks, c, cum = [], [], 0
            for m, d in notes:
                c.append((m, d))
                cum += d
                if cum >= 16 * BL and cum % BL == 0:
                    chunks.append(c)
                    c, cum = [], 0
            if c and sum(d for _, d in c) >= 8 * BL:
                chunks.append(c)
        for ch in chunks:
            r = finish(ch, src, thr, BL, meter_id)
            if r:
                r['file'] = fname
                out.append(r)
            else:
                why = "tonleiter"
    return out, (None if out else why)


def src_of(p):
    return p.split("/corpus/")[1].split("/")[0]


def main():
    t0 = time.time()
    paths = [str(p) for p in corpus.getCorePaths()]
    items = [(p, src_of(p)) for p in paths if src_of(p) in SOURCES and p.rsplit(".", 1)[-1] in ("abc", "krn", "mxl", "xml", "musicxml")]
    print(f"{len(items)} Dateien aus {len(set(s for _, s in items))} Quellen", flush=True)
    out, fail = [], collections.Counter()

    def _timeout(*_):
        raise TimeoutError()
    signal.signal(signal.SIGALRM, _timeout)
    for i, (p, src) in enumerate(items):
        signal.alarm(60)
        try:
            sc = converter.parse(p)
            scores = list(sc.scores) if isinstance(sc, stream.Opus) else [sc]
            for s_ in scores:
                try:
                    s_ = s_.expandRepeats()
                except Exception:
                    pass
                r, why = process(s_, src, os.path.basename(p))
                out += r
                if not r:
                    fail[why] += 1
        except BaseException as ex:
            fail["zeit" if isinstance(ex, TimeoutError) else "fehler"] += 1
        signal.alarm(0)
        if i % 50 == 0:
            print(f"{i}/{len(items)}  Melodien={len(out)}  ({time.time() - t0:.0f}s)", flush=True)
    from music21.corpus import chorales
    nb = 0
    for sc in chorales.Iterator():
        signal.alarm(30)
        try:
            r, why = process(sc, "bach")
            out += r
            nb += len(r)
        except BaseException:
            fail["bach-fehler"] += 1
        signal.alarm(0)
    print("Bach-Choräle:", nb)
    print("verworfen:", dict(fail))
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    with open(os.path.join(HERE, "data", "real_tunes.json"), "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print("Melodien:", len(out), "| Töne:", sum(len(t["notes"]) for t in out))
    print("Quellen:", dict(collections.Counter(t["src"] for t in out)))
    print("Modi:", dict(collections.Counter(t["mode"] for t in out)))
    print("Taktarten (0=4/4, 1=3/4, 2=6/8):", dict(collections.Counter(t["meter"] for t in out)))
    print(f"Fertig in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
