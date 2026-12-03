#!/usr/bin/env python3
"""Zieht echte, gemeinfreie Melodien aus dem music21-Korpus (Volkstänze, Volkslieder, Bach-Choräle)
und schreibt sie als Liste von (Tonhöhe, Dauer in Achteln) nach data/real_tunes.json.

Benötigt music21 (nur hier, nicht fürs Training):  python3 -m venv /tmp/m21env && /tmp/m21env/bin/pip install music21
Aufruf: /tmp/m21env/bin/python extract.py
"""
import json
import os
import signal
import sys
import time

from music21 import converter, corpus, meter

HERE = os.path.dirname(os.path.abspath(__file__))
DURS_ALL = [8, 6, 4, 3, 2, 1]
MODES = {
    "dur": [0, 2, 4, 5, 7, 9, 11], "moll": [0, 2, 3, 5, 7, 8, 10], "dorisch": [0, 2, 3, 5, 7, 9, 10],
    "mixolydisch": [0, 2, 4, 5, 7, 9, 10], "lydisch": [0, 2, 4, 6, 7, 9, 11],
}
OK_METERS = {"4/4", "2/4", "2/2"}


def split_dur(d):
    out = []
    for x in DURS_ALL:
        while d >= x:
            out.append(x)
            d -= x
    return out


def melody_events(part):
    """Liste (start, ende, midi) in Achteln; Bindebögen werden verlängert, Pausen später aufgefüllt."""
    ev = []
    for n in part.flatten().notes:
        if n.isChord:
            midi = max(p.midi for p in n.pitches)
        else:
            midi = n.pitch.midi
        s = round(float(n.offset) * 2)
        e = round(float(n.offset + n.quarterLength) * 2)
        tie = n.tie.type if n.tie is not None else None
        if tie in ("stop", "continue") and ev and ev[-1][2] == midi:
            ev[-1][1] = max(ev[-1][1], e)
            continue
        if e > s:
            ev.append([s, e, midi])
    ev.sort(key=lambda x: (x[0], -x[2]))
    # gleichzeitige Noten: nur die oberste behalten
    out = []
    for x in ev:
        if out and out[-1][0] == x[0]:
            continue
        out.append(x)
    return out


def tile(ev, start):
    """Zeit lückenlos mit Noten füllen, ab Taktbeginn `start`, nur ganze Takte, Noten an Taktgrenzen teilen."""
    ev = [[s - start, e - start, m] for s, e, m in ev if e - start > 0]
    ev = [[max(s, 0), e, m] for s, e, m in ev]
    for i in range(len(ev) - 1):
        ev[i][1] = ev[i + 1][0]                   # Pausen/Überlappung: bis zur nächsten Note
    ev = [x for x in ev if x[1] > x[0]]
    if not ev:
        return []
    raw = ev[-1][1]
    if raw % 8 and 8 - raw % 8 <= 4:        # Auftakt-Stücke: letzter Takt ist verkürzt -> Schlusston verlängern
        ev[-1][1] = raw + 8 - raw % 8
        raw = ev[-1][1]
    total = (raw // 8) * 8
    notes = []
    for s, e, m in ev:
        e = min(e, total)
        while s < e:
            b = (s // 8 + 1) * 8
            seg = min(e, b) - s
            for d in split_dur(seg):
                notes.append((m, d))
            s += seg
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


def process(score, src, thr=0.97):
    parts = score.parts if hasattr(score, "parts") and len(score.parts) else [score]
    part = parts[0]
    tss = list(part.recurse().getElementsByClass(meter.TimeSignature))
    if not tss or {t.ratioString for t in tss} - OK_METERS:
        return None, "meter"
    ts = tss[0]
    bar = ts.barDuration.quarterLength
    ms = list(part.getElementsByClass("Measure"))
    start = 0
    if ms and ms[0].duration.quarterLength < bar - 0.01:
        start = round((ms[0].offset + ms[0].duration.quarterLength) * 2)
    ev = melody_events(part)
    notes = tile(ev, start)
    if sum(d for _, d in notes) < 64:
        return None, "kurz"
    mode, frac, last = detect_mode(notes)
    if frac < thr:
        return None, "tonleiter"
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
        return None, "tonraum"
    return dict(src=src, mode=mode, notes=notes), None


def main():
    t0 = time.time()
    bach_only = len(sys.argv) > 1 and sys.argv[1] == "bach"
    paths = [str(p) for p in corpus.getCorePaths()]
    sel = [p for p in paths if any(k in p for k in ("ryansMammoth", "oneills1850", "essenFolksong", "airdsAirs"))]
    from music21.corpus import chorales
    out, fail = [], {}
    items = [] if bach_only else [(p, p.split("/corpus/")[1].split("/")[0]) for p in sel]
    if bach_only:
        out = [t for t in json.load(open(os.path.join(HERE, "data", "real_tunes.json"))) if t["src"] != "bach"]
    def _timeout(*_):
        raise TimeoutError()
    signal.signal(signal.SIGALRM, _timeout)
    for i, (p, src) in enumerate(items):
        signal.alarm(10)
        try:
            sc = converter.parse(p)
            try:
                sc = sc.expandRepeats()
            except Exception:
                pass
            r, why = process(sc, src)
        except BaseException as ex:
            r, why = None, "zeit" if isinstance(ex, TimeoutError) else "fehler"
            if why == "zeit":
                print("Zeitlimit:", p.split('/')[-1], flush=True)
        signal.alarm(0)
        if r:
            out.append(r)
        else:
            fail[why] = fail.get(why, 0) + 1
        if i % 50 == 0:
            print(f"{i}/{len(items)}  ok={len(out)}  ({time.time() - t0:.0f}s)", flush=True)
    n_bach = 0
    for sc in chorales.Iterator():
        signal.alarm(10)
        try:
            r, why = process(sc, "bach", 0.90)
        except BaseException:
            r, why = None, "fehler"
        signal.alarm(0)
        if r:
            out.append(r)
            n_bach += 1
        else:
            fail["bach-" + why] = fail.get("bach-" + why, 0) + 1
    print("Bach-Choräle:", n_bach)
    print("verworfen:", fail)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    with open(os.path.join(HERE, "data", "real_tunes.json"), "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    import collections
    print("Melodien:", len(out), "| Töne:", sum(len(t["notes"]) for t in out))
    print("Quellen:", collections.Counter(t["src"] for t in out))
    print("Modi:", collections.Counter(t["mode"] for t in out))
    print(f"Fertig in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
