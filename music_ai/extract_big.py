#!/usr/bin/env python3
"""Zieht einstimmige Melodien aus MIDI-Sammlungen nach real_tunes_big.json (gleiches Format wie data/real_tunes.json).

Läuft auf dem eigenen PC, braucht nur:  pip install mido
Windows-Beispiel (Ordner anpassen, alles in EINER Zeile oder mit ^ am Zeilenende):

  python extract_big.py --root C:\\Meine_Apps\\Quen\\Trainingsdaten --out real_tunes_big.json

Ohne weitere Angaben sucht das Skript im Root-Ordner nach diesen Unterordnern (siehe SOURCES unten):
irishman, pop909, weimarjazz, nottingham, vgmidi, groove2groove. Fehlt einer, wird er übersprungen.
Mit --only irishman,pop909 lassen sich einzelne Sammlungen wählen, mit --test 200 pro Sammlung nur 200 Dateien probieren.
Pro Sammlung gibt es ein Limit (cap), damit die Daten ausgewogen bleiben. Die Ausgabe ist klein (einige MB).
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

import mido

DURS_ALL = [8, 6, 4, 3, 2, 1]
MODES = {
    "dur": [0, 2, 4, 5, 7, 9, 11], "moll": [0, 2, 3, 5, 7, 8, 10], "dorisch": [0, 2, 3, 5, 7, 9, 10],
    "mixolydisch": [0, 2, 4, 5, 7, 9, 10], "lydisch": [0, 2, 4, 6, 7, 9, 11],
}
# name: (Unterordner im Root, Strategie, Tonleiter-Schwelle, Limit Melodien, Ordnername muss enthalten / darf nicht enthalten)
#  Strategie "melody" = Spur mit Namen MELODY (POP909), "mono" = einstimmige Spur, "top" = höchste Stimme einer Spur
SOURCES = {
    "irishman":    dict(dir="irishman",    how="mono", thr=0.97, cap=40000),
    "nottingham":  dict(dir="nottingham",  how="mono", thr=0.97, cap=2000),
    "weimarjazz":  dict(dir="weimarjazz",  how="mono", thr=0.90, cap=3000),
    "pop909":      dict(dir="pop909",      how="melody", thr=0.93, cap=3000),
    "vgmidi":      dict(dir="vgmidi",      how="top", thr=0.93, cap=3000),
    "groove2groove": dict(dir="groove2groove", how="mono", thr=0.95, cap=0),   # cap 0 = aus (Begleitungen, keine Melodien)
}


def split_dur(d):
    out = []
    for x in DURS_ALL:
        while d >= x:
            out.append(x)
            d -= x
    return out


def tile(ev, start, BL=8):
    ev = [[s - start, e - start, m] for s, e, m in ev if e - start > 0]
    ev = [[max(s, 0), e, m] for s, e, m in ev]
    for i in range(len(ev) - 1):
        ev[i][1] = ev[i + 1][0]
    ev = [x for x in ev if x[1] > x[0]]
    if not ev:
        return []
    raw = ev[-1][1]
    if raw % BL and BL - raw % BL <= BL // 2:
        ev[-1][1] = raw + BL - raw % BL
        raw = ev[-1][1]
    total = (raw // BL) * BL
    notes = []
    for s, e, m in ev:
        e = min(e, total)
        if e > s:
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


def finish(notes, src, thr, BL, meter_id):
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
    return dict(src=src, mode=mode, notes=[list(n) for n in notes], bl=BL, meter=meter_id)


def read_midi(path):
    """-> (Takt-ID/BL, tracks) ; tracks = Liste (Name, [(start,end,pitch)] in Achteln*1, Kanal-9-Spuren fehlen)."""
    mid = mido.MidiFile(path)
    tpb = mid.ticks_per_beat
    ts = None
    tss = set()
    tracks = []
    for tr in mid.tracks:
        t = 0
        name = ""
        on = {}
        notes = []
        for msg in tr:
            t += msg.time
            if msg.type == "track_name":
                name = msg.name
            elif msg.type == "time_signature":
                tss.add((msg.numerator, msg.denominator))
            elif msg.type == "note_on" and msg.velocity > 0 and msg.channel != 9:
                on.setdefault((msg.channel, msg.note), t)
            elif msg.type in ("note_off", "note_on") and msg.channel != 9:
                k = (msg.channel, msg.note)
                if k in on:
                    notes.append((on.pop(k), t, msg.note))
        if notes:
            tracks.append((name, notes))
    if len(tss) > 1:
        return None
    ts = tss.pop() if tss else (4, 4)
    # Achtel = tpb/2 Ticks (tpb = Viertel)
    e = tpb / 2.0
    cfg = {(4, 4): (8, 0), (2, 4): (8, 0), (2, 2): (8, 0), (3, 4): (6, 1), (6, 8): (6, 2)}.get(ts)
    if cfg is None:
        return None
    tracks = [(n, [(round(s / e), round(en / e), p) for s, en, p in ns]) for n, ns in tracks]
    return cfg, tracks


def overlap_frac(notes):
    ns = sorted(notes)
    bad = sum(1 for a, b in zip(ns, ns[1:]) if b[0] < a[1] - 1 and b[0] > a[0])
    return bad / max(1, len(ns))


def pick_track(tracks, how):
    cand = [(n, ns) for n, ns in tracks if len(ns) >= 30]
    if not cand:
        return None
    if how == "melody":
        m = [(n, ns) for n, ns in cand if n.strip().upper() == "MELODY"]
        return m[0][1] if m else None
    if how == "mono":
        cand = [(n, ns) for n, ns in cand if overlap_frac(ns) < 0.1]
        if not cand:
            return None
    # höchste mittlere Tonhöhe
    return max(cand, key=lambda x: sum(p for _, _, p in x[1]) / len(x[1]))[1]


def melodies_from(path, how, thr, src, rel):
    r = read_midi(path)
    if not r:
        return [], "takt"
    (BL, meter_id), tracks = r
    notes = pick_track(tracks, how)
    if not notes:
        return [], "spur"
    ev = sorted(([s, e, p] for s, e, p in notes if e > s), key=lambda x: (x[0], -x[2]))
    out = []
    for x in ev:
        if out and out[-1][0] == x[0]:
            continue
        out.append(x)
    ev = out
    if not ev:
        return [], "leer"
    start = 0
    segs, cur = [], [ev[0]]
    for a, b in zip(ev, ev[1:]):
        if b[0] - a[1] > 8:
            segs.append(cur)
            cur = []
        cur.append(b)
    segs.append(cur)
    res, why = [], "kurz"
    for seg in segs:
        g0 = (seg[0][0] // BL) * BL
        if seg[0][0] > g0:
            seg[0] = [g0, seg[0][1], seg[0][2]]
        nts = tile(seg, g0, BL)
        total = sum(d for _, d in nts) // BL
        chunks = [nts]
        if total > 24:
            chunks, c, cum = [], [], 0
            for m, d in nts:
                c.append((m, d))
                cum += d
                if cum >= 16 * BL and cum % BL == 0:
                    chunks.append(c)
                    c, cum = [], 0
            if c and sum(d for _, d in c) >= 8 * BL:
                chunks.append(c)
        for ch in chunks:
            t = finish(ch, src, thr, BL, meter_id)
            if t:
                t["file"] = rel
                res.append(t)
            else:
                why = "tonleiter"
    return res, (None if res else why)


def find_midis(folder, name):
    out = []
    for dp, dn, fn in os.walk(folder):
        low = dp.lower()
        if name == "pop909" and ("version" in low or "index" in low):
            continue
        for f in fn:
            if f.lower().endswith((".mid", ".midi")):
                out.append(os.path.join(dp, f))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="real_tunes_big.json")
    ap.add_argument("--only", default="")
    ap.add_argument("--test", type=int, default=0, help="pro Sammlung nur N Dateien")
    a = ap.parse_args()
    only = [x for x in a.only.split(",") if x]
    rnd = random.Random(1)
    seen = set()
    allres = []
    stats = {}
    for name, cfg in SOURCES.items():
        if only and name not in only:
            continue
        if cfg["cap"] == 0 and name not in only:
            continue
        folder = os.path.join(a.root, cfg["dir"])
        if not os.path.isdir(folder):
            print(f"{name}: Ordner {folder} fehlt, übersprungen", flush=True)
            continue
        files = find_midis(folder, name)
        rnd.shuffle(files)
        if a.test:
            files = files[:a.test]
        print(f"{name}: {len(files)} MIDI-Dateien", flush=True)
        got, why, t0 = [], {}, time.time()
        cap = cfg["cap"] or 3000
        for i, p in enumerate(files):
            if len(got) >= cap:
                break
            try:
                res, w = melodies_from(p, cfg["how"], cfg["thr"], name, os.path.relpath(p, folder))
            except Exception:
                res, w = [], "fehler"
            if w:
                why[w] = why.get(w, 0) + 1
            for t in res:
                h = hashlib.md5(json.dumps(t["notes"]).encode()).hexdigest()
                if h in seen:
                    why["duplikat"] = why.get("duplikat", 0) + 1
                    continue
                seen.add(h)
                got.append(t)
            if (i + 1) % 2000 == 0:
                print(f"  {i + 1}/{len(files)}  {len(got)} Melodien  ({time.time() - t0:.0f}s)", flush=True)
        allres += got[:cap]
        stats[name] = (len(got[:cap]), why)
        print(f"{name}: {len(got[:cap])} Melodien, verworfen: {why}", flush=True)
    json.dump(allres, open(a.out, "w"), separators=(",", ":"))
    print("\nFERTIG:", len(allres), "Melodien ->", a.out, f"({os.path.getsize(a.out) / 1e6:.1f} MB)")
    for k, (n, w) in stats.items():
        print(f"  {k}: {n}")


if __name__ == "__main__":
    main()
