"""Zusätzliche Lieder aus dem vollständigen Essen-Archiv (ccarh/essen-folksong-collection): Osteuropa, Alpen, Niederlande u. a."""
import json, os, signal, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract
from music21 import converter, stream

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/home/user/ccarh/essen-folksong-collection"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "extra_tunes.json")
DIRS = ["europa/czech", "europa/jugoslav", "europa/magyar", "europa/polska", "europa/romania", "europa/rossiya", "europa/ukraina",
        "europa/oesterrh", "europa/schweiz", "europa/tirol", "europa/nederlan", "europa/elsass", "europa/misc", "europa/italia",
        "europa/sverige", "europa/danmark", "europa/england", "europa/france", "america/usa", "america/mexico", "america/misc", "africa", "asia/misc"]


def _timeout(*_):
    raise TimeoutError()


signal.signal(signal.SIGALRM, _timeout)
out, fail, per = [], collections.Counter(), collections.Counter()
for d in DIRS:
    for fn in sorted(os.listdir(os.path.join(ROOT, d))):
        if not fn.endswith(".krn"):
            continue
        signal.alarm(60)
        try:
            sc = converter.parse(os.path.join(ROOT, d, fn))
            scores = list(sc.scores) if isinstance(sc, stream.Opus) else [sc]
            for s_ in scores:
                try:
                    s_ = s_.expandRepeats()
                except Exception:
                    pass
                r, why = extract.process(s_, "essen:" + d, fn)
                out += r
                per[d] += len(r)
                if not r:
                    fail[why] += 1
        except BaseException as ex:
            fail["zeit" if isinstance(ex, TimeoutError) else "fehler"] += 1
        signal.alarm(0)
json.dump(out, open(OUT, "w"), separators=(",", ":"))
print(len(out), "Melodien;", dict(per), "verworfen:", dict(fail))
