#!/usr/bin/env python3
"""Baut web/: index.html (Gewichte eingebettet), PWA-Manifest, Service Worker, Icons."""
import json, os, struct, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "web")
os.makedirs(OUT, exist_ok=True)

tpl = open(os.path.join(HERE, "app_template.html"), encoding="utf-8").read()
import collections
_real = json.load(open(os.path.join(HERE, "data", "real_tunes.json")))
_cnt = collections.Counter()
_cnt6 = collections.Counter()
for _t in _real:
    _bl = _t.get("bl", 8)
    _cur, _cum = [], 0
    for _m, _d in _t["notes"]:
        _cur.append(_d); _cum += _d
        if _cum % _bl == 0:
            (_cnt if _bl == 8 else _cnt6)[",".join(map(str, _cur))] += 1
            _cur = []
_w = json.load(open(os.path.join(HERE, "build", "weights.json")))
_w["rhy"] = sorted(k for k, v in _cnt.items() if v >= 5)
_w["rhy6"] = sorted(k for k, v in _cnt6.items() if v >= 5)
weights = json.dumps(_w, separators=(",", ":"))
open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(tpl.replace("__WEIGHTS__", weights))

json.dump({
    "name": "Musik-KI", "short_name": "Musik-KI", "start_url": "./", "scope": "./",
    "display": "standalone", "background_color": "#1a1033", "theme_color": "#1a1033",
    "icons": [{"src": f"icon-{s}.png", "sizes": f"{s}x{s}", "type": "image/png", "purpose": "any maskable"} for s in (192, 512)],
}, open(os.path.join(OUT, "manifest.webmanifest"), "w"), indent=1)

open(os.path.join(OUT, "sw.js"), "w").write("""const C='musik-ki-v1',F=['./','index.html','manifest.webmanifest','icon-192.png','icon-512.png'];
self.addEventListener('install',e=>e.waitUntil(caches.open(C).then(c=>c.addAll(F)).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));
self.addEventListener('fetch',e=>e.respondWith(caches.match(e.request).then(r=>r||fetch(e.request))));
""")


def icon(S):
    y, x = np.mgrid[0:S, 0:S].astype(float) / S
    img = np.zeros((S, S, 3))
    img[:] = (0x1a, 0x10, 0x33)
    g = np.clip(x * 0.5 + y * 0.5, 0, 1)[..., None]
    note = ((((x - .40) / .17) ** 2 + ((y - .70) / .11) ** 2) < 1) | ((x > .52) & (x < .57) & (y > .22) & (y < .70)) \
        | ((x > .52) & (x < .74) & (y > .22) & (y < .32) & (y - .22 < (x - .52) * 1.2 + .02))
    img[note] = (255, 255, 255)
    bg = (g * np.array([124, 77, 255]) + (1 - g) * np.array([224, 64, 160]))
    img = np.where(note[..., None], img, bg * 0.55 + img * 0.45)
    raw = b"".join(b"\x00" + img[r].astype(np.uint8).tobytes() for r in range(S))
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", S, S, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw)) + ch(b"IEND", b"")


for s in (192, 512):
    open(os.path.join(OUT, f"icon-{s}.png"), "wb").write(icon(s))
print("web/ gebaut:", os.listdir(OUT))
