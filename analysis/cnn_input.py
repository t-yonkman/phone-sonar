"""What the network is given, for every recording in blocks A to D.    python cnn_input.py

Writes docs/data/cnn_input.json, for the interactive version on tyonkman.dev. Needs the recordings in
recordings/sets (blocks A to C) and recordings/sealed (block D).

Each recording is read the way sealed.py reads it with the frozen model: its pings averaged in fours against
the set's empty scene, the echo's edge found on the crossing paths, and a 1 ms window cut from just before
that edge. The network is given that window once per average of four pings, as dB measured against the
direct sound, clipped to -80 to -20 dB and scaled to 0..1 (classify.features, "heard").

For each recording the file keeps:
  input      the window the network is given, averaged over the recording's examples: 2 paths x 48 samples
  examples   how many examples that average is over
  profile    the averaged echo on each crossing path, dB against the direct sound, 0 to 2 ms after it
  start_ms   where the window starts, ms after the direct sound
  edge_ms    the echo's edge, ms after the direct sound
"""
import json
from pathlib import Path

import numpy as np

from classify import cross, features
from distance import WINDOW, edge
from follow import AFTER, BEFORE, MODE, cut
from scene import PRE, blocks
from sets import FOLDER, OBJECTS, read

HERE = Path(__file__).parent
SEALED = HERE.parent / "recordings" / "sealed"
MS = 48
SHOWN = 2 * MS            # the profile kept: 0 to 2 ms after the direct sound


def window(Q, B, names, pairs):
    e = blocks(Q, B, names)[0][:, pairs]
    p = (np.abs(e.mean(0)[:, WINDOW]) ** 2).sum(0)
    ms = edge(p)
    start = PRE + int(round(ms * MS)) - BEFORE
    X = features(cut(e, np.full(len(e), start)), MODE)
    profile = 20 * np.log10(np.abs(e.mean(0)[:, PRE:PRE + SHOWN]) + 1e-12)
    return dict(input=X.mean(0), examples=len(X), profile=profile, start_ms=(start - PRE) / MS, edge_ms=ms)


def entry(s, o, names, pairs):
    w = window(s[o + " as recorded"], s["background"], names, pairs)
    return {"set": s["id"], "block": str(s["block"]), "object": o, "placed_cm": round(float(s["distance"][o]), 1),
            "start_ms": round(float(w["start_ms"]), 4), "edge_ms": round(float(w["edge_ms"]), 4), "examples": int(w["examples"]),
            "input": np.round(w["input"], 3).tolist(), "profile": np.round(w["profile"], 1).tolist()}


if __name__ == "__main__":
    if not any(FOLDER.glob("set_*.wav")):
        raise SystemExit(f"No recordings in {FOLDER}: this needs the PC that has them")
    if not any(SEALED.glob("set_*.wav")):
        print(f"No block D recordings in {SEALED}: writing blocks A to C only")
    names, measured = read()
    pairs = cross(names)
    sets = sorted((s for s in measured if s["block"]), key=lambda s: s["id"])
    if any(SEALED.glob("set_*.wav")):
        sets += sorted(read(SEALED)[1], key=lambda s: s["id"])
    rows = [entry(s, o, names, pairs) for s in sets for o in OBJECTS]
    print(f"{len(rows)} recordings, blocks {' '.join(sorted({r['block'] for r in rows}))}")
    for o in OBJECTS:
        mean = np.mean([np.mean(r["input"]) for r in rows if r["object"] == o])
        print(f"  {o}: average input {mean:.3f}, that is {mean * 60 - 80:.1f} dB")
    data = HERE.parent / "docs" / "data"
    data.mkdir(parents=True, exist_ok=True)
    out = data / "cnn_input.json"
    out.write_text(json.dumps({"paths": [names[i] for i in pairs], "samples_per_ms": MS, "before": BEFORE, "after": AFTER,
                               "floor_db": -80, "range_db": 60, "recordings": rows}, separators=(",", ":")))
    print("wrote", out)
