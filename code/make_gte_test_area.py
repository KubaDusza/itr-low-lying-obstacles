"""GTE-Floor test-area masks: the region where objects were placed.

For each recording, the box enclosing its reference objects (all five frames), padded by 15 px. Empty recordings use the union of their
height/background boxes. Scoring ignores predictions outside this area (tape measure, wall
items, rest of the room)."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'data/OWN_manual'
OUT = ROOT / 'results/gte_test_area_20261122'
PAD = 15


def setup(rec):
    p = rec.split('_')
    return (p[0], p[1], 'empty') if p[2] == 'empty' else rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    boxes = defaultdict(lambda: [10**9, 10**9, -1, -1]); shape = None; recs = set()
    for f in sorted(REF.glob('*.png')):
        if f.stem.endswith('_id'):
            continue
        rec = f.stem.rsplit('_', 1)[0]; recs.add(rec)
        g = np.array(Image.open(f)); g = (g[..., 0] if g.ndim == 3 else g) > 0; shape = g.shape
        if not g.any():
            continue
        ys, xs = np.nonzero(g); b = boxes[setup(rec)]
        b[:] = [min(b[0], xs.min()), min(b[1], ys.min()), max(b[2], xs.max()), max(b[3], ys.max())]
    h, w = shape; areas = {}
    for rec in sorted(recs):
        s = setup(rec)
        if s[2] == 'empty':
            bb = [v for k, v in boxes.items() if isinstance(k, str) and k.split('_')[0] == s[0] and k.split('_')[1] == s[1]]
            b = [min(x[0] for x in bb), min(x[1] for x in bb), max(x[2] for x in bb), max(x[3] for x in bb)]
        else:
            b = boxes[s]
        x0, y0, x1, y1 = max(0, b[0] - PAD), max(0, b[1] - PAD), min(w, b[2] + PAD + 1), min(h, b[3] + PAD + 1)
        m = np.zeros(shape, np.uint8); m[y0:y1, x0:x1] = 255
        Image.fromarray(m).save(OUT / f'{rec}.png'); areas[rec] = dict(box=[int(x0), int(y0), int(x1), int(y1)], fraction=float(m.mean() / 255))
    (OUT / 'manifest.json').write_text(json.dumps(dict(pad_px=PAD, rule=__doc__.strip(), recordings=areas), indent=1) + '\n')
    fr = [a['fraction'] for a in areas.values()]
    print(len(areas), 'recordings; area fraction mean %.2f min %.2f max %.2f' % (np.mean(fr), min(fr), max(fr)))


if __name__ == '__main__':
    main()
