"""Full-video step 2 helper, run by each labeller. Validates one labels file and writes colour previews.
usage: python check.py SHEETS_DIR/labels_XX.json [--classes classes.json]
The sheets, meta.json and classes.json are expected in the same folder as the labels file.
Prints ERROR lines (must be fixed), a WARNING when more than 3% of a frame is unlabelled, and writes
SHEETS_DIR/prev/pNNNN.jpg (class colours over the sheet, red = unlabelled) for the labeller to look at."""
import json, sys, os, argparse, cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('labels'); ap.add_argument('--classes', default=None); a = ap.parse_args()
D = os.path.dirname(os.path.abspath(a.labels)); M = json.load(open(os.path.join(D, 'meta.json'))); Wd, H, sc = M['w'], M['h'], M['scale']
C = [c for c in json.load(open(a.classes or os.path.join(D, 'classes.json')))['classes'] if not c.get('auto_only')]; names = [c['name'] for c in C]
L = json.load(open(a.labels)); os.makedirs(os.path.join(D, 'prev'), exist_ok=True); bad = 0
for k in sorted(L, key=int):
    src = os.path.join(D, f'k{int(k):04d}.jpg')
    if not os.path.exists(src): print('ERROR no such keyframe', k); bad += 1; continue
    miss = [n for n in names if n not in L[k]]; extra = [n for n in L[k] if n not in names]
    if miss: print(f'ERROR frame {k}: missing class keys {miss} (use [] when not visible)'); bad += 1
    if extra: print(f'ERROR frame {k}: unknown classes {extra}'); bad += 1
    cls = np.full((H, Wd), 255, np.uint8)
    for c in sorted(C, key=lambda c: c.get('layer', 0)):
        for it in L[k].get(c['name'], []):
            try:
                if len(it) == 4 and not isinstance(it[0], list): x0, y0, x1, y1 = it; p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.int32)
                else: p = np.array(it, np.int32); assert p.ndim == 2 and p.shape[1] == 2 and len(p) >= 3
                if p[:, 0].min() < -2 or p[:, 0].max() > Wd + 2 or p[:, 1].min() < -2 or p[:, 1].max() > H + 2: print(f'ERROR frame {k} {c["name"]}: coordinate outside the frame: {it}'); bad += 1
                cv2.fillPoly(cls, [p], names.index(c['name']))
            except Exception: print(f'ERROR frame {k} {c["name"]}: bad shape {it}'); bad += 1
    un = (cls == 255).mean() * 100
    if un > 3: print(f'WARNING frame {k}: {un:.0f}% of the frame is unlabelled (red in the preview)')
    im = cv2.imread(src).astype(np.float32); big = cv2.resize(cls, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST); tags = []
    for i, c in enumerate(C):
        m = big == i
        if not m.any(): continue
        col = np.array(c['color'][::-1], np.float32); im[m] = im[m] * .5 + col * .5
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, col.tolist(), 2)
        n, lb, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8)); j = 1 + int(np.argmax(st[1:, 4])); tags.append((c['name'], max(2, int(cen[j][0]) - 60), int(cen[j][1])))
    u = big == 255; im[u] = im[u] * .4 + np.array([0, 0, 255]) * .6; im = im.astype(np.uint8)
    for t, x, y in tags: cv2.putText(im, t, (x, y), 0, .55, (0, 0, 0), 4); cv2.putText(im, t, (x, y), 0, .55, (255, 255, 255), 1)
    cv2.imwrite(os.path.join(D, 'prev', f'p{int(k):04d}.jpg'), im, [1, 85])
print('frames', len(L), 'errors', bad, '-> previews in prev/pNNNN.jpg (red = unlabelled)')
