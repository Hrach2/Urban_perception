"""Optional step, run AFTER segment.py and BEFORE lights.py. Splits hand-labelled regions by colour, for
things that are mixed too finely to draw: sky seen through leaves, trunk and limbs inside a canopy,
bare soil under bushes. Each rule moves the matching pixels of the "from" classes to the "to" class.
Rewrites work/CM.npy and work/shares.csv. segment.py overwrites CM.npy, so rerun this after it.
usage: python split.py project.json [--preview 0,45,89]
Project: "auto": {"split": [
   {"from": ["Tree leaves", "Tree trunks"], "to": "Sky",         "rule": "sky"},
   {"from": ["Tree leaves", "Tree trunks"], "to": "Tree trunks", "rule": "wood"},
   {"from": ["Bushes"],                     "to": "Soil",        "rule": "bare"} ]}
Rules (daylight or dusk footage; colours are too weak at night):
  sky   bluish and bright. Fields: min_blue (blue minus red, default 12), min_v (130), min_area (25)
  wood  brown, or dark and grey, in pieces of at least min_area px (300). Pixels already in the "to"
        class stay unless they are clearly leaf-coloured, so hand-drawn trunks keep their shape and lose
        the leaves in front of them. Everything else in "from" that is not wood becomes from[0].
  bare  not green (hue outside 25..95 or weak saturation), smoothed. Fields: min_area (150)
--preview writes work/review/split_fNNNN.jpg (original next to result) for the listed frames."""
import sys, os, argparse, cv2, numpy as np
from common import load, W, bgr
ap = argparse.ArgumentParser(); ap.add_argument('project'); ap.add_argument('--preview', default='')
a = ap.parse_args(); P = load(a.project); R = P.get('auto', {}).get('split')
if not R: sys.exit('add "auto": {"split": [...]} to the project (see the top of this file)')
fr = np.load(W(P, 'frames.npy'), mmap_mode='r'); CM = np.load(W(P, 'CM.npy')); N, H, Wd = CM.shape; I = P['_idx']
def sm(m, sig): return cv2.GaussianBlur(m.astype(np.float32), (0, 0), sig) > .5
def area(m, amin):
    n, lb, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, 4] >= amin; return keep[lb]
for i in range(N):
    f = np.ascontiguousarray(fr[i]); hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    h, s, v = [hsv[..., j].astype(int) for j in range(3)]; b, r = f[..., 0].astype(int), f[..., 2].astype(int)
    cm = CM[i]
    for q in R:
        src = np.isin(cm, [I[n] for n in q['from']]); to = I[q['to']]
        sky = (b - r > q.get('min_blue', 12)) & (v > q.get('min_v', 130)) & (s < 150)
        if q['rule'] == 'sky':
            m = area(sm(sky & src, 1.5), q.get('min_area', 25))
        elif q['rule'] == 'wood':
            col = ~sky & ((((h < 21) | (h > 150)) & (v < 175) & (s > 30)) | ((s < 50) & (v < 105)))
            m = area(cv2.morphologyEx(sm(col & src, 2).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0, q.get('min_area', 300))
            leaf = (h >= 22) & (h <= 95) & (s > 55) & (v > 90)
            m |= (cm == to) & ~sm(leaf, 1.5)
            cm[src & ~m] = I[q['from'][0]]
        elif q['rule'] == 'bare':
            m = area(sm(src & ~((h >= 25) & (h <= 95) & (s > 45)), 3), q.get('min_area', 150))
        else: sys.exit('unknown rule ' + q['rule'])
        cm[m & src] = to
np.save(W(P, 'CM.npy'), CM)
C = P['classes']; nC = len(C)
with open(W(P, 'shares.csv'), 'w') as fh:
    fh.write('frame,' + ','.join(c['name'] for c in C) + ',Unclassified\n')
    for i in range(N):
        bc = np.bincount(np.where(CM[i] == 255, nC, CM[i]).ravel(), minlength=nC + 1) / (H * Wd) * 100
        fh.write(f'{i},' + ','.join(f'{x:.3f}' for x in bc) + '\n')
if a.preview:
    os.makedirs(W(P, 'review'), exist_ok=True); COL = np.array([bgr(c) for c in C], np.float32)
    for i in [int(x) for x in a.preview.split(',')]:
        f = np.ascontiguousarray(fr[i]); o = f.astype(np.float32); ok = CM[i] != 255
        o[ok] = o[ok] * .45 + COL[CM[i][ok]] * .55
        cv2.imwrite(W(P, f'review/split_f{i:04d}.jpg'), np.hstack([f, o.astype(np.uint8)]), [1, 88])
print('split done:', ', '.join(f"{q['to']} {np.mean(CM == I[q['to']]) * 100:.2f}%" for q in R))
