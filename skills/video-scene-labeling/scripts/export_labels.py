"""Final step. Saves the labels as tables, so they can be used without the video.
Reads work/CM.npy (after segment, split and lights) and writes next to it:
  labels.csv     one row per connected region per frame: frame, time_s, class, region, area_px, share_pct,
                 bounding box x0,y0,x1,y1, centroid cx,cy, the same centroid as 0..1 fractions of the frame
                 (cx_norm, cy_norm, usable at any resolution), and polygon = outline as "x y;x y;..."
  keyframes.csv  the hand-drawn shapes exactly as labelled: keyframe, time_s, class, shape, type, polygon
Coordinates are pixels of the working clip (after crop and any resize), origin top left, x right, y down.
usage: python export_labels.py project.json [--every 1] [--min-area 30] [--simplify 1.0] [--out DIR]
  --every N     export every Nth frame (use 5 or 10 on long clips to keep the file small)
  --min-area    skip regions smaller than this many pixels
  --simplify    polygon tolerance in pixels; larger gives fewer points"""
import sys, os, csv, argparse, cv2, numpy as np
from common import load, W, poly
ap = argparse.ArgumentParser(); ap.add_argument('project'); ap.add_argument('--every', type=int, default=1)
ap.add_argument('--min-area', type=int, default=30); ap.add_argument('--simplify', type=float, default=1.0); ap.add_argument('--out', default=None)
a = ap.parse_args(); P = load(a.project); out = a.out or P['_work']; os.makedirs(out, exist_ok=True)
CM = np.load(W(P, 'CM.npy'), mmap_mode='r'); N, H, Wd = CM.shape; C = P['classes']
cap = cv2.VideoCapture(P['_video']); fps = cap.get(cv2.CAP_PROP_FPS) or 30; cap.release(); t0 = int(P.get('start_frame', 0))
pts = lambda p: ';'.join(f'{int(x)} {int(y)}' for x, y in p)
rows = 0
with open(os.path.join(out, 'labels.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['frame', 'time_s', 'class', 'region', 'area_px', 'share_pct', 'x0', 'y0', 'x1', 'y1', 'cx', 'cy', 'cx_norm', 'cy_norm', 'polygon'])
    for i in range(0, N, a.every):
        cm = np.asarray(CM[i])
        for cc in np.unique(cm):
            if cc == 255: continue
            n, lb, st, cen = cv2.connectedComponentsWithStats((cm == cc).astype(np.uint8), connectivity=8); r = 0
            for j in sorted(range(1, n), key=lambda j: -st[j, 4]):
                x, y, bw, bh, ar = st[j]
                if ar < a.min_area: break
                cs, _ = cv2.findContours((lb == j).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), a.simplify, True).reshape(-1, 2); r += 1
                w.writerow([t0 + i, f'{(t0 + i) / fps:.3f}', C[cc]['name'], r, int(ar), f'{ar / (H * Wd) * 100:.3f}', x, y, x + bw - 1, y + bh - 1,
                            f'{cen[j][0]:.1f}', f'{cen[j][1]:.1f}', f'{cen[j][0] / Wd:.4f}', f'{cen[j][1] / H:.4f}', pts(c)]); rows += 1
with open(os.path.join(out, 'keyframes.csv'), 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['keyframe', 'time_s', 'class', 'shape', 'type', 'polygon']); kn = 0
    for k in sorted(P.get('keyframes', {}), key=int):
        for name, items in P['keyframes'][k].items():
            for s, it in enumerate(items, 1):
                box = len(it) == 4 and not isinstance(it[0], (list, tuple))
                w.writerow([t0 + int(k), f'{(t0 + int(k)) / fps:.3f}', name, s, 'box' if box else 'polygon', pts(poly(it))]); kn += 1
print(f'labels.csv: {rows} regions over {len(range(0, N, a.every))} frames ({Wd}x{H} px, {fps:.2f} fps); keyframes.csv: {kn} shapes -> {out}')
