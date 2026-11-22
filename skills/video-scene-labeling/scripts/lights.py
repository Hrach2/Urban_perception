"""Optional step, run AFTER segment.py. Automatic masks for small glowing lights (string lights, festoon
bulbs, fairy lights, lanterns) that are too many and too small to label by hand.
A pixel is a light when it is a small bright spot against its surroundings (white top-hat) and either
warm-coloured (red well above blue, so blue or white sky seen through leaves is rejected) or saturated.
Stamps the class into work/CM.npy on top of everything except the protected classes, and rewrites
work/shares.csv. segment.py overwrites CM.npy, so rerun this after every segment.py run.
usage: python lights.py project.json
Project: "auto": {"lights": {"class": "String lights", "max_y": 0.56, "spot": 17, "min_contrast": 40,
                             "min_warm": 25, "grow": 5, "protect": ["Pedestrians"]}}
  max_y        only look in this upper fraction of the frame (keeps reflections on the ground out)
  spot         largest light diameter in pixels; larger bright areas (sky, screens, signs) are ignored
  min_contrast how much brighter than its surroundings a spot must be (0..255); raise it at night
  min_warm     red minus blue needed for a non-saturated pixel; set 0 for cool white or coloured lights
  grow         dilation in pixels so the glow is covered, not only the core"""
import sys, cv2, numpy as np
from common import load, W
P = load(sys.argv[1]); A = P.get('auto', {}).get('lights')
if not A: sys.exit('add "auto": {"lights": {"class": "<class name>"}} to the project and the class to "classes"')
L = P['_idx'][A['class']]; prot = [P['_idx'][n] for n in A.get('protect', []) if n in P['_idx']]
fr = np.load(W(P, 'frames.npy'), mmap_mode='r'); CM = np.load(W(P, 'CM.npy')); N, H, Wd = CM.shape
yy = np.arange(H)[:, None]; sp = int(A.get('spot', 17)) | 1; gr = int(A.get('grow', 5)) | 1
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sp, sp)); kg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gr, gr))
mc = A.get('min_contrast', 40); mw = A.get('min_warm', 25); prev = None
for i in range(N):
    f = np.ascontiguousarray(fr[i]); g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k)
    b, gn, r = [f[..., j].astype(int) for j in range(3)]
    warm = (r - b > mw) & (r > 215) & (gn > 190) & (th > mc)
    core = (g > 240) & (th > mc + 5)
    m = (warm | core) & (yy < A.get('max_y', .56) * H)
    for p in prot: m &= CM[i] != p
    m = cv2.dilate(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), kg)
    cur = m.copy()
    if prev is not None: m = m | prev  # one frame of persistence against flicker
    prev = cur; CM[i][m > 0] = L
np.save(W(P, 'CM.npy'), CM)
C = P['classes']; nC = len(C)
with open(W(P, 'shares.csv'), 'w') as fh:
    fh.write('frame,' + ','.join(c['name'] for c in C) + ',Unclassified\n')
    for i in range(N):
        bc = np.bincount(np.where(CM[i] == 255, nC, CM[i]).ravel(), minlength=nC + 1) / (H * Wd) * 100
        fh.write(f'{i},' + ','.join(f'{v:.3f}' for v in bc) + '\n')
print(f'lights stamped on {N} frames, mean share {np.mean(CM == L) * 100:.2f}%')
