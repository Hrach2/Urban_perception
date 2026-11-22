"""Step 1. Cut the clip, compute optical flow, and write gridded keyframe sheets to annotate from.
usage: python prep.py project.json"""
import sys, os, cv2, numpy as np
from common import load, W
P = load(sys.argv[1])
cap = cv2.VideoCapture(P['_video'])
fps = cap.get(cv2.CAP_PROP_FPS) or 30
start = int(P.get('start_frame', 0)); n = int(P.get('frames', 0)) or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - start
cap.set(cv2.CAP_PROP_POS_FRAMES, start)
ok, f = cap.read()
x, y, w, h = P.get('crop') or [0, 0, f.shape[1], f.shape[0]]
fr = []
while ok and len(fr) < n:
    fr.append(f[y:y+h, x:x+w].copy()); ok, f = cap.read()
fr = np.array(fr); N = len(fr); np.save(W(P, 'frames.npy'), fr)
# flow stored at half resolution but still in full-resolution pixel units: fb[t] maps frame t -> t-1, ff[t] maps t -> t+1
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
g = [cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) for a in fr]
hw = (w // 2, h // 2)
fb = np.zeros((N, hw[1], hw[0], 2), np.float16); ff = np.zeros_like(fb)
for t in range(N):
    if t > 0: fb[t] = cv2.resize(dis.calc(g[t], g[t-1], None), hw, interpolation=cv2.INTER_AREA)
    if t < N-1: ff[t] = cv2.resize(dis.calc(g[t], g[t+1], None), hw, interpolation=cv2.INTER_AREA)
np.save(W(P, 'flow_b.npy'), fb); np.save(W(P, 'flow_f.npy'), ff)
# keyframe sheets: enlarged, brightened, grid labelled in ORIGINAL crop coordinates
step = int(P.get('keyframe_step', max(1, round(fps / 2))))
ks = sorted(set(list(range(0, N, step)) + [N-1]))
os.makedirs(W(P, 'keyframes'), exist_ok=True)
sc = min(3.0, 1960 / w)
for k in ks:
    im = (255 * (fr[k] / 255.0) ** 0.7).astype(np.uint8)
    im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    for gx in range(0, w, 25):
        X = int(gx * sc); cv2.line(im, (X, 0), (X, im.shape[0]), (0, 255, 255) if gx % 100 == 0 else (120, 120, 120), 1)
        if gx % 50 == 0:
            for ty in (12, im.shape[0] // 2 + 12): cv2.putText(im, str(gx), (X+2, ty), 0, 0.45, (0, 255, 255), 1)
    for gy in range(0, h, 25):
        Y = int(gy * sc); cv2.line(im, (0, Y), (im.shape[1], Y), (0, 255, 255) if gy % 100 == 0 else (120, 120, 120), 1)
        if gy % 50 == 0: cv2.putText(im, str(gy), (2, Y+14), 0, 0.45, (0, 255, 255), 1)
    # split tall/wide sheets in two halves so text stays readable when viewed
    half = im.shape[0] // 2 + int(20 * sc)
    cv2.imwrite(W(P, f'keyframes/k{k:04d}_top.jpg'), im[:half], [1, 85])
    cv2.imwrite(W(P, f'keyframes/k{k:04d}_bottom.jpg'), im[im.shape[0]-half:], [1, 85])
print(f'frames={N} size={w}x{h} fps={fps:.2f} keyframes={ks}')
print('sheets in', W(P, 'keyframes'))
