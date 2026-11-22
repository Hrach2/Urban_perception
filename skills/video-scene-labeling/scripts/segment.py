"""Step 3. Hand-labelled keyframes -> a class map for every frame.
For each class: rasterise its keyframe polygons (GrabCut-tighten if "grabcut"), carry the mask to the
frames in between with optical flow from both neighbouring keyframes and blend. Then stack classes by
"layer", add automatic sky and people, and snap all borders to image edges with a guided filter.
usage: python segment.py project.json [--from A --to B] [--review 15,45,75]
Writes work/CM.npy (frames x H x W uint8, class index, 255 = unclassified) and work/shares.csv."""
import sys, os, argparse, cv2, numpy as np
from common import load, W, poly, bgr
ap = argparse.ArgumentParser(); ap.add_argument('project'); ap.add_argument('--from', dest='a', type=int, default=0)
ap.add_argument('--to', dest='b', type=int, default=None); ap.add_argument('--review', default='')
a = ap.parse_args(); P = load(a.project)
fr = np.load(W(P, 'frames.npy'), mmap_mode='r'); N, S, Wd = fr.shape[:3]
FB = np.load(W(P, 'flow_b.npy'), mmap_mode='r'); FF = np.load(W(P, 'flow_f.npy'), mmap_mode='r')
C = P['classes']; nC = len(C); KF = {int(k): v for k, v in P['keyframes'].items()}
gx, gy = np.meshgrid(np.arange(Wd, dtype=np.float32), np.arange(S, dtype=np.float32))

def grab(img, p):
    """Tighten a rough polygon to the object silhouette. Returns None when the result is implausible."""
    x, y, w, h = cv2.boundingRect(p); mx, my = max(6, int(w * .5)), max(6, int(h * .25))
    x0, y0, x1, y1 = max(0, x - mx), max(0, y - my), min(Wd, x + w + mx), min(S, y + h + my)
    sc = 3 if min(w, h) < 40 else 2
    crop = cv2.resize(np.ascontiguousarray(img[y0:y1, x0:x1]), None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    pm = np.zeros(crop.shape[:2], np.uint8); cv2.fillPoly(pm, [((p - [x0, y0]) * sc).astype(np.int32)], 1)
    m = np.full(crop.shape[:2], cv2.GC_BGD, np.uint8)
    m[cv2.dilate(pm, np.ones((2 * sc + 1,) * 2, np.uint8)) > 0] = cv2.GC_PR_BGD; m[pm > 0] = cv2.GC_PR_FGD
    k = max(3, int(min(w, h) * sc * .3)) | 1; m[cv2.erode(pm, np.ones((k, k), np.uint8)) > 0] = cv2.GC_FGD
    try: cv2.grabCut(crop, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error: return None
    fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8); r = fg.sum() / max(1, pm.sum())
    if r < .45 or r > 1.3: return None
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out = np.zeros((S, Wd), np.uint8); out[y0:y1, x0:x1] = cv2.resize(fg, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    return out

def raster(c, k):
    m = np.zeros((S, Wd), np.uint8)
    for item in KF[k].get(c['name'], []):
        p = poly(item)
        if c['extend_down']:  # thin posts: labels tend to stop short of the base
            lo = p[:, 1] > p[:, 1].mean(); p = p.copy(); p[lo, 1] += c['extend_down']
        g = grab(fr[k], p) if c['grabcut'] else None
        if g is None: cv2.fillPoly(m, [p], 1)
        else: m |= g
    return m.astype(np.float32)

def warp(L, t, back, sig):
    f = np.asarray((FB if back else FF)[t], np.float32)
    f = cv2.GaussianBlur(cv2.resize(f, (Wd, S), interpolation=cv2.INTER_LINEAR), (0, 0), sig)
    return cv2.remap(L, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def propagate(c):
    ks = sorted(k for k in KF if c['name'] in KF[k]); out = np.zeros((N, S, Wd), bool)
    if not ks: return out
    K = {k: raster(c, k) for k in ks}; sig = c['flow_sigma']
    L = K[ks[0]]; out[ks[0]] = L > .5
    for t in range(ks[0] - 1, -1, -1): L = warp(L, t, False, sig); out[t] = L > .5      # before first keyframe
    L = K[ks[-1]]; out[ks[-1]] = L > .5
    for t in range(ks[-1] + 1, N): L = warp(L, t, True, sig); out[t] = L > .5             # after last keyframe
    for k0, k1 in zip(ks[:-1], ks[1:]):
        F = {}; L = K[k0]
        for t in range(k0 + 1, k1): L = warp(L, t, True, sig); F[t] = (L * 255).astype(np.uint8)
        L = K[k1]
        for t in range(k1 - 1, k0, -1):
            L = warp(L, t, False, sig); w = (t - k0) / (k1 - k0)
            out[t] = ((1 - w) * F[t] / 255 + w * L) > .5
        out[k0] = K[k0] > .5; out[k1] = K[k1] > .5
    return out

mp_path = W(P, 'masks.npz')
if not os.path.exists(mp_path) or os.path.getmtime(mp_path) < os.path.getmtime(a.project):  # labels changed -> redo
    M = {c['name']: np.packbits(propagate(c), axis=2) for c in C if any(c['name'] in KF[k] for k in KF)}
    np.savez(mp_path, **M)
M = np.load(mp_path)
auto = P.get('auto', {}); sky = auto.get('sky'); ppl = auto.get('people')
PEO = np.load(W(P, 'people.npy'), mmap_mode='r') if ppl and os.path.exists(W(P, 'people.npy')) else None
order = sorted(C, key=lambda c: c['layer'])
COL = np.array([bgr(c) for c in C], np.float32)

def gf(I, p, r=5, eps=2e-3):
    k = (2 * r + 1,) * 2; bf = lambda x: cv2.blur(x, k)
    mI = bf(I); mq = bf(p); A = (bf(I * p) - mI * mq) / (bf(I * I) - mI * mI + eps)
    return bf(A) * I + bf(mq - A * mI)

cm_path = W(P, 'CM.npy')
CM = np.lib.format.open_memmap(cm_path, mode='r+') if (a.a > 0 and os.path.exists(cm_path)) else np.lib.format.open_memmap(cm_path, mode='w+', dtype=np.uint8, shape=(N, S, Wd))
b = N if a.b is None else min(N, a.b)
for i in range(a.a, b):
    top = np.ascontiguousarray(fr[i]); cls = np.full((S, Wd), 255, np.uint8); raw = {}
    for c in order:
        if c['name'] in M:
            m = np.unpackbits(M[c['name']][i], axis=1)[:, :Wd].astype(bool); cls[m] = c['_i']; raw[c['_i']] = m
    if sky:  # dark, smooth, unlabelled pixels in the upper part of the frame
        g = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY); gb = cv2.GaussianBlur(g, (0, 0), 4); sd = cv2.GaussianBlur(cv2.absdiff(g, gb), (0, 0), 4)
        if sky.get('mode', 'dark') == 'dark': tone = gb < sky.get('max_gray', 60)
        else: tone = gb > sky.get('min_gray', 150)
        sm_ = (cls == 255) & (gy < sky.get('max_y', .62) * S) & tone & (sd < sky.get('max_texture', 6))
        cls[cv2.morphologyEx(sm_.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0] = P['_idx'][sky['class']]
    if PEO is not None: cls[PEO[i]] = P['_idx'][ppl['class']]
    G = top.astype(np.float32) / 255; best = np.full((S, Wd), -1, np.float32); out = np.full((S, Wd), 255, np.uint8)
    for cc in np.unique(cls):  # every class competes for each pixel; the image itself decides where edges fall
        p = (cls == cc).astype(np.float32); q = sum(gf(G[..., j], p) for j in range(3)) / 3
        w = q > best; best[w] = q[w]; out[w] = cc
    out = cv2.medianBlur(out, 5)
    for c in order:  # thin or low-contrast classes lose that competition; stamp their label back
        if c['keep_raw'] and c['_i'] in raw: out[raw[c['_i']] & (cls == c['_i'])] = c['_i']
    CM[i] = out
CM.flush()
if b == N:
    full = np.load(cm_path, mmap_mode='r')
    with open(W(P, 'shares.csv'), 'w') as f:
        f.write('frame,' + ','.join(c['name'] for c in C) + ',Unclassified\n')
        for i in range(N):
            bc = np.bincount(np.where(full[i] == 255, nC, full[i]).ravel(), minlength=nC + 1) / (S * Wd) * 100
            f.write(f'{i},' + ','.join(f'{v:.3f}' for v in bc) + '\n')
if a.review:  # paired sheets for a reviewer: original and overlay, same grid, original coordinates
    os.makedirs(W(P, 'review'), exist_ok=True)
    def grid(im):
        g = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        for x in range(0, Wd, 50): cv2.line(g, (2*x, 0), (2*x, 2*S), (255,)*3, 1); cv2.putText(g, str(x), (2*x+3, 14), 0, .45, (255,)*3, 1, cv2.LINE_AA)
        for y in range(0, S, 50): cv2.line(g, (0, 2*y), (2*Wd, 2*y), (255,)*3, 1); cv2.putText(g, str(y), (3, 2*y+14), 0, .45, (255,)*3, 1, cv2.LINE_AA)
        return g
    for i in [int(v) for v in a.review.split(',')]:
        top = np.ascontiguousarray(fr[i]); cm = np.asarray(CM[i]); o = top.astype(np.float32)
        for cc in np.unique(cm):
            if cc == 255: continue
            m = cm == cc; o[m] = o[m] * .55 + COL[cc] * .45
        o = o.astype(np.uint8)
        for cc in np.unique(cm):
            if cc == 255: continue
            cs, _ = cv2.findContours((cm == cc).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(o, cs, -1, COL[cc].tolist(), 1, cv2.LINE_AA)
        cv2.imwrite(W(P, f'review/f{i:04d}_original.jpg'), grid(top), [1, 85]); cv2.imwrite(W(P, f'review/f{i:04d}_overlay.jpg'), grid(o), [1, 85])
print(f'segmented frames {a.a}..{b} of {N}')
