"""Step 4. Labelled video: coloured masks with glowing outlines, optional name tags and legend.
usage: python overlay.py project.json out.mp4 [--tags] [--legend] [--style glow|neon] [--scale N] [--from A --to B]
       python overlay.py --concat out.mp4 part1.mp4 part2.mp4 ...
--tags    writes the class name on the largest segment(s) of each class
--legend  adds a colour key strip under the picture
--style   glow = outlines in the class colour (default); neon = crisp white outlines with a dark
          under-stroke and a class-coloured halo, for maximum contrast on busy footage
--scale   upscale factor. Default is automatic: the output is made about 1024 px wide, and outline,
          glow and text sizes follow the output size, so low-resolution sources do not get heavy borders.
If the project sets "below": true, the rest of the source frame under the crop is kept beneath."""
import sys, os, argparse, subprocess, cv2, numpy as np
if len(sys.argv) > 1 and sys.argv[1] == '--concat':
    out, parts = sys.argv[2], sys.argv[3:]; lst = out + '.txt'
    open(lst, 'w').write(''.join(f"file '{os.path.abspath(p)}'\n" for p in parts))
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', out], check=True); os.remove(lst); sys.exit()
from PIL import Image, ImageDraw
from common import load, W, bgr, font
ap = argparse.ArgumentParser(); ap.add_argument('project'); ap.add_argument('out'); ap.add_argument('--tags', action='store_true'); ap.add_argument('--legend', action='store_true')
ap.add_argument('--scale', type=int, default=0); ap.add_argument('--style', default='glow', choices=['glow', 'neon']); ap.add_argument('--from', dest='a', type=int, default=0); ap.add_argument('--to', dest='b', type=int, default=None)
a = ap.parse_args(); P = load(a.project)
CM = np.load(W(P, 'CM.npy'), mmap_mode='r'); N, S, Wd = CM.shape; C = P['classes']
K = a.scale or max(2, round(1024 / Wd))   # upscale factor: coordinates multiply by K
cap = cv2.VideoCapture(P['_video']); fps = cap.get(cv2.CAP_PROP_FPS) or 30; start = int(P.get('start_frame', 0))
ok, f0 = cap.read(); cx, cy, cw, ch = P.get('crop') or [0, 0, f0.shape[1], f0.shape[0]]
BGRc = np.array([bgr(c) for c in C], np.float32); RGB = [tuple(c['color']) for c in C]
ppl = P.get('auto', {}).get('people', {}).get('class'); vw, vh = Wd * K, S * K
T = vw / 512.0                           # style unit: line, glow and text sizes follow the OUTPUT size, not K,
Ti = max(1, int(round(T)))               # so a 256 px source does not get outlines twice as heavy as a 512 px one
FT = font('Medium', 9.5 * T); ST = {}

def tags(cm, im):
    """One tag per class on its largest segment (two for classes with 'tags': 2). Positions are smoothed over time."""
    cand = []
    for c in C:
        m = (cm == c['_i']).astype(np.uint8)
        if m.sum() < 150: continue
        n, lb, st, _ = cv2.connectedComponentsWithStats(m)
        comps = sorted([j for j in range(1, n) if st[j, 4] >= 150], key=lambda j: -st[j, 4])[:c.get('tags', 1)]
        for sl, j in enumerate(sorted(comps, key=lambda j: st[j, 0])):
            dt = cv2.distanceTransform(np.pad((lb == j).astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
            y, x = np.unravel_index(dt.argmax(), dt.shape); k = (c['_i'], sl); p = np.array([x, y], float)
            if k in ST and np.linalg.norm(ST[k] - p) < 70: p = .8 * ST[k] + .2 * p
            ST[k] = p; cand.append((st[j, 4], c, p * K))
    ov = Image.new('RGBA', im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov); placed = []
    for _, c, p in sorted(cand, key=lambda t: -t[0]):
        t = c['name']; w = d.textlength(t, font=FT) + 19 * T; h = 14.5 * T
        for dy in (0, -16.5 * T, 16.5 * T, -33 * T, 33 * T):
            x0 = min(max(3, p[0] - w / 2), vw - w - 3); y0 = min(max(3, p[1] - h / 2 + dy), vh - h - 3); b = (x0, y0, x0 + w, y0 + h)
            if all(b[2] < q[0] or b[0] > q[2] or b[3] < q[1] or b[1] > q[3] for q in placed): break
        else: continue
        placed.append(b); col = tuple(c['color'])
        if dy:
            d.line([p[0], p[1], x0 + w / 2, y0 + h / 2], fill=(255, 255, 255, 200), width=max(1, Ti // 2)); d.ellipse([p[0] - T, p[1] - T, p[0] + T, p[1] + T], fill=(255, 255, 255, 230))
        d.rounded_rectangle(b, 7 * T, fill=(12, 15, 20, 205), outline=col + (255,), width=max(1, Ti // 2))
        d.ellipse([x0 + 5 * T, y0 + 4.5 * T, x0 + 10.5 * T, y0 + 10 * T], fill=col + (255,)); d.text((x0 + 14 * T, y0 + .3 * T), t, font=FT, fill=(240, 242, 245, 255))
    return Image.alpha_composite(im, ov)

def legend():
    im = Image.new('RGB', (vw, 10), (11, 14, 19)); d = ImageDraw.Draw(im); x, y, rows = 8 * T, 0, 1
    items = []
    for c in C:
        tw = d.textlength(c['name'], font=FT)
        if x + tw + 20 * T > vw: x = 8 * T; rows += 1
        items.append((x, rows - 1, c)); x += tw + 22 * T
    im = Image.new('RGB', (vw, int((rows * 14 + 8) * T)), (11, 14, 19)); d = ImageDraw.Draw(im)
    for x, r, c in items:
        y = (6 + r * 14) * T; d.rounded_rectangle([x, y + T, x + 8 * T, y + 9 * T], 2 * T, fill=tuple(c['color'])); d.text((x + 12 * T, y - T), c['name'], font=FT, fill=(236, 239, 243))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)

def view(i, crop):
    cm = np.asarray(CM[i]); base = cv2.resize(crop, (vw, vh), interpolation=cv2.INTER_LANCZOS4)
    tint = base.astype(np.float32); E = np.zeros((vh, vw, 3), np.uint8)
    for c in C:
        m1 = (cm == c['_i']).astype(np.uint8)
        if m1.sum() < 60: continue
        m = (cv2.GaussianBlur(cv2.resize(m1 * 255, (vw, vh), interpolation=cv2.INTER_LINEAR), (0, 0), .8 * K) > 127)
        al = .5 if c['name'] == ppl else .38; tint[m] = tint[m] * (1 - al) + BGRc[c['_i']] * al
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(E, [k for k in cs if cv2.contourArea(k) > 20 * T * T], -1, (255, 255, 255) if c['name'] == ppl else BGRc[c['_i']].tolist(), Ti, cv2.LINE_AA)
    if a.style == 'neon':
        Wl = np.zeros((vh, vw), np.uint8)
        for c in C:
            m1 = (cm == c['_i']).astype(np.uint8)
            if m1.sum() < 60: continue
            m = cv2.GaussianBlur(cv2.resize(m1 * 255, (vw, vh), interpolation=cv2.INTER_LINEAR), (0, 0), .8 * K) > 127
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(Wl, [k for k in cs if cv2.contourArea(k) > 90 * T * T], -1, 255, Ti, cv2.LINE_AA)  # small blobs keep a coloured rim only
        Wl[:Ti] = Wl[-Ti:] = 0; Wl[:, :Ti] = Wl[:, -Ti:] = 0
        sh = np.clip(cv2.GaussianBlur(cv2.dilate(Wl, np.ones((2 * Ti + 1,) * 2, np.uint8)).astype(np.float32) / 255, (0, 0), 1.2 * T) * 1.3, 0, 1)[..., None]
        halo = cv2.GaussianBlur(cv2.dilate(E, np.ones((Ti + 1,) * 2, np.uint8)), (0, 0), 4 * T).astype(np.float32) * 1.1
        seg = np.clip(tint * (1 - .6 * sh) + halo, 0, 255)
        al = (Wl.astype(np.float32) / 255)[..., None]; bloom = cv2.GaussianBlur(Wl, (0, 0), 1.5 * T).astype(np.float32)[..., None] * .45
        seg = np.clip(seg * (1 - al) + 255 * al + bloom, 0, 255).astype(np.uint8)
    else:
        seg = np.maximum(np.clip(tint + cv2.GaussianBlur(E, (0, 0), 3.5 * T).astype(np.float32) * .8, 0, 255).astype(np.uint8), E)
    if a.tags: seg = cv2.cvtColor(np.array(tags(cm, Image.fromarray(cv2.cvtColor(seg, cv2.COLOR_BGR2RGB)).convert('RGBA')).convert('RGB')), cv2.COLOR_RGB2BGR)
    return seg

LG = legend() if a.legend else None
below = bool(P.get('below')) and cy + ch < f0.shape[0]; bh = int((f0.shape[0] - cy - ch) * K) if below else 0
OH = (vh + (LG.shape[0] if a.legend else 0) + bh) // 2 * 2
ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{vw}x{OH}', '-r', f'{fps}', '-i', '-', '-c:v', 'libx264', '-preset', 'fast', '-crf', '19', '-pix_fmt', 'yuv420p', a.out], stdin=subprocess.PIPE)
cap.set(cv2.CAP_PROP_POS_FRAMES, start + a.a); b = N if a.b is None else min(N, a.b)
for i in range(a.a, b):
    ok, fr = cap.read()
    if not ok: break
    out = np.zeros((OH, vw, 3), np.uint8); out[:vh] = view(i, fr[cy:cy + ch, cx:cx + cw]); y = vh
    if a.legend: out[y:y + LG.shape[0]] = LG; y += LG.shape[0]
    if below: out[y:y + bh] = cv2.resize(fr[cy + ch:, cx:cx + cw], (vw, bh), interpolation=cv2.INTER_CUBIC)[:OH - y]
    ff.stdin.write(out.tobytes())
ff.stdin.close(); ff.wait(); print(f'rendered frames {a.a}..{b} -> {a.out} ({vw}x{OH})')
