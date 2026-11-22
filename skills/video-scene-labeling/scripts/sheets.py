"""Full-video step 1. One gridded keyframe sheet per keyframe, for hand labelling by parallel labellers.
Unlike prep.py this writes ONE image per keyframe (the whole frame, enlarged, with a coordinate grid),
which suits small working clips (256 to 512 px) and halves the images a labeller has to read.
usage: python sheets.py clip.mp4 SHEETS_DIR [--step-seconds 1.0] [--chunk 8] [--end SECONDS]
Writes SHEETS_DIR/kNNNN.jpg, SHEETS_DIR/meta.json and prints the keyframe chunks to hand out."""
import sys, os, json, argparse, cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('video'); ap.add_argument('out'); ap.add_argument('--step-seconds', type=float, default=1.0)
ap.add_argument('--chunk', type=int, default=8); ap.add_argument('--end', type=float, default=None)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 30; N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if a.end: N = min(N, int(a.end * fps) + 1)
step = max(1, int(round(fps * a.step_seconds))); ks = list(range(0, N, step))
if ks[-1] != N - 1: ks.append(N - 1)
i = 0; w = h = sc = None; want = set(ks); done = []
def put(im, t, x, y):
    cv2.putText(im, t, (x, y), 0, .5, (0, 0, 0), 3); cv2.putText(im, t, (x, y), 0, .5, (0, 255, 255), 1)
while i < N:
    ok, f = cap.read()
    if not ok: break
    if i in want:
        h, w = f.shape[:2]; sc = max(2, min(4, round(1024 / max(w, h))))
        im = cv2.resize((255 * (f / 255.0) ** 0.8).astype(np.uint8), None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        for g in range(0, max(w, h) + 1, 25):
            col = (0, 255, 255) if g % 50 == 0 else (150, 150, 150); X = g * sc
            if g <= w: cv2.line(im, (X, 0), (X, im.shape[0]), col, 1)
            if g <= h: cv2.line(im, (0, X), (im.shape[1], X), col, 1)
            if g % 50 == 0:
                if g <= w: put(im, str(g), X + 3, 14); put(im, str(g), X + 3, im.shape[0] // 2 + 8)
                if g <= h and g: put(im, str(g), 3, X + 16); put(im, str(g), im.shape[1] // 2 + 3, X + 16)
        cv2.imwrite(os.path.join(a.out, f'k{i:04d}.jpg'), im, [1, 88]); done.append(i)
    i += 1
if done[-1] != i - 1:  # container frame count was off: make sure the true last frame is a keyframe
    print(f'note: video ended at frame {i - 1}; relabel list ends at {done[-1]}')
json.dump(dict(video=os.path.abspath(a.video), w=w, h=h, scale=sc, fps=fps, frames=i, step=step, keyframes=done), open(os.path.join(a.out, 'meta.json'), 'w'))
print(f'{len(done)} sheets, frame {w}x{h}, sheet scale {sc}x, fps {fps:.2f}, one keyframe every {step} frames')
for n, j in enumerate(range(0, len(done), a.chunk), 1): print(f'chunk {n:02d} -> labels_{n:02d}.json: ' + ', '.join(map(str, done[j:j + a.chunk])))
