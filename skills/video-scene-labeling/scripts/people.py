"""Optional step. Automatic pedestrian masks without a segmentation model.
MediaPipe pose gives a mask for the most prominent walker; an OpenCV HOG detector finds other
people and MediaPipe selfie segmentation cuts each one out of its box. Small/far people are
unreliable, so label those by hand as a normal class with "grabcut": true instead.
usage: python people.py project.json [--min-area 0] [--foot-min-y 0.6]
  --min-area   drop connected blobs smaller than this many pixels (kills false positives)
  --foot-min-y a detection box must reach below this fraction of the frame height (people stand on the ground)"""
import sys, argparse, cv2, numpy as np
from common import load, W
ap = argparse.ArgumentParser(); ap.add_argument('project'); ap.add_argument('--min-area', type=int, default=0); ap.add_argument('--foot-min-y', type=float, default=0.6)
a = ap.parse_args(); P = load(a.project)
try:
    import mediapipe as mp
except ImportError:
    sys.exit('mediapipe missing: pip install "mediapipe==0.10.14" --break-system-packages  (the legacy solutions API with bundled models is required)')
fr = np.load(W(P, 'frames.npy'), mmap_mode='r'); N, S, Wd = fr.shape[:3]
hog = cv2.HOGDescriptor(); hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
sseg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)
pose = mp.solutions.pose.Pose(model_complexity=1, enable_segmentation=True, min_detection_confidence=0.4)
out = np.zeros((N, S, Wd), bool); ema = None
for i in range(N):
    top = np.ascontiguousarray(fr[i]); M = np.zeros((S, Wd), np.float32)
    pm = pose.process(cv2.cvtColor(top, cv2.COLOR_BGR2RGB)).segmentation_mask
    if pm is not None: M = np.maximum(M, pm)
    big = cv2.resize(top, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    r, w = hog.detectMultiScale(big, winStride=(8, 8), padding=(8, 8), scale=1.05, hitThreshold=0.3)
    idx = cv2.dnn.NMSBoxes([list(map(int, b)) for b in r], [float(x) for x in w], 0.3, 0.4) if len(r) else []
    for j in np.array(idx).flatten():
        x, y, bw, bh = [int(v / 2) for v in r[j]]
        x0, y0, x1, y1 = max(0, x - bw // 6), max(0, y), min(Wd, x + bw + bw // 6), min(S, y + bh)
        if y1 < a.foot_min_y * S or x1 - x0 < 8: continue
        c = cv2.resize(top[y0:y1, x0:x1], (256, 256), interpolation=cv2.INTER_CUBIC)
        m = cv2.resize(sseg.process(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)).segmentation_mask, (x1 - x0, y1 - y0))
        M[y0:y1, x0:x1] = np.maximum(M[y0:y1, x0:x1], m)
    ema = M if ema is None else 0.4 * ema + 0.6 * M
    b = (ema > 0.5).astype(np.uint8)
    if a.min_area:
        n, lb, st, _ = cv2.connectedComponentsWithStats(b)
        for j in range(1, n):
            if st[j, 4] < a.min_area: b[lb == j] = 0
    out[i] = b > 0
np.save(W(P, 'people.npy'), out); print('people.npy written, mean share %.2f%%' % (out.mean() * 100))
