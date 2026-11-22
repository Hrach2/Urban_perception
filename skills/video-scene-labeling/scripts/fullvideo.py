"""Full-video steps 3 to 5. Splits a long clip into parts that fit the time and disk limits, runs each part
through the normal scripts, and joins the results.

  python fullvideo.py build SHEETS_DIR RUN_DIR [--part-seconds 40]
      Merges SHEETS_DIR/labels_*.json, checks that every keyframe in meta.json is labelled, and writes
      RUN_DIR/partN.json. Neighbouring parts share one keyframe so the tracking is continuous.
  python fullvideo.py part RUN_DIR N --stage prep|segment|finish|clean|tags [--from A]
      prep     cut frames, optical flow, tracked masks              (about 1.5 min per 600 frames at 256 px)
      segment  class map for every frame; add --from A to resume after a timeout       (about 4 min)
      finish   split.py, lights.py, export_labels.py, then keeps cmN.npy, sharesN.csv, labN/ and deletes the
               bulky work folder
      clean    video with coloured masks and thin glowing outlines, no text             (about 8 min)
      tags     the same with a name tag on every class and a colour legend              (about 9 min)
      clean and tags can run before or after each other but both need cmN.npy, so run them after finish.
  python fullvideo.py merge RUN_DIR OUT_PREFIX
      Joins the parts into OUT_PREFIX_segmented.mp4, _segmented_with_labels.mp4 (when tags were rendered),
      _labels.csv, _keyframes.csv, _shares.csv and _masks.npz (class map of every frame plus the class names).
Run one stage per shell call and never two at once: parallel runs take longer in total and can hang the sandbox."""
import sys, os, json, glob, csv, subprocess, argparse, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); py = lambda *x: subprocess.run([sys.executable, os.path.join(HERE, x[0]), *map(str, x[1:])], check=True)
ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
b = sub.add_parser('build'); b.add_argument('sheets'); b.add_argument('run'); b.add_argument('--part-seconds', type=float, default=40); b.add_argument('--classes', default=None)
p = sub.add_parser('part'); p.add_argument('run'); p.add_argument('n', type=int); p.add_argument('--stage', required=True, choices=['prep', 'segment', 'finish', 'clean', 'tags']); p.add_argument('--from', dest='a', type=int, default=0); p.add_argument('--every', type=int, default=5)
m = sub.add_parser('merge'); m.add_argument('run'); m.add_argument('prefix')
a = ap.parse_args()

if a.cmd == 'build':
    M = json.load(open(os.path.join(a.sheets, 'meta.json'))); cj = json.load(open(a.classes or os.path.join(a.sheets, 'classes.json')))
    hand = [c['name'] for c in cj['classes'] if not c.get('auto_only')]; K = {}
    for f in sorted(glob.glob(os.path.join(a.sheets, 'labels_*.json'))):
        for k, v in json.load(open(f)).items():
            if int(k) in K: print('warning: keyframe', k, 'labelled twice, keeping', os.path.basename(f))
            K[int(k)] = v
    miss = [k for k in M['keyframes'] if k not in K]
    if miss: sys.exit(f'missing labels for keyframes {miss}: label them before building')
    C = [{k: v for k, v in c.items() if k != 'auto_only'} for c in cj['classes']]
    step = M['step']; per = max(step, int(round(a.part_seconds * M['fps'] / step)) * step); last = M['keyframes'][-1]
    bounds = list(range(0, last, per)) + [last]
    if len(bounds) > 2 and bounds[-1] - bounds[-2] < 3 * step: bounds.pop(-2)   # do not leave a tiny last part
    os.makedirs(a.run, exist_ok=True)
    for n in range(len(bounds) - 1):
        s, e = bounds[n], bounds[n + 1]
        kf = {str(k - s): {c: K[k].get(c, []) for c in hand} for k in K if s <= k <= e}
        json.dump(dict(video=M['video'], workdir=f'work{n}', start_frame=s, frames=e - s + 1, keyframe_step=10 ** 6, classes=C, auto=cj.get('auto', {}), keyframes=kf),
                  open(os.path.join(a.run, f'part{n}.json'), 'w'))
        print(f'part {n}: frames {s}..{e} ({(e - s) / M["fps"]:.0f} s), {len(kf)} keyframes')
    json.dump(dict(bounds=bounds, fps=M['fps']), open(os.path.join(a.run, 'parts.json'), 'w'))

elif a.cmd == 'part':
    R, n = a.run, a.n; pj = os.path.join(R, f'part{n}.json'); wk = os.path.join(R, f'work{n}'); cm = os.path.join(R, f'cm{n}.npy')
    if a.stage == 'prep': py('prep.py', pj); py('segment.py', pj, '--to', 0)
    elif a.stage == 'segment': py('segment.py', pj, '--from', a.a)
    elif a.stage == 'finish':
        P = json.load(open(pj))
        if P.get('auto', {}).get('split'): py('split.py', pj)
        if P.get('auto', {}).get('lights'): py('lights.py', pj)
        py('export_labels.py', pj, '--every', a.every, '--min-area', 15, '--out', os.path.join(R, f'lab{n}'))
        shutil.copy(os.path.join(wk, 'CM.npy'), cm); shutil.copy(os.path.join(wk, 'shares.csv'), os.path.join(R, f'shares{n}.csv'))
        shutil.rmtree(wk); print('kept', cm, 'and removed', wk)
    else:
        if not os.path.exists(os.path.join(wk, 'CM.npy')):   # overlay.py reads work/CM.npy: put the kept map back
            os.makedirs(wk, exist_ok=True); shutil.copy(cm, os.path.join(wk, 'CM.npy'))
        extra = ['--tags', '--legend'] if a.stage == 'tags' else []
        py('overlay.py', pj, os.path.join(R, f'{a.stage}{n}.mp4'), *extra, '--from', 1 if n > 0 else 0)   # parts share a frame: drop it

else:
    R = a.run; B = json.load(open(os.path.join(R, 'parts.json'))); bounds, fps = B['bounds'], B['fps']; nP = len(bounds) - 1
    def join(kind, out):
        parts = [os.path.join(R, f'{kind}{n}.mp4') for n in range(nP)]
        if not all(os.path.exists(x) for x in parts): print(f'skipping {out}: not every part has a {kind} render'); return
        lst = out + '.txt'; open(lst, 'w').write(''.join(f"file '{os.path.abspath(x)}'\n" for x in parts))
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], check=True); os.remove(lst); print('wrote', out)
    join('clean', a.prefix + '_segmented.mp4'); join('tags', a.prefix + '_segmented_with_labels.mp4')
    for name in ('labels', 'keyframes'):
        seen = set(); rows = 0
        with open(f'{a.prefix}_{name}.csv', 'w', newline='') as fo:
            w = None
            for n in range(nP):
                r = csv.reader(open(os.path.join(R, f'lab{n}', f'{name}.csv'))); h = next(r); new = set()
                if w is None: w = csv.writer(fo); w.writerow(h)
                for row in r:
                    if row[0] in seen: continue
                    new.add(row[0]); w.writerow(row); rows += 1
                seen |= new
        print(f'wrote {a.prefix}_{name}.csv ({rows} rows, {len(seen)} frames)')
    with open(a.prefix + '_shares.csv', 'w', newline='') as fo:
        w = None; rows = 0
        for n in range(nP):
            r = csv.reader(open(os.path.join(R, f'shares{n}.csv'))); h = next(r)
            if w is None: w = csv.writer(fo); w.writerow(['frame', 'time_s'] + h[1:])
            for row in r:
                if n > 0 and row[0] == '0': continue
                g = int(row[0]) + bounds[n]; w.writerow([g, f'{g / fps:.3f}'] + row[1:]); rows += 1
    print(f'wrote {a.prefix}_shares.csv ({rows} frames)')
    cms = [np.load(os.path.join(R, f'cm{n}.npy'), mmap_mode='r') for n in range(nP)]
    full = np.concatenate([c if n == 0 else c[1:] for n, c in enumerate(cms)])
    names = [c['name'] for c in json.load(open(os.path.join(R, 'part0.json')))['classes']]
    np.savez_compressed(a.prefix + '_masks.npz', class_map=full, classes=np.array(names), fps=fps)
    print(f'wrote {a.prefix}_masks.npz {full.shape} (uint8 class index per pixel, 255 = unclassified)')
