"""Shared helpers: project loading, class table, polygons."""
import json, os, sys
import numpy as np

def load(path):
    P = json.load(open(path))
    P['_dir'] = os.path.dirname(os.path.abspath(path))
    P['_work'] = os.path.join(P['_dir'], P.get('workdir', 'work'))
    os.makedirs(P['_work'], exist_ok=True)
    v = P['video']
    P['_video'] = v if os.path.isabs(v) else os.path.join(P['_dir'], v)
    for i, c in enumerate(P['classes']):
        c['_i'] = i
        c.setdefault('layer', 0); c.setdefault('grabcut', False)
        c.setdefault('flow_sigma', 4); c.setdefault('keep_raw', False); c.setdefault('extend_down', 0)
    P['_idx'] = {c['name']: c['_i'] for c in P['classes']}
    return P

def W(P, name): return os.path.join(P['_work'], name)

def poly(item):
    """A polygon is [[x,y],...]; a box is [x0,y0,x1,y1]."""
    if len(item) == 4 and not isinstance(item[0], (list, tuple)):
        x0, y0, x1, y1 = item
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.int32)
    return np.array(item, np.int32)

def bgr(c): return [c['color'][2], c['color'][1], c['color'][0]]

def font(weight, size):
    from PIL import ImageFont
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, '..', 'assets', 'fonts', f'Poppins-{weight}.ttf'),
              '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if weight == 'Bold' else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if os.path.exists(p): return ImageFont.truetype(p, int(size))
    return ImageFont.load_default()
