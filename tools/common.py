"""Shared by the weather and the air job."""
import math, os, time, urllib.error, urllib.request
import eccodes, numpy as np


def get(url, rng=None):
    for n in range(4):
        try:
            r = urllib.request.Request(url, headers={'Range': 'bytes=%s' % rng} if rng else {})
            return urllib.request.urlopen(r, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
        except Exception:
            pass
        time.sleep(2 * (n + 1))
    return None


def decode(b):
    m = eccodes.codes_new_from_message(b)
    v = eccodes.codes_get_values(m)
    eccodes.codes_release(m)
    if v.size != 1440 * 721: raise ValueError('unexpected grid')
    return v


def points():
    pts = [tuple(map(float, l.split(','))) for l in open(os.path.join(os.path.dirname(__file__), 'points.txt'))]
    return pts, np.array([round((90 - a) * 4) * 1440 + round((o % 360) * 4) for a, o in pts])


def tiles(pts):
    out = {}
    for i, (a, o) in enumerate(pts): out.setdefault((math.floor(a / 10) * 10, math.floor(o / 10) * 10), []).append(i)
    return out
