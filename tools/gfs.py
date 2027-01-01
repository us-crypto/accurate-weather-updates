"""Fetches the NOAA GFS forecast (public domain) and writes small files with temperature and rain near cities.

After the points come 'MORE', the number of past blocks and of cloud values, and for every point the rain of the
last blocks (oldest first, tenths of a millimetre) and the cloud cover every six hours (percent). Then 'WIND' and for every
point the wind of the same past blocks (fifths of a metre per second). Older apps ignore it.
"""
import concurrent.futures as cf, datetime as dt, os, struct, sys
import numpy as np
from common import decode, get, points, tiles

BASE = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d}/{h}/atmos/gfs.t{h}z.pgrb2.0p25.f{f:03d}'
STEP, COUNT = 3, 120
PAST = 12  # six-hour blocks of rain that already fell before the run: it washes the smoke out of the air
OUT = sys.argv[1]


def run():
    now = dt.datetime.now(dt.timezone.utc)
    t = now.replace(hour=now.hour // 6 * 6, minute=0, second=0, microsecond=0)
    for _ in range(6):
        d, h = t.strftime('%Y%m%d'), t.strftime('%H')
        if get(BASE.format(d=d, h=h, f=STEP * COUNT) + '.idx'): return t, d, h
        t -= dt.timedelta(hours=6)
    raise SystemExit('no complete run found')


def step(d, h, f, idx):
    url = BASE.format(d=d, h=h, f=f)
    lines = get(url + '.idx').decode().strip().split('\n')
    pos = [int(l.split(':')[1]) for l in lines]
    first = (f - 1) // 6 * 6
    want = {'t': ':TMP:2 m above ground:', 'p': f':APCP:surface:{first}-{f} hour acc'}
    if f % 6 == 0: want['c'] = ':TCDC:entire atmosphere:%d hour fcst:' % f
    res = {}
    for k, w in want.items():
        i = next(i for i, l in enumerate(lines) if w in l)
        end = pos[i + 1] - 1 if i + 1 < len(pos) else ''
        res[k] = decode(get(url, f'{pos[i]}-{end}'))[idx]
    return f, res['t'] - 273.15, res['p'], res.get('c')


def fallen(t, n, idx):
    """Rain and wind in the n-th six hours before the run, from the short forecast made right before it."""
    b = t - dt.timedelta(hours=6 * n)
    url = BASE.format(d=b.strftime('%Y%m%d'), h=b.strftime('%H'), f=6)
    try:
        lines = get(url + '.idx').decode().strip().split('\n')
        pos = [int(l.split(':')[1]) for l in lines]
        def one(w):
            i = next(i for i, l in enumerate(lines) if w in l)
            return decode(get(url, f'{pos[i]}-{pos[i + 1] - 1}'))[idx]
        return one(':APCP:surface:0-6 hour acc'), np.hypot(one(':UGRD:10 m above ground:'), one(':VGRD:10 m above ground:'))
    except Exception as e:
        # Windy and unknown: then the app never claims that smoke has gathered.
        print('no past for block', n, e)
        return np.zeros(len(idx)), np.full(len(idx), 20.0)


def main():
    t, d, h = run()
    stamp = os.path.join(OUT, 'run.txt')
    key = str(int(t.timestamp()))
    if os.path.exists(stamp) and open(stamp).read().strip() == key + ' 3':
        print('already have', key); return
    pts, idx = points()
    T = np.zeros((COUNT, len(pts))); A = np.zeros_like(T); C = np.zeros((COUNT // 2, len(pts)))
    with cf.ThreadPoolExecutor(8) as ex:
        past = list(ex.map(lambda n: fallen(t, n, idx), range(PAST, 0, -1)))
        W, V = np.stack([x[0] for x in past]), np.stack([x[1] for x in past])
        for f, a, b, c in ex.map(lambda n: step(d, h, (n + 1) * STEP, idx), range(COUNT)):
            T[f // STEP - 1], A[f // STEP - 1] = a, b
            if c is not None: C[f // 6 - 1] = c
    # Rain adds up over six hours, so the second half of each block minus the first gives its own three hours.
    R = A.copy(); R[1::2] = A[1::2] - A[0::2]; R = np.clip(R, 0, None)
    assert -90 < T.min() and T.max() < 65 and R.max() < 600
    os.makedirs(OUT, exist_ok=True)
    for (a, o), l in tiles(pts).items():
        b = struct.pack('<4sIBBH', b'GFS1', int(key), STEP, COUNT, len(l))
        for i in l:
            b += struct.pack('<hh', round(pts[i][0] * 100), round(pts[i][1] * 100))
            b += np.rint(T[:, i] * 10).astype('<i2').tobytes() + np.clip(np.rint(R[:, i] * 10), 0, 255).astype('u1').tobytes()
        b += b'MORE' + bytes([PAST, COUNT // 2])
        for i in l:
            b += np.clip(np.rint(W[:, i] * 10), 0, 255).astype('u1').tobytes() + np.clip(np.rint(C[:, i]), 0, 100).astype('u1').tobytes()
        b += b'WIND'
        for i in l: b += np.clip(np.rint(V[:, i] * 5), 0, 255).astype('u1').tobytes()
        open(os.path.join(OUT, f'{a}_{o}.bin'), 'wb').write(b)
    open(stamp, 'w').write(key + ' 3')
    print('run', d, h, 'points', len(pts), 'max rain', R.max())


main()
