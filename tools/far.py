"""Up to 34 days ahead from NOAA's ensemble forecast GEFS (public domain): 30 forecasts that start slightly different.

far_<tile>.bin: 'FAR1', first day (days since 1970), number of days, number of points, then for every point its place
and for every local day: warmest and coldest (degrees), chance of rain (percent, 255 = unknown), clouds (percent) and how
many of the 30 forecasts are within three degrees of the average (percent).
"""
import concurrent.futures as cf, datetime as dt, math, os, struct, sys
import eccodes, numpy as np
from common import get, points, tiles

BASE = 'https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d}/00/atmos/pgrb2ap5/{m}.t00z.pgrb2a.0p50.f{f:03d}'
LAST, DAYS, MEMBERS, RAIN_FROM = 840, 35, 30, 8
OUT = sys.argv[1]


def fields(d, m, f, want):
    url = BASE.format(d=d, m=m, f=f)
    raw = get(url + '.idx')
    if raw is None: raise RuntimeError('missing ' + url)
    lines = raw.decode().strip().split('\n')
    pos = [int(l.split(':')[1]) for l in lines]
    out = {}
    for k, w in want.items():
        i = next(i for i, l in enumerate(lines) if w in l)
        g = eccodes.codes_new_from_message(get(url, f"{pos[i]}-{pos[i + 1] - 1 if i + 1 < len(pos) else ''}"))
        v = eccodes.codes_get_values(g); eccodes.codes_release(g)
        if v.size != 720 * 361: raise ValueError('unexpected grid')
        out[k] = v.reshape(361, 720)
    return out


def main():
    now = dt.datetime.now(dt.timezone.utc)
    for back in range(5):
        day = (now - dt.timedelta(days=back)).date(); d = day.strftime('%Y%m%d')
        if all(get(BASE.format(d=d, m=m, f=LAST) + '.idx') for m in ('geavg', 'gespr', 'gep30')): break
    else: raise SystemExit('no long forecast')
    stamp = os.path.join(OUT, 'far.txt')
    if os.path.exists(stamp) and open(stamp).read() == d: print('already have far', d); return
    pts, _ = points()
    la = np.array([p[0] for p in pts]); lo = np.array([p[1] for p in pts])
    # The grid is half a degree; a point in between takes its two or four neighbours.
    y, x = (90 - la) * 2, (lo % 360) * 2
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int); fy, fx = y - y0, x - x0
    y1, x1 = np.minimum(y0 + 1, 360), (x0 + 1) % 720
    def at(v): return (v[y0, x0] * (1 - fy) + v[y1, x0] * fy) * (1 - fx) + (v[y0, x1] * (1 - fy) + v[y1, x1] * fy) * fx
    # Six-hour blocks belong to the local day that their middle falls in.
    shift = np.rint(lo / 15).astype(int)
    hi = np.full((DAYS + 3, len(pts)), -999.0); low = np.full_like(hi, 999.0); cl = np.zeros_like(hi); sp = np.zeros_like(hi); n = np.zeros_like(hi)
    rows = np.arange(len(pts))
    def mean(f):
        a = fields(d, 'geavg', f, {'x': ':TMAX:2 m', 'n': ':TMIN:2 m', 'c': ':TCDC:entire atmosphere:'})
        s = fields(d, 'gespr', f, {'x': ':TMAX:2 m'})
        return f, at(a['x']) - 273.15, at(a['n']) - 273.15, at(a['c']), at(s['x'])
    rain = np.zeros((MEMBERS, DAYS + 3, len(pts)), 'f4')
    def member(a):
        m, f = a
        return m, f, at(fields(d, f'gep{m + 1:02d}', f, {'p': ':APCP:surface:'})['p'])
    def when(f): return np.floor_divide(f - 3 + shift, 24) + 1
    with cf.ThreadPoolExecutor(24) as ex:
        for f, a, b, c, s in ex.map(mean, range(6, LAST + 1, 6)):
            k = when(f); hi[k, rows] = np.maximum(hi[k, rows], a); low[k, rows] = np.minimum(low[k, rows], b); cl[k, rows] += c; sp[k, rows] += s; n[k, rows] += 1
        lost = 0
        for m, f, p in ex.map(member, [(m, f) for m in range(MEMBERS) for f in range(RAIN_FROM * 24 - 12, LAST + 1, 6)]):
            rain[m, when(f), rows] += p
    chance = (rain >= 1).mean(0) * 100
    cl /= np.maximum(n, 1); sp = np.maximum(sp / np.maximum(n, 1), 0.3)
    near = np.vectorize(lambda s: math.erf(3 / (s * math.sqrt(2))) * 100)(np.round(sp, 1))
    # Rows 0 and the last are cut days. Row 1 is the day of the run.
    first = (day - dt.date(1970, 1, 1)).days
    assert (n[2:DAYS] >= 4).all() and -95 < low[2:DAYS].min() and hi[2:DAYS].max() < 65
    for (a, o), l in tiles(pts).items():
        b = struct.pack('<4sIBBH', b'FAR1', first + 1, DAYS - 2, 0, len(l))
        for i in l:
            b += struct.pack('<hh', round(pts[i][0] * 100), round(pts[i][1] * 100))
            for k in range(2, DAYS):
                b += struct.pack('<bbBBB', round(hi[k, i]), round(low[k, i]), round(chance[k, i]) if k > RAIN_FROM + 1 else 255, min(100, round(cl[k, i])), round(near[k, i]))
        open(os.path.join(OUT, f'far_{a}_{o}.bin'), 'wb').write(b)
    open(stamp, 'w').write(d)
    print('far', d, 'points', len(pts), 'days', DAYS - 2)


main()
