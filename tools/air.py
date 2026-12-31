"""Pollution and dust near cities, in small files.

Two sources, and the worse one counts: models tend to miss part of the pollution inside big cities.
- SILAM by the Finnish Meteorological Institute, CC BY 4.0
- GEFS-Aerosols by NOAA, public domain
"""
import concurrent.futures as cf, datetime as dt, math, os, re, struct, sys, tempfile
import h5py, numpy as np
from common import decode, get, points, tiles

OUT = sys.argv[1]
SILAM = 'https://fmi-opendata-silam-surface-netcdf.s3.eu-west-1.amazonaws.com/global/{d}/silam_glob_v6_1_{d}_{v}_d{n}.nc'
GEFS = 'https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d}/{h}/chem/pgrb2ap25/gefs.chem.t{h}z.a2d_0p25.f{f:03d}.grib2'
STEP, COUNT = 3, 40
WANT = {'pm25': ':PMTF:surface:.*Total aerosol', 'pm10': ':PMTC:surface:.*Total aerosol', 'dust': ':PMTC:surface:.*Dust dry'}


def silam(d, v, n, pts):
    raw = get(SILAM.format(d=d, v=v, n=n))
    if raw is None: return None
    with tempfile.NamedTemporaryFile(suffix='.nc') as t:
        t.write(raw); t.flush(); del raw
        with h5py.File(t.name) as f:
            base = dt.datetime.strptime(f['time'].attrs['units'].decode().replace('seconds since ', '')[:19], '%Y-%m-%d %H:%M:%S').replace(tzinfo=dt.timezone.utc)
            times = [int(base.timestamp()) + int(x) for x in f['time'][:]]
            la, lo = f['lat'][:], f['lon'][:]
            i = np.array([int(np.abs(la - p[0]).argmin()) for p in pts]); j = np.array([int(np.abs(lo - p[1]).argmin()) for p in pts])
            return times, np.stack([np.clip(f[v][k][i, j], 0, None) for k in range(len(times))])


def gefs(d, h, f, idx):
    url = GEFS.format(d=d, h=h, f=f)
    lines = get(url + '.idx').decode().strip().split('\n')
    pos = [int(l.split(':')[1]) for l in lines]
    out = {}
    for k, w in WANT.items():
        i = next(i for i, l in enumerate(lines) if re.search(w, l))
        out[k] = np.clip(decode(get(url, f"{pos[i]}-{pos[i + 1] - 1 if i + 1 < len(pos) else ''}"))[idx], 0, None)
    return f, out


def main():
    pts, idx = points()
    now = dt.datetime.now(dt.timezone.utc)
    for back in range(3):
        d = (now - dt.timedelta(days=back)).strftime('%Y%m%d')
        if get(SILAM.format(d=d, v='PM10', n=4), '0-9') is not None: break
    else: raise SystemExit('no air data')
    for back in range(6):
        g = now - dt.timedelta(hours=6 * back); g = g.replace(hour=g.hour // 6 * 6, minute=0, second=0, microsecond=0)
        gd, gh = g.strftime('%Y%m%d'), g.strftime('%H')
        if get(GEFS.format(d=gd, h=gh, f=120) + '.idx') is not None: break
    else: g = None
    stamp, key = os.path.join(OUT, 'air.txt'), f'{d} {g:%Y%m%d%H}' if g else d
    if os.path.exists(stamp) and open(stamp).read() == key: print('already have air', key); return
    hours = {}
    with cf.ThreadPoolExecutor(3) as ex:
        for v, r in ex.map(lambda a: (a[0], silam(d, a[0], a[1], pts)), [(v, n) for n in range(5) for v in ('PM25', 'PM10')]):
            if r:
                for t, x in zip(*r): hours.setdefault(t, {})[v] = x
    t0 = min(hours); t0 = t0 - t0 % (STEP * 3600)
    F = {k: np.zeros((COUNT, len(pts))) for k in WANT}
    for s in range(COUNT):
        h = [hours[t] for t in range(t0 + s * STEP * 3600, t0 + (s + 1) * STEP * 3600, 3600) if t in hours and len(hours[t]) == 2]
        # Missing hours stay unknown instead of looking like clean air.
        if not h: F['pm25'][s] = F['pm10'][s] = F['dust'][s] = np.nan; continue
        F['pm25'][s] = np.mean([x['PM25'] for x in h], 0); F['pm10'][s] = np.mean([x['PM10'] for x in h], 0)
        F['dust'][s] = np.clip(F['pm10'][s] - F['pm25'][s], 0, None)
    if g:
        with cf.ThreadPoolExecutor(8) as ex:
            for f, r in ex.map(lambda f: gefs(gd, gh, f, idx), range(0, 121, 3)):
                s = (int(g.timestamp()) + f * 3600 - t0) // (STEP * 3600)
                if 0 <= s < COUNT:
                    for k in r: F[k][s] = np.fmax(F[k][s], r[k])
    assert np.nanmax(F['pm25']) < 20000 and np.nanmedian(F['pm25']) > 0.5
    for (a, o), l in tiles(pts).items():
        b = struct.pack('<4sIBBH', b'AIR1', t0, STEP, COUNT, len(l))
        for i in l:
            b += struct.pack('<hh', round(pts[i][0] * 100), round(pts[i][1] * 100))
            for k in ('pm25', 'pm10', 'dust'): b += np.where(np.isnan(F[k][:, i]), 65535, np.clip(np.rint(np.nan_to_num(F[k][:, i])), 0, 65000)).astype('<u2').tobytes()
        open(os.path.join(OUT, f'air_{a}_{o}.bin'), 'wb').write(b)
    open(stamp, 'w').write(key)
    print('air', key, 'from', dt.datetime.fromtimestamp(t0, dt.timezone.utc))


main()
