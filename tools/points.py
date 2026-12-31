"""Grid points (0.25 degrees) that have a city close by. Run once; writes tools/points.txt."""
import gzip, sys
seen = set()
for l in gzip.decompress(open(sys.argv[1], 'rb').read()).decode().split('\n'):
    p = l.split('\t')
    seen.add((round(float(p[3]) * 4) / 4, (round(float(p[4]) * 4) / 4 + 180) % 360 - 180))
open('tools/points.txt', 'w').write('\n'.join(f'{a:g},{o:g}' for a, o in sorted(seen)))
print(len(seen))
