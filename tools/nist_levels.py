"""Levels of argon for the `ionization` entry of mpdProperties, from the NIST Atomic Spectra Database.
Usage: nist_levels.py [folder]   reads <folder>/I.tsv to VIII.tsv, which are downloaded if they are missing.
The levels J of each term are joined into one level with the sum of their weights g = 2J+1 and their mean energy, weighted with g.
Terms above the energies TOP are left out. The last list is the closed shell of Ar8+. The script also prints how far the sums of states are from those of all levels up to TOP."""
import csv, math, os, re, sys, urllib.parse, urllib.request
STAGES = 'I II III IV V VI VII VIII'.split(); TOP = (14.85, 18.60, 20.40, 35.72, 40.43, 46.85, 46.07, 41.40)      # eV
URL = 'https://physics.nist.gov/cgi-bin/ASD/energy1.pl?'
def read(folder, s):
    f = os.path.join(folder, s + '.tsv')
    if not os.path.exists(f):
        q = dict(spectrum='Ar ' + s, units=1, format=3, output=0, page_size=15, multiplet_ordered=0, conf_out='on', term_out='on', level_out='on', j_out='on', g_out='on', temp='', submit='Retrieve Data')
        os.makedirs(folder, exist_ok=True); open(f, 'wb').write(urllib.request.urlopen(URL + urllib.parse.urlencode(q), timeout=60).read())
    num = lambda x: float(re.sub(r'[^\d.]', '', x)); L = []
    for r in csv.DictReader(open(f), delimiter='\t'):
        try: L.append(((r['Configuration'], r['Term']), num(r['Level (eV)']), num(r['g'])))
        except (ValueError, TypeError, KeyError): pass
    return L
def terms(L, top):
    t = {}
    for k, v, g in L:
        if v <= top: t.setdefault(k, []).append((v, g))
    return sorted((round(sum(v*g for v, g in q)/sum(g for _, g in q), 3), round(sum(g for _, g in q))) for q in t.values())
if __name__ == '__main__':
    folder = sys.argv[1] if len(sys.argv) > 1 else 'nist_argon'; out = []
    for s, top in zip(STAGES, TOP):
        L = read(folder, s); t = terms(L, top); out.append(t); Q = lambda L, T: sum(g*math.exp(-v/T) for v, g in L)
        print(f'Ar {s:5} {len(t):3} terms, ground {t[0]}, largest error of the sum of states from 0.5 to 10 eV: {max(abs(Q(t, T/10)/Q([q[1:] for q in L if q[1] <= top], T/10) - 1) for T in range(5, 101)):.1e}', file=sys.stderr)
    print('levels (\n' + '\n'.join(' (' + ''.join(f'({v:g} {g})' for v, g in t) + ')' for t in out + [[(0, 1)]]) + ')')
