#!/usr/bin/env python3
"""A whole MPD thruster case from one file, case.yaml.

    mpdcase.py new mycase                  a commented case.yaml to start from (or: new mycase --like flared, a copy of an example)
    mpdcase.py check mycase/case.yaml      mesh.png, the mesh with every boundary labeled
    mpdcase.py setup mycase/case.yaml      writes the OpenFOAM input files of every stage next to case.yaml, without running them
    mpdcase.py run mycase/case.yaml        sets up and runs: steady state, then the sweep in current if the file has one
    mpdcase.py run mycase/case.yaml --current 15kA --mdot 3g/s --model full --refine 1.5 --np 8 --out fine      changes without editing the file

Results: result.txt, sweep.csv and result.png. The entries of case.yaml are described in README.md. Quantities take units, 0.95cm, 12kA, 6g/s, 0.06eV,
and a bare number is in SI units. Needs Python 3.8 or newer with numpy, scipy, matplotlib and yaml, and blockMesh, decomposePar and mpdFoam on the path."""
import argparse, os, re, shutil, subprocess, sys
from multiprocessing import Process
import numpy as np

EV, KB, M_AR, QE, ME, MU0 = 11604.5, 1.380649e-23, 6.6335e-26, 1.602177e-19, 9.10938e-31, 4e-7*np.pi
HALF = np.tan(np.radians(2.5)); FULL = np.pi/HALF            # wedge of 5 degrees, and the factor from the wedge to the full circle
# Ionization potentials, and mean energies (eV) and weights g = sum of 2J+1 of the terms of argon, NIST Atomic Spectra Database 5.12, written by tools/nist_levels.py
ARGON = """ionization { potentials (15.760 27.630 40.735 59.58 74.84 91.29 124.41 143.46); levels (
 ((0 1)(11.577 8)(11.802 4)(12.999 4)(13.084 12)(13.165 8)(13.295 8)(13.366 4)(13.859 4)(13.994 16)(13.997 8)(14.076 8)(14.084 12)(14.227 12)(14.252 4)(14.26 8)(14.492 4)(14.502 12)(14.527 8)(14.685 8)(14.7 4)(14.707 4)(14.743 5)(14.767 16)(14.818 12)(14.842 8))
 ((0.059 6)(13.48 2)(16.425 20)(16.707 12)(17.182 6)(17.693 28)(18.021 6)(18.305 12)(18.443 10)(18.496 8))
 ((0.068 9)(1.737 5)(4.124 1)(14.172 9)(17.856 3)(17.965 24)(19.458 15)(20.067 1)(20.231 21))
 ((0 4)(2.625 10)(4.336 6)(14.646 12)(18.098 10)(20.671 6)(22.048 2)(22.508 28)(23.32 20)(25.766 18)(27.413 12)(27.687 6)(27.969 10)(29.61 10)(30.586 14)(31.16 12)(31.855 6)(33.197 10)(35.569 20))
 ((0.171 9)(2.021 5)(4.701 1)(10.428 5)(15.092 15)(17.578 9)(19.12 5)(23.748 3)(24.221 3)(27.02 9)(27.502 5)(27.839 15)(30.417 7)(31.262 3)(32.856 9)(34.532 5)(36.835 9)(37.355 3)(40.278 1))
 ((0.182 6)(12.577 12)(16.432 10)(21.053 2)(22.703 6)(27.107 10)(32.26 10)(33.539 4)(36.463 6)(39.271 12)(39.641 20)(40.787 10)(42.44 2)(42.814 14)(46.576 4)(46.696 14))
 ((0 1)(14.227 9)(21.167 3)(32.825 5)(33.682 9)(39.268 1)(40.191 15)(45.911 5))
 ((0 2)(17.594 6)(41.249 10))
 ((0 1)) ); }"""
LIMITERS = ('vanLeer', 'vanAlbada', 'minmod', 'MC', 'superbee', 'venkatakrishnan', 'smooth')      # the first three converged for the benchmark thruster
STANDARD = 'transverseResistivity 1; '                       # Braginskii's dependence of the resistivity on the magnetization
LOCAL = 'coulombLogarithm { reference 7; } '                 # local Coulomb logarithm
WAVES = 'anomalousResistivity { threshold 1.5; width 0.3; maxHall 11; ionizationRange (0.02 0.1); } '      # Choueiri 1999, not in weakly ionized gas
HEAD = 'FoamFile { version 2.0; format ascii; class dictionary; object %s; }\n'

TEMPLATE = '''# Self-field MPD thruster with argon. Edit, then run:   python3 mpdcase.py run case.yaml
# Lengths are measured from the backplate (x = 0) and from the axis (r = 0). Every entry is described in README.md.
#
#        chamber wall     anode (outerRadius)
#      |-----------------+######+
#      |  chamber        |######|  face            plume
#      |                 +------+                              x ->
#  inlet ->        bore (profile)
#      |==================================) cathode
#      - - - - - - - - - - - - - - - - - - - - - - - - - axis

geometry:
  cathode: {radius: 0.95cm, length: 10cm}
  anode:
    profile: [[0cm, 5cm], [20cm, 5cm]]    # inner surface as points [x, r]: from where the anode starts to the exit plane
    outerRadius: 7cm                      # of the downstream face
    conductingTo: face                    # face (all of it), bore (insulated face), or the radius up to which the faces conduct, 5.6cm
  # chamber: {radius: 6.4cm}              # only if the anode starts downstream of the backplate: an insulated chamber in front of it
  plume: {length: 40cm, radius: 15cm}     # end of the computed domain
  inlets:                                 # rings in the backplate, share: part of the mass flow
    - {from: 0.95cm, to: 5cm, share: 1}

gas:
  mdot: 6g/s
  temperature: 0.06eV
  electronTemperature: 0.6eV              # leaves some free electrons in the injected gas

run:
  current: 12kA
  # sweep: [8kA, 20kA]                    # lowest and highest current of a sweep that starts from the steady state
  model: standard                         # standard, or full with the local Coulomb logarithm and the anomalous resistivity
  order: 1                                # order of the fluxes, 1 or 2. 1 is more robust near a current sheet
  # limiter: minmod                       # for order 2: minmod, vanAlbada or vanLeer
  np: 4

mesh:
  cell: 3.5mm
  lipCell: 1.2mm                          # at the downstream edge of the anode, where the field forms a sheet
  # nx, gx, nr, gr: cells and expansion ratios of the blocks along x and r, in place of the automatic ones (see check)

# foam: {hallForce: 0}                    # any other entry of constant/mpdProperties
'''

UNIT = dict(length=dict(m=1., cm=1e-2, mm=1e-3, um=1e-6), current=dict(A=1., kA=1e3), massflow={'kg/s': 1., 'g/s': 1e-3, 'mg/s': 1e-6}, temperature=dict(K=1., eV=EV))
def quantity(v, kind, to, where=''):      # '12kA' in units of to. A bare number is in SI units
    m = re.fullmatch(r'\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(\S*)\s*', str(v)); u = UNIT[kind]
    if not m or (m[2] and m[2] not in u): sys.exit(f'Check the case file: {where} is {v!r}, which is not a {kind} in {", ".join(u)}')
    x = float(m[1])*u.get(m[2], 1.)/u[to]; return float(f'{x:.12g}')
def load(path):
    '''case.yaml as the sections that Case takes, in cm, g/s, kA and eV.'''
    import yaml
    try: c = yaml.safe_load(open(path)) or {}
    except (OSError, yaml.YAMLError) as e: sys.exit(f'{path}: {e}')
    def part(d, name, keys, need=''):
        if not isinstance(d, dict): sys.exit(f'Check the case file: {name} has to be a section with entries')
        bad = set(d) - set(keys.split()); bad and sys.exit(f'Unknown entry in {name}: {", ".join(sorted(map(str, bad)))}. Possible: {", ".join(keys.split())}')
        lost = [k for k in need.split() if k not in d]; lost and sys.exit(f'The case file needs {", ".join(lost)} in {name}'); return d
    part(c, 'the file', 'geometry gas run mesh foam', 'geometry gas run'); g = part(c['geometry'], 'geometry', 'cathode anode chamber plume inlets', 'cathode anode plume inlets'); L = lambda v, w: quantity(v, 'length', 'cm', w); T = lambda v, w: quantity(v, 'temperature', 'eV', w); I = lambda v, w: quantity(v, 'current', 'kA', w)
    o = {n: {k: L(v, f'{n} {k}') for k, v in part(g[n], n, k_, k_).items()} for n, k_ in (('cathode', 'radius length'), ('plume', 'length radius'), ('chamber', 'radius')) if n in g}
    a = part(g['anode'], 'anode', 'profile outerRadius conductingTo', 'profile outerRadius'); o['anode'] = dict(profile=[[L(v, 'anode profile') for v in p] for p in a['profile']], outer_radius=L(a['outerRadius'], 'outerRadius')); t = a.get('conductingTo', 'face')
    if t != 'face': o['anode']['conducting_to'] = t if t == 'bore' else L(t, 'conductingTo')
    o['inlet'] = [dict(inner=L(q['from'], 'inlet from'), outer=L(q['to'], 'inlet to'), share=float(q.get('share', 1))) for q in g['inlets'] if part(q, 'inlets', 'name from to share', 'from to')]
    q = part(c['gas'], 'gas', 'species mdot temperature electronTemperature', 'mdot'); q.get('species', 'argon') == 'argon' or sys.exit('The only gas is argon'); o['gas'] = dict(mdot=quantity(q['mdot'], 'massflow', 'g/s', 'mdot'), **{n: T(q[k], k) for n, k in (('temperature', 'temperature'), ('electron_temperature', 'electronTemperature')) if k in q})
    r = part(c['run'], 'run', 'current sweep model order limiter np start', 'current'); o['run'] = {**{k: r[k] for k in ('model', 'order', 'limiter') if k in r}, 'current': I(r['current'], 'current')}
    if 'sweep' in r: o['run']['sweep'] = [I(v, 'sweep') for v in r['sweep']]
    if 'np' in r: o['run']['processes'] = int(r['np'])
    if 'start' in r: o['start'] = os.path.join(os.path.dirname(os.path.abspath(path)), str(r['start']))
    m = part(c.get('mesh') or {}, 'mesh', 'cell lipCell nx gx nr gr'); o['mesh'] = {**{k: m[k] for k in ('nx', 'gx', 'nr', 'gr') if k in m}, **{n: L(m[k], k) for n, k in (('size', 'cell'), ('lip_size', 'lipCell')) if k in m}}
    foam = lambda d: ' '.join(f'{k} {{ {foam(v)} }}' if isinstance(v, dict) else f'{k} {str(v).lower() if isinstance(v, bool) else v};' for k, v in d.items())
    if c.get('foam'): o['run']['options'] = foam(c['foam'])
    return o

class Case:
    """Geometry in blocks. Columns: the x of the anode profile, of the cathode tip and of the domain. Rows: axis, cathode, inlet edges, bore, then constant radii."""
    def __init__(self, c, refine=1.):
        cm = .01; need = lambda t, k: t[k] if k in t else sys.exit(f'The case file needs "{k}" in [{[n for n in c if c[n] is t][0]}]')
        for n in ('cathode', 'anode', 'plume', 'inlet', 'gas', 'run'): n in c or sys.exit(f'The case file needs a section [{n}]')
        known = dict(cathode='radius length', anode='profile outer_radius conducting_to', chamber='radius', plume='length radius', gas='mdot temperature electron_temperature', run='current sweep model order limiter processes options', mesh='size lip_size nx nr gx gr')
        for n, t in c.items():
            for q in (t if n == 'inlet' else [t]):
                bad = set(q) - set(('inner outer share' if n == 'inlet' else known.get(n) or sys.exit(f'Unknown section [{n}]')).split()); bad and sys.exit(f'Unknown entry in [{n}]: {", ".join(sorted(bad))}')
        self.rc, self.lc = need(c['cathode'], 'radius')*cm, need(c['cathode'], 'length')*cm; p = np.array(need(c['anode'], 'profile'), float)*cm; self.prof = p
        self.x0, self.xe, self.re = p[0, 0], p[-1, 0], p[-1, 1]; self.xt, self.rt = need(c['plume'], 'length')*cm, need(c['plume'], 'radius')*cm
        self.ro = min(c['anode'].get('outer_radius', self.rt/cm)*cm, self.rt); self.rch = c['chamber']['radius']*cm if 'chamber' in c else self.re
        ct = c['anode'].get('conducting_to', self.ro/cm); self.rs = None if ct == 'bore' else min(ct*cm, self.ro); self.inlets = [(q['inner']*cm, q['outer']*cm, q.get('share', 1.)) for q in c['inlet']]
        rb = self.bore(0.); say = lambda ok, text: ok or sys.exit('Check the case file: ' + text)
        say(np.all(np.diff(p[:, 0]) > 0), 'x of the anode profile has to increase'); say(p[:, 1].min() > self.rc, 'the anode has to lie outside the cathode'); say(max(self.xe, self.lc) < self.xt, 'the plume has to end beyond the anode and the cathode')
        say(self.re < self.ro, 'outer_radius of the anode has to exceed its radius at the exit'); say(self.x0 == 0 or 'chamber' in c, 'an anode that starts downstream of the backplate needs a chamber'); say(self.x0 == 0 or np.ptp(p[:, 1]) == 0 or p[0, 1] == p[1, 1], 'the anode has to start with a constant radius behind a chamber')
        say(self.x0 > 0 or 'chamber' not in c, 'a chamber needs an anode that starts downstream of the backplate'); say(self.x0 == 0 or self.re < self.rch < self.ro, 'the chamber radius has to lie between the anode radius and outer_radius')
        say(all(self.rc - 1e-9 <= a < b <= rb + 1e-9 for a, b, _ in self.inlets), 'the inlets have to lie between the cathode and the anode'); say(abs(sum(q[2] for q in self.inlets) - 1) < 1e-6, 'the shares of the inlets have to add up to 1')
        edges = sorted({round(v, 9) for q in self.inlets for v in q[:2]} | {round(self.rc, 9), round(rb, 9)}); self.frac = [(v - self.rc)/(rb - self.rc) for v in edges]
        up = {round(v, 9) for v in ([self.rs] if self.rs else []) + ([self.rch] if self.x0 > 0 else []) + [self.ro, self.rt] if v > self.re + 1e-9}
        self.X = sorted({0., *(round(v, 9) for v in p[:, 0]), round(self.lc, 9), round(self.xt, 9)}); self.up = sorted(up); self.nb = len(self.frac)      # rows: 0 below the cathode radius, 1 to nb-1 in the bore, then self.up
        nc, nr = len(self.X) - 1, self.nb + len(self.up); R = lambda i, j: self.row(i, j); e = 1e-7
        def plasma(i, j):
            x = (self.X[i] + self.X[i+1])/2
            if j == 0: return x > self.lc
            if j < self.nb: return True
            r = (R(i, j) + R(i, j+1))/2; return x > self.xe or (x < self.x0 and r < self.rch)
        self.B = [(i, j) for i in range(nc) for j in range(nr) if plasma(i, j)]
        m = c.get('mesh', {}); h, hl = m.get('size', .25)*cm, min(m.get('lip_size', m.get('size', .25)/3), m.get('size', .25))*cm; near = lambda v, w: abs(v - w) < e
        def lines(P, lip, given, exp):      # cells and expansion of each interval: small at the lip, else of the usual size, growing toward the outer boundary
            n, g = [], []
            for k in range(len(P) - 1):
                L = P[k+1] - P[k]; a, b_ = (hl if near(P[k], lip) else h), (hl if near(P[k+1], lip) else h)
                if k == len(P) - 2 and not near(P[k], lip): b_ = 2.4*h
                n.append(max(2, int(round(L/((a*b_)**.5 if a != b_ else a))))); g.append(b_/a)
            return list(given or n), list(exp or g)
        rows = [0.] + [R(0, j) for j in range(1, nr + 1)]; self.nx, self.gx = lines(self.X, self.xe, m.get('nx'), m.get('gx')); self.nr, self.gr = lines(rows, rb, m.get('nr'), m.get('gr'))
        for n, v, want in (('nx', self.nx, nc), ('gx', self.gx, nc), ('nr', self.nr, nr), ('gr', self.gr, nr)): say(len(v) == want, f'{n} needs {want} values, one for each interval between ' + ('x = ' + ', '.join(f'{q/cm:g}' for q in self.X) if n[1] == 'x' else 'r = ' + ', '.join(f'{q/cm:g}' for q in rows)) + ' cm')
        self.nx, self.nr = [max(1, int(round(refine*v))) for v in self.nx], [max(1, int(round(refine*v))) for v in self.nr]
        g, r = c['gas'], c['run']; self.md, self.T, self.Te = need(g, 'mdot')*1e-3, g.get('temperature', .06), g.get('electron_temperature', .6); self.J = need(r, 'current')*1e3; self.sweep = [v*1e3 for v in r.get('sweep', [])]
        self.limiter = r.get('limiter', 'vanLeer'); say(self.limiter in LIMITERS, 'limiter is one of ' + ', '.join(LIMITERS))
        self.model, self.order, self.n, self.options = r.get('model', 'standard'), r.get('order', 1), r.get('processes', 1), r.get('options', '').strip()
        say(self.model in ('standard', 'full'), 'model is "standard" or "full"'); say(self.order in (1, 2), 'order is 1 or 2'); say(len(self.sweep) in (0, 2), 'sweep needs the lowest and the highest current'); say(not self.options or self.options[-1] in ';}', '--options has to end with ; or }')
        self.patches()
    def bore(self, x): return float(np.interp(x, self.prof[:, 0], self.prof[:, 1]))
    def row(self, i, j):      # radius of row line j at column line i
        return 0. if j == 0 else self.rc + self.frac[j-1]*(self.bore(self.X[i]) - self.rc) if j <= self.nb else self.up[j-self.nb-1]
    def patches(self):
        """Every outer edge of the blocks and its kind. kind: inlet, insulator at the full current (back) or without current (open), anode, cathode, outlet."""
        B = set(self.B); X, e = self.X, 1e-7; self.P, self.kind = {}, {}
        def add(n, kind, a, b): self.P.setdefault(n, []).append((a, b)); self.kind[n] = kind
        for i, j in self.B:
            r = (self.row(i, j) + self.row(i, j+1))/2; x = X[i]; xm = (X[i] + X[i+1])/2
            if (i-1, j) not in B:
                a = ((i, j), (i, j+1))
                if x < e:
                    q = [k for k, (lo, hi, _) in enumerate(self.inlets) if lo < r < hi]; add(f'inlet{q[0]}', 'inlet', *a) if q and j < self.nb else add('backplate', 'back', *a)
                elif j == 0: add('cathodeTip', 'cathode', *a)
                elif r > self.ro: add('outPlane', 'outlet', *a)
                else: add('face', 'anode', *a) if self.rs and r < self.rs else add('faceOuter', 'open', *a)
            if (i+1, j) not in B:
                a = ((i+1, j), (i+1, j+1)); add('outRight', 'outlet', *a) if i == len(X) - 2 else add('lipBack', 'anode', *a) if self.rs and r < self.rs else add('lipBackOuter', 'back', *a)
            if (i, j+1) not in B:
                a = ((i, j+1), (i+1, j+1)); add('outTop', 'outlet', *a) if j == self.nb + len(self.up) - 1 else add('chamber', 'back', *a) if xm < self.x0 else add('anode', 'anode', *a)
            if j > 0 and (i, j-1) not in B: a = ((i, j), (i+1, j)); add('cathode', 'cathode', *a) if j == 1 else sys.exit('This geometry cannot be meshed')
        self.axis = [((i, 0), (i+1, 0)) for i, j in self.B if j == 0]
    def mesh(self):
        v = lambda p, s: (*p, 0 if p[1] == 0 else s); quad = lambda i, j: ((i, j), (i+1, j), (i+1, j+1), (i, j+1)); used = sorted({v(p, s) for b in self.B for p in quad(*b) for s in (0, 1)}); num = {q: k for k, q in enumerate(used)}
        f = lambda *a: '(' + ' '.join(str(num[v(*q)]) for q in a) + ')'; edge = lambda a, b: f((a, 0), (a, 1), (b, 1), (b, 0)) if a[0] == b[0] else f((a, 0), (b, 0), (b, 1), (a, 1))
        s = HEAD % 'blockMeshDict' + 'convertToMeters 1;\nvertices (\n' + '\n'.join('(%.12g %.12g %.12g)' % (self.X[i], self.row(i, j), (2*q - 1)*self.row(i, j)*HALF) for i, j, q in used) + '\n);\nblocks (\n'
        s += '\n'.join('hex ' + f(*[(p, q) for q in (0, 1) for p in quad(i, j)]) + f' ({self.nx[i]} {self.nr[j]} 1) simpleGrading ({self.gx[i]:.6g} {self.gr[j]:.6g} 1)' for i, j in self.B) + '\n);\nboundary (\n'
        s += '\n'.join(f'{n} {{ type patch; faces ({" ".join(edge(*a) for a in q)}); }}' for n, q in self.P.items()) + f'\naxis {{ type empty; faces ({" ".join(edge(*a) for a in self.axis)}); }}\n'
        return s + ''.join(f'{n} {{ type wedge; faces ({" ".join(f(*[(p, q) for p in quad(*b)]) for b in self.B)}); }}\n' for n, q in (('back', 0), ('front', 1))) + ');\n'
    def properties(self, J, T, extra, start):
        psi = -MU0*J/(2*np.pi); full = f'psi {psi:.12g};'; Ri = KB/M_AR; ra = self.bore(0.); u0 = (10/3*Ri*EV)**.5; rho0 = self.md/(np.pi*(ra**2 - self.rc**2))/u0; wall = 'type wall; noSlip true; T 2500;'; sheath = wall + ' sheath true; ionLoss true;'; p = []
        for n, k in self.kind.items():
            if k == 'inlet': lo, hi, share = self.inlets[int(n[5:])]; q = f'type massFlow; massFlux {self.md*share/(np.pi*(hi**2 - lo**2)):.10g}; T {T*EV:.8g}; Te {max(T, self.Te)*EV:.8g}; {full}'
            else: q = dict(back=f'{sheath} {full}', open=f'{sheath} psi 0;', anode=sheath, cathode=wall, outlet='type outlet; psi 0; p 1;')[k]
            p.append(f'    {n} {{ {q} }}')
        return f"""gamma {5/3:.16g}; mu0 {MU0:.16g}; kappa 0;
Ri {Ri:.10g}; Re {Ri:.10g}; chargeToMass {QE/M_AR:.8g}; massRatio {ME/M_AR:.8g};
twoTemperature true; braginskii true; ionViscosity true; sheathVoltage 1; electronDrift true;
eta {1.03e-4*7}; Teta {EV};      // resistivity across a strong field at 1 eV with a Coulomb logarithm of 7
{ARGON}
budget true; tolerance 1e-6; {extra}
// mdot {self.md:.8g} kg/s
reference {{ rho {rho0:.6g}; U 1e4; b {abs(psi)/self.rc**2/10:.6g}; L 0.05; }}
initial {{ rho {rho0:.6g}; U ({u0:.6g} 0 0); T {1.5*EV:.6g}; psi {psi:.8g}; psiLength {.4*self.xt:.4g}; {f'file "{start}"; fileHasTe true;' if start else ''} }}
patches
{{
""" + '\n'.join(p) + '\n}\n'
    def draw(self, path):
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        f, ax = plt.subplots(figsize=(10, 10*min(1.1, .25 + self.rt/self.xt)), constrained_layout=True); pt = lambda p: np.array((self.X[p[0]], self.row(*p)))*100
        def split(a, b, n, g): q = g**(1/(n - 1)) if n > 1 and abs(g - 1) > 1e-9 else 1.; w = np.r_[0, np.cumsum(q**np.arange(n))]; return a + (b - a)*(w/w[-1])[:, None]
        for i, j in self.B:
            a, b, c, d = (pt(q) for q in ((i, j), (i+1, j), (i+1, j+1), (i, j+1))); L, Q = split(a, d, self.nr[j], self.gr[j]), split(b, c, self.nr[j], self.gr[j]); U, V = split(a, b, self.nx[i], self.gx[i]), split(d, c, self.nx[i], self.gx[i])
            for s, e_ in ((L, Q), (U, V)): ax.plot(np.c_[s[:, 0], e_[:, 0]].T, np.c_[s[:, 1], e_[:, 1]].T, color='#c8c8c8', lw=.3)
        col = dict(inlet='#00b894', back='#191919', open='#888888', anode='#d03b3b', cathode='#8a4fd8', outlet='#2a7de1'); lab = dict(inlet='gas inlet', back='insulator, full current', open='insulator, no current', anode='conducting anode', cathode='cathode', outlet='outflow'); seen = set()
        for n, q in self.P.items():
            k = self.kind[n]
            for a, b in q: a, b = pt(a), pt(b); ax.plot(*zip(a, b), color=col[k], lw=3, solid_capstyle='butt', label=None if k in seen else lab[k]); seen.add(k)
        ax.set(xlabel='x (cm)', ylabel='r (cm)', aspect='equal', title=f'{self.cells()} cells'); f.legend(loc='outside lower center', ncol=6, fontsize=8, frameon=False); f.savefig(path, dpi=160); plt.close(f)
    def cells(self): return sum(self.nx[i]*self.nr[j] for i, j in self.B)

NEWTON = 'newtonKrylov true; krylovTolerance 3e-3; krylovIterations 150; maxResidualGrowth 20; patience 40; '
def ramp(what, first, last, step, least=1e-3): return NEWTON + f'maxIter 150; CFL 100; continuation {{ parameter {what}; first {first!r}; last {last!r}; step {step}; minStep {least}; CFL 100; }} '

class Runner:
    def __init__(self, case, out, dry=False): self.c, self.out, self.dry = case, out, dry; os.makedirs(out, exist_ok=True)      # dry: only write the input files
    def write(self, name, J, T, extra, start=None, n=None):
        d = f'{self.out}/{name}'; n = n or self.c.n; shutil.rmtree(d, ignore_errors=True); [os.makedirs(f'{d}/{s}') for s in ('system', 'constant', '0')]; w = lambda f, text: open(f'{d}/{f}', 'w').write(HEAD % f.split('/')[1] + text)
        open(f'{d}/system/blockMeshDict', 'w').write(self.c.mesh()); w('system/controlDict', 'application mpdFoam; startFrom startTime; startTime 0; stopAt endTime; endTime 1; deltaT 1; writeControl timeStep; writeInterval 1; writeFormat ascii; writePrecision 12;\n')
        w('system/fvSchemes', 'ddtSchemes{} gradSchemes{} divSchemes{} laplacianSchemes{} interpolationSchemes{} snGradSchemes{}\n'); w('system/fvSolution', 'solvers{}\n'); ny = 2 if n >= 4 and n % 2 == 0 else 1
        w('system/decomposeParDict', f'numberOfSubdomains {n}; method hierarchical; decomposer hierarchical; distributor hierarchical; hierarchicalCoeffs {{ n ({n//ny} {ny} 1); delta 0.001; order xyz; }}\n'); w('constant/mpdProperties', self.c.properties(J, T, extra + self.c.options, start)); return d
    def solve(self, name, J, T, extra, start=None, n=None):
        """Run one step. Returns the last value of the continuation parameter that converged (1 for a plain steady solve), or None."""
        d = self.write(name, J, T, extra, start, n); n = n or self.c.n
        if self.dry: return 1.
        exe = shutil.which('mpdFoam') or sys.exit('mpdFoam is not on the path: source the OpenFOAM environment and run ./Allwmake')
        for tag, cmd in [('blockMesh', ['blockMesh'])] + ([('decomposePar', ['decomposePar', '-force'])] if n > 1 else []) + [('mpdFoam', (['mpirun', '--bind-to', 'none', '-np', str(n)] if n > 1 else []) + [exe] + (['-parallel'] if n > 1 else []))]:
            r = subprocess.run(cmd + ['-case', d], stdout=open(f'{d}/log.{tag}', 'w'), stderr=subprocess.STDOUT, cwd=d).returncode
            if r and tag != 'mpdFoam': sys.exit(f'{tag} failed, see {d}/log.{tag}')
        l = open(f'{d}/log.mpdFoam').read(); last = re.findall(r'LAST CONVERGED LOAD (\S+)', l); done = re.search(r'(?m)^CONVERGED', l); got = float(last[0]) if last else 1. if done else None
        if 'continuation' in extra and not re.search(r'LOAD \S+ converged', l): got = None
        if os.path.exists(f'{d}/cells.csv') and (got is not None or 'nSteps 0' in extra): a = table(d); np.savetxt(f'{d}/start.txt', np.c_[a['rho'], a['ux'], a['ur'], a['T'], a['psi'], a['Te']])
        return got
    def step(self, text, name, *a, want=1., **k):
        print(f'  {text} ...', end=' ', flush=True); got = self.solve(name, *a, **k); ok = self.dry or got is not None and abs(got - want) < 1e-6; print(f'written to {name}' if self.dry else 'done' if ok else f'stopped at {got:g}' if got is not None else 'no steady state', flush=True); return ok
    def steady(self, start=None):
        """From a uniform flow: gas cooled in steps without electron drift, then the drift, the waves and the order of the fluxes raised gradually. Folder name of the state, or None."""
        c = self.c; base = STANDARD + (LOCAL if c.model == 'full' else ''); full = base + (WAVES if c.model == 'full' else ''); first = 'limiter firstOrder; '
        if start:
            s = self.onto(start)
            for i, (cfl, top, wait) in enumerate(((20, 1e12, 120), (2, 1e3, 300), (.3, 100, 600))):      # a bounded time step damps an iteration that jumps back and forth
                if self.step(f'steady state from {os.path.basename(start)}, attempt {i+1}', 'steady', c.J, c.T, NEWTON + first + full + f'maxIter 3000; CFL {cfl}; CFLmax {top:g}; patience {wait}; ', s): break
            else: return
            prev = 'steady'
        else:
            prev = None
            for T in [v for v in (1., .5, .15) if v > c.T] + [c.T]:
                n = f'gas_{T:g}eV'
                for cfl in (5, .5, .05):
                    if self.step(f'no electron drift, gas at {T:g} eV' + {5: '', .5: ', small steps', .05: ', very small steps'}[cfl], n, c.J, T, first + base + f'driftFactor 0; maxIter 900; CFL {cfl}; ', prev and f'{self.out}/{prev}/start.txt'): break
                else: return
                prev = n
            f = lambda n: f'{self.out}/{n}/start.txt'; go = lambda text, name, x, start, J=c.J, want=1.: self.step(text, name, J, c.T, first + x, start, want=want)
            strong = LOCAL if c.model == 'full' else ''      # the coefficient for strong magnetization, a higher resistivity
            wide, isFull = base + WAVES, c.model == 'full'       # the anomalous resistivity widens the current sheet at the anode lip, where the ramps stall
            waves = lambda n: not isFull or go('anomalous resistivity raised to its full value', 'waves', full + ramp('waves', 0., 1., .1, 1e-4), f(n))
            if go('electron drift raised to its full value', 'drift', base + ramp('drift', 0., 1., .05), f(prev)) and waves('drift'): prev = 'waves' if isFull else 'drift'
            elif any(go('full drift at once, with damped steps' + t, 'drift_damped', NEWTON + base + f'maxIter 3000; CFL {cfl}; CFLmax {top:g}; patience {wait}; ', f('drift' if os.path.exists(f('drift')) else prev)) for t, cfl, top, wait in (('', 2, 1e3, 300), (', smaller steps', .3, 100, 600))) and waves('drift_damped'): prev = 'waves' if isFull else 'drift_damped'
            elif (go('third way: drift with the anomalous resistivity', 'drift_wide', wide + ramp('drift', 0., 1., .05), f(prev))
                  and (isFull or go('anomalous resistivity removed', 'standard', wide + ramp('waves', 1., 0., .1, 1e-4), f('drift_wide'), want=0.))): prev = 'drift_wide' if isFull else 'standard'
            elif (go('fourth way: drift with the resistivity of a strong field', 'drift_strong', strong + ramp('drift', 0., 1., .05), f(prev))
                  and go('its dependence on the magnetization added', 'transverse', base + ramp('transverse', 0., 1., .1, 1e-4), f('drift_strong')) and waves('transverse')): prev = 'waves' if isFull else 'transverse'
            else:                                            # a lower current is easier, since the drift grows with it
                if not go('fifth way: 60 % of the current, without drift', 'low', base + 'driftFactor 0; maxIter 900; CFL 1; ', f(prev), .6*c.J) or not go('drift at this current', 'low_drift', base + ramp('drift', 0., 1., .05), f('low'), .6*c.J): return
                if not go('current raised to its value', 'current', base + ramp('current', .6, 1., .01, 1e-4), f('low_drift')) or not waves('current'): return
                prev = 'waves' if isFull else 'current'
        if c.order == 2:
            if not self.step('fluxes raised to second order', 'order', c.J, c.T, f'limiter {c.limiter}; ' + full + ramp('reconstruction', 0., 1., .1), f'{self.out}/{prev}/start.txt'): return
            prev = 'order'
        return prev
    def onto(self, start):      # state of another run on any mesh, interpolated onto this one but not across the anode
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
        c = self.c; a = table(start); self.solve('mesh', c.J, c.T, 'limiter vanLeer; deltaT 1; nSteps 0; ' + STANDARD, n=1); b = table(f'{self.out}/mesh'); X, Y = np.c_[a['x'], a['r']], np.c_[b['x'], b['r']]; out = np.zeros((len(Y), 6)); reg = lambda q: np.where(q[:, 0] < c.x0, 0, np.where(q[:, 0] < c.xe, 1, 2))
        for g in range(3):
            i, j = reg(X) == g, reg(Y) == g
            if not j.any(): continue
            for q, n in enumerate(('rho', 'ux', 'ur', 'T', 'psi', 'Te')):
                v = np.log(a[n][i]) if n in ('rho', 'T', 'Te') else a[n][i]; w = LinearNDInterpolator(X[i], v)(Y[j]); m = np.isnan(w); w[m] = NearestNDInterpolator(X[i], v)(Y[j][m]); out[j, q] = np.exp(w) if n in ('rho', 'T', 'Te') else w
        old = re.search(r'// mdot (\S+)', open(f'{start}/constant/mpdProperties' if os.path.isdir(start) else re.sub(r'\.csv(\.gz)?$', '', start) + '.txt').read()); out[:, 0] *= c.md/float(old[1]) if old else 1.      # a similar state: density with the mass flow, field with the current
        out[:, 4] *= c.J*MU0/(2*np.pi)/max(np.abs(out[:, 4]).max(), 1e-30); np.savetxt(f'{self.out}/mesh/start.txt', out); return f'{self.out}/mesh/start.txt'
    def currents(self, prev):
        """Current lowered and raised from the steady state, at the same time. Loads are relative to the highest current."""
        c = self.c; lo, hi = c.sweep; flux = (f'limiter {c.limiter}; ' if c.order == 2 else 'limiter firstOrder; ') + STANDARD + (LOCAL + WAVES if c.model == 'full' else ''); top = max(hi, c.J)
        print(f'  sweep from {lo/1e3:g} to {hi/1e3:g} kA ...', end=' ', flush=True)
        q = [Process(target=self.solve, args=(n, top, c.T, flux + ramp('current', c.J/top, e/top, 2e-3, 2e-5), f'{self.out}/{prev}/start.txt')) for n, e in (('down', lo), ('up', hi)) if abs(e - c.J) > 1]; [p.start() for p in q]; [p.join() for p in q]
        if self.dry: print('written to ' + ' and '.join(n for n, e in (('down', lo), ('up', hi)) if abs(e - c.J) > 1)); return
        a = [curve(c, f'{self.out}/{n}', top) for n in ('down', 'up') if os.path.exists(f'{self.out}/{n}/log.mpdFoam')]; a = [v for v in a if len(v)]
        if not a: print('no point converged'); return
        a = np.vstack(a); a = a[np.argsort(a[:, 0])]; a = a[np.r_[True, np.diff(a[:, 0]) > 1e-6]]; print(f'reached {a[0, 0]:.2f} to {a[-1, 0]:.2f} kA'); np.savetxt(f'{self.out}/sweep.csv', a, delimiter=',', fmt='%.6g', comments='', header=','.join(COLUMNS)); return a

def table(d): return np.genfromtxt(f'{d}/cells.csv' if os.path.isdir(d) else d, delimiter=',', names=True)      # a step folder, or a state in a file
COLUMNS = ('J_kA', 'thrust_N', 'voltage_V', 'resistance_V', 'work_on_plasma_V', 'electron_pressure_V', 'anode_sheath_V', 'numerical_V')
def sums(c, words):
    e = {words[k]: [float(x) for x in words[k+1:k+4]] for k in range(0, len(words) - 3, 4)}; return FULL*sum(e[n][1] for n, k in c.kind.items() if k == 'outlet'), abs(sum(e[n][2] for n, k in c.kind.items() if k in ('inlet', 'back')))/(2*HALF)
def curve(c, d, top):
    """Thrust, plasma voltage and its division at every converged step of a sweep."""
    out, pt = [], None
    for l in open(f'{d}/log.mpdFoam'):
        w = l.split()
        if l.startswith('POINT'): F, V = sums(c, w[10:]); pt = (top*float(w[1])/1e3, F, V)
        if l.startswith('POWER') and pt: p = dict(zip(w[1::2], map(float, w[2::2]))); s = pt[2]/-p['in']; out.append((*pt, *(s*p.get(n, 0.) for n in ('resistive', 'flow', 'electronPressure', 'sheath')), s*sum(p.get(n, 0.) for n in ('upwinding', 'drift', 'driftSheet', 'boundary')))); pt = None
    return np.array(out)
def steep(a, w=.02, limit=3.):
    """Current at which d ln V/d ln J passes 3, the start of the steep increase of the voltage near onset, from lines fitted over +-w in ln J. None if it does not."""
    if len(a) < 5: return
    x, y = np.log(a[:, 0]), np.log(a[:, 2]); g = np.linspace(x[0] + w, x[-1] - w, 600)
    if g[-1] <= g[0]: return
    G = np.linspace(x[0], x[-1], 3000); Y = np.interp(G, x, y)
    for v in g:
        m = np.abs(G - v) <= w
        if m.sum() > 2 and np.polyfit(G[m], Y[m], 1)[0] > limit: return float(np.exp(v))
def report(c, d):
    l = open(f'{d}/log.mpdFoam').read(); a = table(d); P = {m[0]: [float(q) for q in m[1].split()] for m in re.findall(r'PATCH (\S+)((?: \S+){7})', l)}; F = FULL*sum(P[n][1] for n, k in c.kind.items() if k == 'outlet'); V = abs(sum(P[n][4] for n, k in c.kind.items() if k in ('inlet', 'back')))/(2*HALF); out = FULL*sum(P[n][0] for n, k in c.kind.items() if k == 'outlet')
    return [f'{c.J/1e3:g} kA, {c.md*1e3:g} g/s, {c.model} model, order {c.order}, {len(a)} cells', f'thrust          {F:8.2f} N', f'plasma voltage  {V:8.2f} V      without the anode fall beyond the sheath, the cathode fall and the leads', f'specific impulse{F/c.md/9.80665:8.0f} s', f'efficiency      {100*F*F/(2*c.md*V*c.J):8.1f} %      based on the plasma voltage',
            f'mass flow out   {out*1e3:8.4f} g/s', f'electron temperature {a["Te"].min()/EV:.2f} to {a["Te"].max()/EV:.2f} eV, mean charge up to {a["Z"].max():.2f}, speed up to {np.hypot(a["ux"], a["ur"]).max()/1e3:.1f} km/s']
def picture(c, d, path, sweep=None):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.tri as tri
    a = table(d); T = tri.Triangulation(a['x']*100, a['r']*100); x, r = T.x[T.triangles].mean(1)/100, T.y[T.triangles].mean(1)/100; bore = np.interp(x, c.prof[:, 0], c.prof[:, 1]); edge = np.where(x < c.x0, c.rch, bore); T.set_mask(((x < c.xe) & (r > edge) & (r < c.ro)) | ((x < c.lc) & (r < c.rc)) | ((x < c.xe) & (r > c.ro)))
    f = plt.figure(figsize=(9, 9 if sweep is not None else 6), constrained_layout=True); g = f.add_gridspec(3 if sweep is not None else 2, 2); I = np.abs(a['psi'])/np.abs(a['psi']).max()
    for k, (q, n, m) in enumerate(((np.log10(np.maximum(a['Z']*a['rho']/M_AR, 1e15)), 'log$_{10}$ electron density (m$^{-3}$)', 'Blues'), (a['Te']/EV, 'electron temperature (eV)', 'Oranges'))):
        x_ = f.add_subplot(g[k, :]); h = x_.tripcolor(T, q, cmap=m, shading='gouraud', rasterized=True); f.colorbar(h, ax=x_, label=n); x_.tricontour(T, I, levels=np.arange(.1, 1, .1), colors='#191919', linewidths=.6); x_.set(ylabel='r (cm)', aspect='equal'); x_.set_xlabel('x (cm)') if k else x_.set_title('lines enclose 10 to 90 % of the current', fontsize=9)
    if sweep is not None:
        u, v = f.add_subplot(g[2, 0]), f.add_subplot(g[2, 1]); u.plot(sweep[:, 0], sweep[:, 1], color='#191919'); u.set(xlabel='J (kA)', ylabel='thrust (N)')
        for k, l, q in ((2, 'plasma voltage', '#191919'), (3, 'resistance', '#2a7de1'), (4, 'work on the plasma', '#f07a28'), (6, 'anode sheath', '#00b894'), (7, 'numerical', '#888888')): v.plot(sweep[:, 0], sweep[:, k], color=q, label=l)
        v.legend(fontsize=7, frameon=False); v.set(xlabel='J (kA)', ylabel='voltage (V)')
    f.savefig(path, dpi=150); plt.close(f)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); q = p.add_subparsers(dest='do', metavar='new | check | setup | run', required=True); root = os.path.dirname(os.path.abspath(__file__)) + '/cases'
    n = q.add_parser('new', help='write a commented case.yaml'); n.add_argument('folder'); n.add_argument('--like', metavar='EXAMPLE', help='copy an example: ' + ', '.join(sorted(os.listdir(root)) if os.path.isdir(root) else []))
    for w, h in (('check', 'draw the mesh'), ('setup', 'write the input files'), ('run', 'set up and run')):
        a = q.add_parser(w, help=h); add = a.add_argument; add('case', help='case.yaml or its folder'); add('--out', help='folder of the results, in place of the folder of case.yaml'); add('--current', help='12kA'); add('--mdot', help='6g/s'); add('--sweep', nargs=2, metavar=('LOW', 'HIGH'), help='8kA 20kA'); add('--no-sweep', action='store_true')
        add('--model', choices=('standard', 'full')); add('--order', type=int, choices=(1, 2)); add('--limiter', choices=LIMITERS); add('--refine', type=float, default=1., help='factor on the number of cells in each direction'); add('--np', type=int, help='processes')
        add('--options', help='further entries of mpdProperties, for example "hallForce 0;"')
        if w == 'run': add('--start', metavar='FOLDER', help='stage folder of an earlier run, on any mesh of the same thruster, in place of the uniform flow')
    o = p.parse_args()
    if o.do == 'new':
        f = f'{o.folder}/case.yaml'; src = f'{root}/{o.like}'; os.path.exists(f) and sys.exit(f'{f} exists'); o.like and not os.path.exists(f'{src}/case.yaml') and sys.exit(f'There is no example {o.like}'); os.makedirs(o.folder, exist_ok=True)
        if o.like: [shutil.copy(f'{src}/{v}', o.folder) for v in os.listdir(src) if v == 'case.yaml' or v.startswith('start.')]
        else: open(f, 'w').write(TEMPLATE)
        print(f'Wrote {f}. Edit it, then: mpdcase.py check {f}'); return
    if os.path.isdir(o.case): o.case += '/case.yaml'
    c = load(o.case); r = c['run']; begin = c.pop('start', None)
    if getattr(o, 'start', None): begin = os.path.abspath(o.start)
    J = lambda v: quantity(v, 'current', 'kA', 'the current')
    r.update({k: v for k, v in dict(current=o.current and J(o.current), sweep=o.sweep and [J(v) for v in o.sweep], model=o.model, order=o.order, limiter=o.limiter, processes=o.np).items() if v}); r['options'] = ' '.join(v for v in (r.get('options'), o.options) if v)
    if o.mdot: c['gas']['mdot'] = quantity(o.mdot, 'massflow', 'g/s', 'mdot')
    if o.no_sweep: r.pop('sweep', None)
    s = Case(c, o.refine); out = os.path.abspath(o.out or os.path.dirname(os.path.abspath(o.case))); R = Runner(s, out, o.do == 'setup')
    if o.do == 'check':
        s.draw(f'{out}/mesh.png'); cm = lambda q: ', '.join(f'{100*v:g}' for v in q); print(f'{s.cells()} cells, drawn in {out}/mesh.png\nx (cm): {cm(s.X)}\n  nx: {s.nx}\n  gx: {[float(round(v, 3)) for v in s.gx]}\nr at the backplate (cm): {cm(s.row(0, j) for j in range(s.nb + len(s.up) + 1))}\n  nr: {s.nr}\n  gr: {[float(round(v, 3)) for v in s.gr]}')
        if shutil.which('blockMesh'): d = R.write('mesh', s.J, s.T, ''); q = subprocess.run(['blockMesh', '-case', d], stdout=open(f'{d}/log.blockMesh', 'w'), stderr=subprocess.STDOUT).returncode; print('blockMesh ' + (f'failed, see {d}/log.blockMesh' if q else 'accepts the mesh'))
        return
    print(f'{o.case}: {s.cells()} cells, {s.J/1e3:g} kA, ' + ('input files' if R.dry else 'results') + f' in {out}', flush=True); e = R.steady(None if R.dry else begin)
    if R.dry: s.sweep and R.currents(e); s.draw(f'{out}/mesh.png'); print('Every folder is a complete OpenFOAM case. Each stage starts from start.txt of the one before, which "mpdcase.py run" makes, along with other routes where a stage stalls.'); return
    if not e: sys.exit('No steady state. Try a lower current, a smaller lipCell, order: 1, or conductingTo: bore. The stage folders keep the logs.')
    t = report(s, f'{out}/{e}'); a = R.currents(e) if s.sweep else None
    if a is not None: J = steep(a); t.append(f'steep increase of the voltage starts at {J:.2f} kA' if J else 'no steep increase of the voltage in this sweep')
    open(f'{out}/result.txt', 'w').write('\n'.join(t) + '\n'); print('\n'.join(t)); picture(s, f'{out}/{e}', f'{out}/result.png', a)
if __name__ == '__main__': main()
