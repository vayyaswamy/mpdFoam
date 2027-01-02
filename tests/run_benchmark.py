"""Princeton full-scale benchmark thruster, argon, with the measured thrust of Choueiri and Ziemer (2001).
Two fluids, ionization equilibrium, insulated chamber, conducting anode lip and front face, insulated barrel.
Usage: run_benchmark.py <run folder> [current in kA] [anode: lip or full] [refinement] [processes]   (default 8 lip 1 1)"""
import os, re, subprocess, sys
import numpy as np
rc, ra, rn, rch, rao = .0095, .051, .05575, .064, .093      # cathode, anode lip, end of its rounded nose, chamber, outer edge of the anode face
xl, xe, lc, xt, rt = .05, .0595, .10, .30, .15      # lip begins, exit plane, end of the cathode, end of the domain, its radius
eV, kB, mAr, mu0 = 11604.5, 1.380649e-23, 6.6335e-26, 4e-7*np.pi; R = 2*kB/mAr; T0 = eV; Tw = 2500.
t = np.tan(np.radians(2.5)); W = np.pi/t; H = 'FoamFile { version 2.0; format ascii; class dictionary; object %s; }\n'
LIMIT = '1500'
# ionization potentials, and mean energies (eV) and weights of the terms, NIST Atomic Spectra Database 5.12, from tools/nist_levels.py
ARGON = ' ionization { potentials (15.760 27.630 40.735 59.58 74.84 91.29 124.41 143.46); levels (' \
    '((0 1)(11.577 8)(11.802 4)(12.999 4)(13.084 12)(13.165 8)(13.295 8)(13.366 4)(13.859 4)(13.994 16)(13.997 8)(14.076 8)(14.084 12)(14.227 12)(14.252 4)(14.26 8)(14.492 4)(14.502 12)(14.527 8)(14.685 8)(14.7 4)(14.707 4)(14.743 5)(14.767 16)(14.818 12)(14.842 8)) ' \
    '((0.059 6)(13.48 2)(16.425 20)(16.707 12)(17.182 6)(17.693 28)(18.021 6)(18.305 12)(18.443 10)(18.496 8)) ' \
    '((0.068 9)(1.737 5)(4.124 1)(14.172 9)(17.856 3)(17.965 24)(19.458 15)(20.067 1)(20.231 21)) ' \
    '((0 4)(2.625 10)(4.336 6)(14.646 12)(18.098 10)(20.671 6)(22.048 2)(22.508 28)(23.32 20)(25.766 18)(27.413 12)(27.687 6)(27.969 10)(29.61 10)(30.586 14)(31.16 12)(31.855 6)(33.197 10)(35.569 20)) ' \
    '((0.171 9)(2.021 5)(4.701 1)(10.428 5)(15.092 15)(17.578 9)(19.12 5)(23.748 3)(24.221 3)(27.02 9)(27.502 5)(27.839 15)(30.417 7)(31.262 3)(32.856 9)(34.532 5)(36.835 9)(37.355 3)(40.278 1)) ' \
    '((0.182 6)(12.577 12)(16.432 10)(21.053 2)(22.703 6)(27.107 10)(32.26 10)(33.539 4)(36.463 6)(39.271 12)(39.641 20)(40.787 10)(42.44 2)(42.814 14)(46.576 4)(46.696 14)) ' \
    '((0 1)(14.227 9)(21.167 3)(32.825 5)(33.682 9)(39.268 1)(40.191 15)(45.911 5)) ' \
    '((0 2)(17.594 6)(41.249 10)) ' \
    '((0 1)) ' \
    '); }'

FLUIDS = f'Ri {R/2:.10g}; Re {R/2:.10g}; chargeToMass {1.602177e-19/mAr:.8g}; massRatio {9.10938e-31/mAr:.8g}; twoTemperature true; braginskii true; ionViscosity true; sheathVoltage 1;' + ARGON
# rows of cells between the cathode and the lip. The real injector is an annulus at the cathode (54 %) and 12 holes at r = 3.8 cm (46 %), here a ring
BANDS = [(.0095, .015, 2), (.015, .035, 8), (.035, .041, 2), (.041, .051, 4)]
INJECT = dict(uniform=((0, 1, 2, 3), None), ports=((0, 2), (.54, .46)))
FIT = dict(T=(273.09, -0.057856, 4.6962e-6, -1.5357e-10, 1.98e-15), V=(-1412, 0.38213, -3.6094e-5, 1.4756e-9, -2.155e-14))    # 6 g/s, about 11 to 23 kA
measured = lambda q, J: f'{sum(a*J**i for i, a in enumerate(FIT[q])):.1f}' if 11e3 <= J <= 23e3 else 'none at this current'
def grid(k):
    X = (0, xl, xe, lc, xt); Rr = (0,) + tuple(b[0] for b in BANDS) + (ra, rn, rch, rao, rt); n = lambda v: int(round(k*v))
    nx = [n(20), n(4), n(16), n(50)]; nr = [n(4)] + [n(b[2]) for b in BANDS] + [n(2), n(3), n(12), n(14)]
    gx = [1, 1, 1, 2.4]; gr = [1]*(len(nr) - 1) + [2.4]; top = {0: 7, 1: 5, 2: 9, 3: 9}
    return X, Rr, nx, nr, gx, gr, [(i, j) for i in range(4) for j in range(0 if i == 3 else 1, top[i])]
def write(d, k, J, md, inject, extra, start, procs, ionLoss, Tin, Tein, anode):
    [os.makedirs(f'{d}/{s}', exist_ok=True) for s in ('system', 'constant', '0')]
    X, Rr, nx, nr, gx, gr, B = grid(k); nX, nR = len(X), len(Rr)
    v = lambda i, j, s: (i, j, 0 if j == 0 else s); used = sorted({v(i+a, j+b, s) for i, j in B for a in (0, 1) for b in (0, 1) for s in (0, 1)}); num = {q: n for n, q in enumerate(used)}
    f = lambda *a: '(' + ' '.join(str(num[v(*q)]) for q in a) + ')'
    side = lambda i, j: f((i, j, 0), (i, j, 1), (i, j+1, 1), (i, j+1, 0)); flat = lambda i, j: f((i, j, 0), (i+1, j, 0), (i+1, j, 1), (i, j, 1))
    on, split = INJECT[inject]; nb = len(BANDS); area = [np.pi*(Rr[j+2]**2 - Rr[j+1]**2) for j in range(nb)]; share = split or [area[j]/sum(area[q] for q in on) for j in on]
    P = {f'inlet{j}': [side(0, j+1)] for j in on}
    P.update(backplate=[side(0, j+1) for j in range(nb) if j not in on] + [side(0, 5), side(0, 6)], chamber=[flat(0, 7)], lipBack=[side(1, 5)], lipBackOuter=[side(1, 6)], lip=[flat(1, 5)], face=[side(2, 5)], faceOuter=[side(2, 6), side(2, 7)],
             cathode=[flat(i, 1) for i in (0, 1, 2)], cathodeTip=[side(3, 0)], outPlane=[side(2, 8)], outTop=[flat(2, 9), flat(3, 9)], outRight=[side(4, j) for j in range(9)])
    s = H % 'blockMeshDict' + 'convertToMeters 1;\nvertices (' + ' '.join('(%.12g %.12g %.12g)' % (X[i], Rr[j], (2*q-1)*Rr[j]*t) for i, j, q in used) + ');\nblocks (\n'
    s += '\n'.join('hex ' + f(*[(a, b, q) for q in (0, 1) for a, b in ((i, j), (i+1, j), (i+1, j+1), (i, j+1))]) + f' ({nx[i]} {nr[j]} 1) simpleGrading ({gx[i]} {gr[j]} 1)' for i, j in B) + '\n);\nboundary (\n'
    s += '\n'.join(f'{n} {{ type patch; faces ({" ".join(q)}); }}' for n, q in P.items()) + f'\naxis {{ type empty; faces ({flat(3, 0)}); }}\n'
    for n, q in (('back', 0), ('front', 1)): s += f'{n} {{ type wedge; faces ({" ".join(f((i, j, q), (i+1, j, q), (i+1, j+1, q), (i, j+1, q)) for i, j in B)}); }}\n'
    w = lambda name, text: open(f'{d}/{name}', 'w').write(H % name.split('/')[1] + text); open(f'{d}/system/blockMeshDict', 'w').write(s + ');\n')
    w('system/controlDict', 'application mpdFoam; startFrom startTime; startTime 0; stopAt endTime; endTime 1; deltaT 1; writeControl timeStep; writeInterval 1; writeFormat ascii; writePrecision 12;\n')
    w('system/fvSchemes', 'ddtSchemes{} gradSchemes{} divSchemes{} laplacianSchemes{} interpolationSchemes{} snGradSchemes{}\n'); w('system/fvSolution', 'solvers{}\n')
    ny = 1 if procs < 4 else 2; w('system/decomposeParDict', f'numberOfSubdomains {procs}; method hierarchical; decomposer hierarchical; distributor hierarchical; hierarchicalCoeffs {{ n ({procs//ny} {ny} 1); delta 0.001; order xyz; }}\n')
    psi = -mu0*J/(2*np.pi); G = md/(np.pi*(ra**2 - rc**2)); u0 = (5/3*R*T0)**.5; rho0 = G/u0; full = f'psi {psi:.12g};'
    wall = f'type wall; noSlip true; T {Tw:.6g};'; sheath = wall + ' sheath true;' + (' ionLoss true;' if ionLoss else '')
    p = ''.join(f' inlet{j} {{ type massFlow; massFlux {md*q/area[j]:.10g}; T {Tin*eV:.8g}; Te {Tein*eV:.8g}; {full} }}' for j, q in zip(on, share))
    p += ''.join(f' {n} {{ {sheath} {full} }}' for n in ('backplate', 'chamber')) + ''.join(f' {n} {{ {sheath} }}' for n in ('lipBack', 'lip', 'face')) + ''.join(f' {n} {{ {sheath} {q if anode == "lip" else ""} }}' for n, q in (('lipBackOuter', full), ('faceOuter', 'psi 0;'))) + f' cathode {{ {wall} }} cathodeTip {{ {wall} }}'
    p += ''.join(f' {n} {{ type outlet; psi 0; p 1; }}' for n in ('outPlane', 'outTop', 'outRight'))
    w('constant/mpdProperties', f"""gamma {5/3:.16g}; {FLUIDS} mu0 {mu0:.16g}; eta {1.03e-4*7}; Teta {eV}; kappa 0; {extra}
reference {{ rho {rho0:.6g}; U 1e4; b {abs(psi)/rc**2/10:.6g}; L 0.05; }}
initial {{ rho {rho0:.6g}; U ({u0:.6g} 0 0); T {1.5*T0:.6g}; psi {psi:.8g}; psiLength 0.12; {f'file "{start}"; fileHasTe true;' if start else ''} }}
patches {{{p} }}\n""")
def case(run, name, k=1, J=12e3, md=6e-3, inject='uniform', extra='', start=None, procs=1, ionLoss=True, Tin=1., Tein=None, anode='full'):
    """Run one case. True if it converged, or if a ramp took at least one step. start: name of an earlier case on the same mesh. Tin, Tein: temperature of the injected gas and of its electrons, eV.
    anode: 'full', or 'lip' with both faces insulated beyond the nose, as the modified thruster of Gallimore (1992), chapter IV."""
    d = f'{run}/{name}'; s0 = f'{run}/{start}/start.txt' if start else None
    if s0 and not os.path.exists(s0): print(f'!! {name}: no start {start}', flush=True); return False
    if os.path.exists(f'{d}/start.txt'): os.remove(f'{d}/start.txt')
    write(d, k, J, md, inject, extra, s0, procs, ionLoss, Tin, Tein or Tin, anode)
    for c in ['blockMesh'] + (['decomposePar -force'] if procs > 1 else []) + [(f'mpirun --bind-to none -np {procs} ' if procs > 1 else '') + 'mpdFoam' + (' -parallel' if procs > 1 else '')]:
        log = f'{d}/log.' + ('mpdFoam' if 'mpdFoam' in c else c.split()[0]); q = subprocess.run(f'timeout {LIMIT} {c} -case {d} > {log} 2>&1', shell=True, cwd=d).returncode
        if q: print(f'!! {name}: {c.split()[0]} rc {q}: ' + ' | '.join(open(log).read().strip().splitlines()[-6:])[:700], flush=True)
        if q and 'mpdFoam' not in c: return False
    if not os.path.exists(f'{d}/cells.csv'): print(f'!! {name}: no result', flush=True); return False
    return report(d, name, J, md)
def report(d, name, J, md):
    l = open(f'{d}/log.mpdFoam').read(); P = {a[0]: np.array([float(q) for q in a[1].split()]) for a in re.findall(r'PATCH (\S+)((?: \S+){7})', l)}
    m = re.search(r'cells (\d+)', l); end = re.findall(r'(?m)^(CONVERGED|FAILED)', l); last = re.findall(r'LAST CONVERGED LOAD (\S+)', l); it = re.findall(r'ITER \d+ res (\S+)', l)
    if 'parameter current' in open(f'{d}/constant/mpdProperties').read() and last: J *= float(last[0])
    good = bool(end) and (end[0] == 'CONVERGED' or bool(last) and re.search(r'LOAD \S+ converged', l) is not None)
    out = [f'{name}: cells {m and m[1]}, {end[0] if end else "no end"}, last residual {it[-1] if it else "-"}' + (f', ramp reached {last[0]}' if last else '')]
    insulated = 'lipBackOuter' in P and re.search(r'lipBackOuter \{[^}]*psi', open(f'{d}/constant/mpdProperties').read()) is not None
    for n in ('lipBack', 'face'): P[n + 'All'] = P[n] + P[n + 'Outer']
    o = P['outRight'] + P['outTop'] + P['outPlane']; inl = sum(q for n, q in P.items() if n.startswith('inlet')); V = abs(inl[4] + P['backplate'][4] + P['chamber'][4] + (P['lipBackOuter'][4] if insulated else 0))/(2*t)
    out.append(f"   J {J/1e3:.2f} kA, thrust {W*o[1]:.2f} N (measured fit {measured('T', J)}), plasma voltage {V:.2f} V (measured at the leads, with both falls {measured('V', J)}); mass in {-W*inl[0]*1e3:.4f} out {W*o[0]*1e3:.4f} g/s")
    out.append(f"   power brought in by the gas {(-W*inl[3] - abs(inl[4])/(2*t)*J)/1e3:.1f} kW, by the current {V*J/1e3:.1f} kW; axial force on the injector faces {-W*inl[1]:.2f}, backplate {-W*P['backplate'][1]:.2f}, back of the lip {-W*P['lipBackAll'][1]:.2f}, anode face {-W*P['faceAll'][1]:.2f}, cathode {-W*(P['cathode'][1] + P['cathodeTip'][1]):.2f}, chamber wall and lip {-W*(P['chamber'][1] + P['lip'][1]):.2f} N")
    a = np.genfromtxt(f'{d}/cells.csv', delimiter=',', names=True); mid = np.abs(a['x'] - xe) < .006
    out.append(f"   Ti {a['T'].min()/eV:.2f} to {a['T'].max()/eV:.2f}, Te {a['Te'].min()/eV:.2f} to {a['Te'].max()/eV:.2f} eV, density {a['rho'].min():.1e} to {a['rho'].max():.1e}, Z {a['Z'].min():.2f} to {a['Z'].max():.2f}, speed {np.hypot(a['ux'], a['ur']).max()/1e3:.1f} km/s")
    psi = a['psi']/(-mu0*J/(2*np.pi)); e = mid & (a['r'] < ra); out.append(f"   part of the current beyond the exit plane {np.interp(.015, np.sort(a['r'][e]), psi[e][np.argsort(a['r'][e])]):.2f}")
    print('\n'.join(out), flush=True)
    if good: np.savetxt(f'{d}/start.txt', np.c_[a['rho'], a['ux'], a['ur'], a['T'], a['psi'], a['Te']])
    return good
FIRST = 'budget true; limiter firstOrder; '; BASE = 'electronDrift true; tolerance 1e-6; '
RAMP = lambda what, first, step: f'maxIter 60; CFL 100; continuation {{ parameter {what}; first {first}; step {step}; minStep 2e-3; CFL 100; }} '
def reached(run, name): return float((re.findall(r'LAST CONVERGED LOAD (\S+)', open(f'{run}/{name}/log.mpdFoam').read()) or [0])[0])
def chain(run, tag, k, J, anode, procs):
    a = dict(k=k, inject='ports', procs=procs, anode=anode); prev = None
    for T in (.5, .15, .06):                                             # without electron drift, the injected gas colder in steps
        if not case(run, f'{tag}_T{T:g}', J=J, extra=FIRST + BASE + 'driftFactor 0; maxIter 500; CFL 5; ', start=prev, Tin=T, Tein=.6, **a): return
        prev = f'{tag}_T{T:g}'
    a.update(Tin=.06, Tein=.6); case(run, f'{tag}_drift', J=J, extra=FIRST + BASE + RAMP('drift', 0, .05), start=prev, **a)
    if reached(run, f'{tag}_drift') == 1: case(run, f'{tag}_order', J=J, extra='budget true; limiter smooth; newtonKrylov true; krylovTolerance 3e-3; krylovIterations 150; maxResidualGrowth 20; patience 40; lineSearch true; ' + BASE + RAMP('reconstruction', 0, .1).replace('maxIter 60', 'maxIter 150'), start=f'{tag}_drift', **a)
if __name__ == '__main__':
    run = os.path.abspath(sys.argv[1]); os.makedirs(run, exist_ok=True); v = sys.argv[2:] + ['8', 'lip', '1', '1'][len(sys.argv) - 2:]
    chain(run, f'{v[1]}_{v[0]}kA_n{v[2]}', int(v[2]), float(v[0])*1e3, v[1], int(v[3])); print('BENCHMARK_DONE')
