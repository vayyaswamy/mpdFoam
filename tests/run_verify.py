"""Single-fluid verification: builds the cases, runs mpdFoam, prints errors and observed orders.
Usage: run_verify.py <run folder>"""
import os, subprocess, sys, re
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from concurrent.futures import ThreadPoolExecutor
pmap = lambda f, ns: list(ThreadPoolExecutor(4).map(f, ns[::-1]))[::-1]      # largest first
run = os.path.abspath(sys.argv[1]); os.makedirs(run, exist_ok=True)
HEAD = 'FoamFile { version 2.0; format ascii; class dictionary; object %s; }\n'
SLANT = 0.       # moves the outer side along x, so that the cells are not rectangular
def case(name, x, r, nx, nr, props, planar=False):
    d = f'{run}/{name}'; [os.makedirs(f'{d}/{s}', exist_ok=True) for s in ('system', 'constant', '0')]
    t = 0.05 if planar else np.tan(np.radians(2.5))
    z = lambda q: t if planar else q*t
    P = [(X + SLANT*(q - r[0]), q, s*z(q)) for s in (-1, 1) for q in r for X in x]   # 0..3 back, 4..7 front
    axis = r[0] == 0 and not planar
    f = (lambda i: i-4 if axis and i in (4, 5) else i)
    h = [f(i) for i in (0, 1, 3, 2, 4, 5, 7, 6)]
    q = lambda *a: '(' + ' '.join(str(f(i)) for i in a) + ')'
    side = 'empty' if planar else 'wedge'
    inner = f'inner {{ type empty; faces ({q(0,1,5,4)}); }}' if axis else f'inner {{ type patch; faces ({q(0,1,5,4)}); }}'
    open(f'{d}/system/blockMeshDict', 'w').write(HEAD % 'blockMeshDict' + 'convertToMeters 1;\nvertices (' + ' '.join('(%.15g %.15g %.15g)' % p for p in P)
      + f');\nblocks (hex ({" ".join(map(str, h))}) ({nx} {nr} 1) simpleGrading (1 1 1));\nboundary (\n left {{ type patch; faces ({q(0,4,6,2)}); }}\n right {{ type patch; faces ({q(1,3,7,5)}); }}\n'
      + f' {inner}\n outer {{ type patch; faces ({q(2,6,7,3)}); }}\n back {{ type {side}; faces ({q(0,2,3,1)}); }}\n front {{ type {side}; faces ({q(4,5,7,6)}); }}\n);\n')
    open(f'{d}/system/controlDict', 'w').write(HEAD % 'controlDict' + 'application mpdFoam; startFrom startTime; startTime 0; stopAt endTime; endTime 1; deltaT 1; writeControl timeStep; writeInterval 1; writeFormat ascii; writePrecision 12;\n')
    open(f'{d}/system/fvSchemes', 'w').write(HEAD % 'fvSchemes' + 'ddtSchemes{} gradSchemes{} divSchemes{} laplacianSchemes{} interpolationSchemes{} snGradSchemes{}\n')
    open(f'{d}/system/fvSolution', 'w').write(HEAD % 'fvSolution' + 'solvers{}\n')
    open(f'{d}/constant/mpdProperties', 'w').write(HEAD % 'mpdProperties' + props)
    for c in ('blockMesh', 'mpdFoam'):
        with open(f'{d}/log.{c}', 'w') as o: rc = subprocess.run([c, '-case', d], stdout=o, stderr=subprocess.STDOUT, cwd=d, timeout=3000).returncode
        if rc: print(f'  !! {c} failed in {name}: ' + ' | '.join(open(f'{d}/log.{c}').read().strip().splitlines()[-9:])[:500])
        if rc and c == 'blockMesh': break
    return d, open(f'{d}/log.mpdFoam').read() if os.path.exists(f'{d}/log.mpdFoam') else ''
def vec(log, key):
    m = re.search(key + r'((?: \S+){5})', log); return np.array([float(v) for v in m.group(1).split()]) if m else np.full(5, np.nan)
def info(log):
    m = re.search(r'(CONVERGED|FAILED) iterations (\d+) time (\S+)', log); return f'{m.group(1)} {m.group(2)} it {m.group(3)} s' if m else 'no result'
def table(title, ns, errs, notes, names=('ln rho', 'u_x', 'u_r', 'ln T', 'b')):
    print('\n' + title, flush=True); print('   n  ' + ''.join(f'{n:>11s}' for n in names))
    for i, n in enumerate(ns):
        print(f'{n:4d}  ' + ''.join(f'{e:11.3e}' for e in errs[i]) + '   ' + notes[i])
        if i: print('order ' + ''.join(f'{np.log(a/b)/np.log(n/ns[i-1]):11.2f}' if a > 0 and b > 0 else '          -' for a, b in zip(errs[i-1], errs[i])))
    sys.stdout.flush()
REF = 'reference { rho 1; U 1; b 1; L 1; } initial { rho 1; U (1 0 0); T 1; }\n'
EX = 'patches { left { type exact; } right { type exact; } inner { type exact; } outer { type exact; } }\n'

if len(sys.argv) < 3:       # any second argument: channel only
    for tag, r in (('annulus', (0.5, 1.5)), ('axis', (0., 1.))):
        ns, E, N = (16, 32, 64, 128), [], []
        if tag == 'annulus': ns += (256,)
        for d, l in pmap(lambda n: case(f'mms_{tag}_{n}', (0., 1.), r, n, n, 'gamma 1.6666666666666667; R 1; mu0 1; eta 0.05; kappa 0.05; exactSolution mms; CFL 5; maxIter 300;\n' + REF + EX), ns):
            E.append(vec(l, 'ERROR_L2')); N.append(info(l))
        table(f'[1] Manufactured solution, {tag}', ns, E, N)

    ns, E, N = (16, 32, 64, 128), [], []
    for d, l in pmap(lambda n: case(f'bennett_{n}', (0., 1.), (0., 3.), 4, n, 'gamma 1.6666666666666667; R 1; mu0 1; eta 0; exactSolution bennett; current 8.885765876316732; radius 1; residualOnly true;\n' + REF + EX), ns):
        E.append(vec(l, 'RESIDUAL_L2')); N.append('')
    table('[2] Bennett pinch: residual of the exact equilibrium', ns, E, N)

    k = 3.8317059702075125; ns, E, N = (16, 32, 64), [], []
    for d, l in pmap(lambda n: case(f'bessel_{n}', (0., 1.), (0., 1.), 2, n, f'gamma 1.6666666666666667; R 1; mu0 1; eta 1; exactSolution bessel; k {k}; frozenFlow true; deltaT {0.8/n/k**2:.12g}; nSteps {n}; tolerance 1e-9;\n' + REF
          + 'patches { left { type wall; } right { type wall; } inner { type wall; } outer { type wall; psi 0; } }\n'), ns):
        E.append(vec(l, 'ERROR_L2')); N.append(info(l))
    table('[3] Decay of a Bessel mode, space and time refined together', ns, E, N)


# [4] quasi-1D channel, supersonic inlet: exact solution by quadrature
g, B0, u0, p0, Rm = 5/3, np.sqrt(2), 0.4, 0.05, 5.0; eta = 1/Rm; P0 = u0 + p0 + B0**2/2; H0 = g/(g-1)*p0*u0 + u0**2/2
def u_of_B(B, Ez):
    P = P0 - B**2/2; H = H0 + Ez*(B0 - B); a = 0.5 - g/(g-1); q = g/(g-1)*P; disc = q*q + 4*a*H
    return np.nan if disc < 0 else (-q - np.sqrt(disc))/(2*a)          # supersonic root
length = lambda Ez: quad(lambda B: eta/(Ez - u_of_B(B, Ez)*B), 0, B0, limit=200)[0]
Emin = next(e for e in np.linspace(0.2, 5, 2000) if all(e - u_of_B(B, e)*B > 1e-3 for B in np.linspace(0, B0, 200)))
print(f'\n[4] channel, Rm = {Rm}: scan start E = {Emin:.3f}, length there {length(Emin):.3f}')
top = next((e for e in np.linspace(Emin, Emin+20, 4000) if not length(e) > 1), None)
Ez = brentq(lambda e: length(e) - 1, Emin, top); print(f'    exact E = {Ez:.6f}')
Bs = np.linspace(B0, 0, 4001); fx = np.array([eta/(Ez - u_of_B(B, Ez)*B) for B in Bs]); xs = np.concatenate([[0], np.cumsum(0.5*(fx[1:]+fx[:-1])*-np.diff(Bs))])
CH = f'''gamma {g:.16g}; R 1; mu0 1; eta {eta}; planar true; CFL %s; maxIter 600; tolerance 1e-9; limiter %s;
reference {{ rho 2.5; U 1; b 1; L 1; }} initial {{ rho 2.5; U (0.4 0 0); T {p0*u0}; psi {B0:.16g}; psiLength 1; %s }}
patches {{ left {{ type fixedState; rho {1/u0}; U ({u0} 0 0); T {p0*u0}; psi {B0:.16g}; }} right {{ type outlet; psi 0; }} inner {{ type wall; }} outer {{ type wall; }} }}\n'''
def exact(x):
    B = np.interp(x, xs, Bs); u = np.array([u_of_B(q, Ez) for q in B]); return u, B, (P0 - u - B**2/2)*u
print('    exact Mach number along x:', ' '.join(f'{u/np.sqrt(g*T):.2f}' for u, T in zip(*[exact(np.linspace(0, 1, 6))[q] for q in (0, 2)])))
def channel(tag, n, lim, warm, cfl):
    f = f'{run}/init_{tag}_{n}.txt'
    if warm: u, B, T = exact((np.arange(n) + .5)/n); np.savetxt(f, np.c_[1/u, u, 0*u, T, B])
    d, l = case(f'channel_{tag}_{n}', (0., 1.), (0., 0.1), n, 1, CH % (cfl, lim, f'file "{f}";' if warm else ''), planar=True)
    try:
        a = np.genfromtxt(d + '/cells.csv', delimiter=',', names=True); u, B, T = exact(a['x'])
        if n == 400 and tag == 'exactstart': np.savetxt(run + '/channel_exact.csv', np.c_[a['x'], a['ux'], u, a['b'], B, a['T'], T], delimiter=',', header='x,u,u_exact,B,B_exact,T,T_exact', comments='')
        e = [np.sqrt(np.mean((q - w)**2)) for q, w in ((a['rho'], 1/u), (a['ux'], u), (a['ur'], 0*u), (a['T'], T), (a['b'], B))]
    except Exception as err: print('  ', err); e = [np.nan]*5
    it = [float(q) for q in re.findall(r'ITER \d+ res (\S+)', l)]
    return e, info(l) + '  residuals ' + ' '.join(f'{q:.1e}' for q in it[:6]) + (f' ... {it[-1]:.1e}' if it else '')
for tag, lim in (('exactstart', 'none'), ('exactstart1st', 'firstOrder')):
    ns = (50, 100, 200, 400); R = pmap(lambda n: channel(tag, n, lim, True, 100), ns)
    table(f'[4] Channel, supersonic inlet, {tag}', ns, [q[0] for q in R], [q[1] for q in R], ('rho', 'u_x', 'u_r', 'T', 'B'))

# [5] mass-flow inlet, crude start: rho u, momentum, energy + E B and E must each be uniform along the channel
def massflow(tag, n, lim, cont):
    d, l = case(f'mflow_{tag}_{n}', (0., 1.), (0., 0.1), n, 1, f'''gamma {g:.16g}; R 1; mu0 1; eta {eta}; planar true; CFL 1; maxIter 600; tolerance 1e-9; limiter {lim}; {cont}
reference {{ rho 2.5; U 1; b 1; L 1; }} initial {{ rho 5; U (0.2 0 0); T 0.1; psi {B0*(0.1 if cont else 1):.16g}; psiLength 1; }}
patches {{ left {{ type massFlow; massFlux 1; T 0.1; psi {B0:.16g}; }} right {{ type outlet; psi 0; p 1e-3; }} inner {{ type wall; }} outer {{ type wall; }} }}\n''', planar=True)
    a = np.genfromtxt(d + '/cells.csv', delimiter=',', names=True); r, u, T, B, x = (a[k] for k in ('rho', 'ux', 'T', 'b', 'x')); q = slice(2, -2)
    E = -eta*np.gradient(B, x) + u*B; inv = (r*u, r*u*u + r*T + B*B/2, r*u*(g/(g-1)*T + u*u/2) + E*B, E)
    e = [np.sqrt(np.mean((v[q] - v[q].mean())**2)) for v in inv] + [np.nan]
    M = u/np.sqrt(g*T); ld = re.findall(r'LOAD (\S+) (converged|failed)', l); it = [float(v) for v in re.findall(r'ITER \d+ res (\S+)', l)]
    return e, f'{info(l)}  M {M[0]:.2f} to {M.max():.2f}, exit {M[-1]:.2f}, E {E[n//2]:.4f}, last res {it[-1]:.1e}, loads ' + ' '.join(v + ('' if s == 'converged' else 'x') for v, s in ld)
for tag, cont in (('direct', ''), ('ramp', 'continuation { first 0.1; step 0.1; minStep 1e-3; }')):
    for lim in ('none', 'vanLeer', 'smooth', 'minmod', 'MC', 'superbee', 'vanAlbada', 'venkatakrishnan', 'firstOrder'):
        ns = (50, 100, 200, 400); R = pmap(lambda n: massflow(f'{tag}_{lim}', n, lim, cont), ns)
        table(f'[5] Channel, mass-flow inlet, {tag}, {lim}: nonuniformity of the invariants', ns, [q[0] for q in R], [q[1] for q in R], ('rho u', 'momentum', 'energy', 'E', '-'))
print('VERIFY_DONE')
