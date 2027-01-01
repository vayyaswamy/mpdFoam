"""Two-fluid verification. Usage: run_two.py <run folder>"""
import os, sys
src = open(os.path.dirname(os.path.abspath(__file__)) + '/run_verify.py').read().replace(r'(?: \S+){5}', r'(?: \S+){6}').replace('np.full(5', 'np.full(6')
exec(src[:src.index('if len(sys.argv) < 3')])
N6 = ('ln rho', 'u_x', 'u_r', 'ln Ti', 'b', 'ln Te')
two = lambda qm, lim: f'gamma {5/3:.16g}; Ri 0.5; Re 0.5; mu0 1; eta 0.05; kappa 0.05; kappaE 0.05; chargeToMass {qm}; twoTemperature true; electronDrift true; exactSolution mms2; CFL 5; maxIter 150; limiter {lim};\n' + REF + EX
def one(a):
    tag, r, qm, lim, n = a; d, l = case(f'two_{tag}_q{qm}_{lim}_{n}', (0., 1.), r, n, n, two(qm, lim)); it = re.findall(r'ITER \d+ res (\S+)', l)
    return vec(l, 'ERROR_L2'), info(l) + '  last residuals ' + ' '.join(f'{float(q):.0e}' for q in it[-5:])
J = [(t, r, qm, 'none', n) for t, r in (('annulus', (0.5, 1.5)), ('axis', (0., 1.))) for qm in (20, 2) for n in (16, 32, 64)] + [('annulus', (0.5, 1.5), 2, 'firstOrder', 32), ('axis', (0., 1.), 2, 'firstOrder', 32)]
if len(sys.argv) > 2: J = [q for q in J if q[0] == 'axis' and q[2] == 2]
R = dict(zip(J, ThreadPoolExecutor(8).map(one, J)))
for t, r in (('annulus', (0.5, 1.5)), ('axis', (0., 1.))):
    for qm in (20, 2): k = [q for q in J if q[0] == t and q[2] == qm and q[3] == 'none']; k and table(f'[T1] two-fluid manufactured solution, {t}, e/m = {qm}, Hall parameter about {20/qm:.0f}', [q[4] for q in k], [R[q][0] for q in k], [R[q][1] for q in k], N6)
print('\n[T2] exact matrix, first-order fluxes: ' + ' | '.join(R[q][1] for q in J if q[3] == 'firstOrder'))
def old(a):
    tag, r, n = a; d, l = case(f'two_old_{tag}_{n}', (0., 1.), r, n, n, 'gamma 1.6666666666666667; R 1; mu0 1; eta 0.05; kappa 0.05; exactSolution mms; CFL 5; maxIter 300;\n' + REF + EX); return vec(l, 'ERROR_L2'), info(l)
K = [] if len(sys.argv) > 2 else [('annulus', (0.5, 1.5), 32), ('axis', (0., 1.), 32), ('axis', (0., 1.), 64)]
for k, (e, i) in zip(K, ThreadPoolExecutor(4).map(old, K)): print(f'[T3] single fluid through the new code, {k[0]} {k[2]}:', ' '.join(f'{q:.3e}' for q in e), i)
# ionization equilibrium in scaled units: Z between about 0.5 and 1.7 in the manufactured state
ION = 'ionization { saha 40; eV 1; potentials (2 3); levels (((0 1)(1.5 3)) ((0 2)(2 4)) ((0 1))); }\n'
def ion(a):
    tag, r, n, lim, x = a; d, l = case(f'two_ion_{tag}_{n}_{lim}_{bool(x)}', (0., 1.), r, n, n, two(2, lim) + 'numericSource true;\n' + x); z = np.genfromtxt(f'{d}/cells.csv', delimiter=',', names=True)['Z']
    return vec(l, 'ERROR_L2'), info(l) + f'  Z {z.min():.2f} to {z.max():.2f}'
for tag, r in (('annulus', (0.5, 1.5)), ('axis', (0., 1.))):
    Q = [(tag, r, n, 'none', ION) for n in (16, 32, 64)]; e = list(ThreadPoolExecutor(3).map(ion, Q)); table(f'[T4] ionization, two-fluid manufactured solution, {tag}, e/m = 2', [16, 32, 64], [q[0] for q in e], [q[1] for q in e], N6)
Q = [('annulus', (0.5, 1.5), 32, 'firstOrder', ION), ('axis', (0., 1.), 32, 'firstOrder', ION), ('annulus', (0.5, 1.5), 32, 'none', ''), ('axis', (0., 1.), 32, 'none', '')]
for q, (e, i) in zip(Q, ThreadPoolExecutor(4).map(ion, Q)): print('[T5]', 'exact matrix with ionization' if q[4] else 'numeric sources without ionization, same errors as T1 expected', q[0], ' '.join(f'{v:.3e}' for v in e), i)
SLANT = 0.5       # cells slanted by 27 degrees
for tag, r in (('annulus', (0.5, 1.5)), ('axis', (0., 1.))):
    Q = [('slant_' + tag, r, 2, 'none', n) for n in (16, 32, 64)]; e = list(ThreadPoolExecutor(3).map(one, Q)); table(f'[T6] slanted cells, two-fluid manufactured solution, {tag}, e/m = 2', [16, 32, 64], [q[0] for q in e], [q[1] for q in e], N6)
SLANT = 0.
# no drift at all, and further effects
def more(a):
    tag, r, n, lim, what, x = a; d, l = case(f'two_{what}_{tag}_{n}_{lim}', (0., 1.), r, n, n, two(2, lim) + 'numericSource true;\n' + x); return vec(l, 'ERROR_L2'), info(l)
for what, x in (('nodrift', 'driftFactor 0;\n'), ('reversed_field', 'mmsField -1;\n'), ('viscosity', 'ionViscosity true; mu 0.05;\n'), ('waves', 'anomalousResistivity { threshold 0.2; width 0.2; }\n'), ('waves_threshold', 'anomalousResistivity { threshold 1.5; width 2.5; }\n'), ('waves_ionization', ION + 'anomalousResistivity { threshold 0.2; width 0.2; ionizationRange (0.4 2.5); }\n'), ('buneman', 'massRatio 1; bunemanResistivity { factor 2e-7; threshold 0.2; width 0.2; }\n'), ('buneman_threshold', 'massRatio 1; bunemanResistivity { factor 2e-7; threshold 1.5; width 2.5; }\n'), ('transverse', 'transverseResistivity 1;\n'), ('Coulomb_logarithm', 'Teta 1; coulombLogarithm { reference 3; perCC 1e17; eV 1; }\n'), ('viscosity_Braginskii', 'ionViscosity true; braginskii true; massRatio 0.01;\n')):
    for tag, r in (('annulus', (0.5, 1.5)), ('axis', (0., 1.))):
        Q = [(tag, r, n, 'none', what, x) for n in (16, 32, 64)]; e = list(ThreadPoolExecutor(3).map(more, Q)); table(f'[T7] {what}, two-fluid manufactured solution, {tag}, e/m = 2', [16, 32, 64], [q[0] for q in e], [q[1] for q in e], N6)
Q = [(tag, r, 32, 'firstOrder', 'both', 'Teta 1; coulombLogarithm { reference 3; perCC 1e17; eV 1; } transverseResistivity 1; anomalousResistivity { threshold 1.5; width 2.5; }\n') for tag, r in (('annulus', (0.5, 1.5)), ('axis', (0., 1.)))]
for q, (e, i) in zip(Q, ThreadPoolExecutor(2).map(more, Q)): print('[T8] exact matrix, waves and Coulomb logarithm,', q[0], i)
Q = [(tag, r, 32, 'firstOrder', 'both_ionization', ION + 'Teta 1; coulombLogarithm { reference 3; perCC 1e17; eV 1; } transverseResistivity 1; anomalousResistivity { threshold 0.2; width 0.2; ionizationRange (0.4 2.5); }\n') for tag, r in (('annulus', (0.5, 1.5)), ('axis', (0., 1.)))]
for q, (e, i) in zip(Q, ThreadPoolExecutor(2).map(more, Q)): print('[T8] exact matrix, waves limited by the ionization,', q[0], i)
print('TWO_DONE')
