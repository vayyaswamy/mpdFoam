"""Wall sheath and inlet against reference solutions. Usage: run_sheath.py <run folder>
[S1] Current through a resistive layer at rest between two metal walls, insulators at the ends, a sheath on the lower wall only. In the
     plane with uniform density the drift term of the field equation vanishes, so psi is harmonic. It stays in the field along the walls,
     which is (mu0 = rho = 1)   eta dpsi/dy - (psi/qm) dpsi/dx = 0 at the upper wall and -dV/dx at the lower one, with
     V = (Re Te/qm) ln(Gs/Ge) and Ge = Gi - dpsi/dx/qm. The reference is a sine series whose wall values solve both conditions.
[S2] Heat conduction through a gas at rest to an insulated wall behind a sheath, without and with ionization and recombination at the wall.
     The gas is enclosed; its viscosity
     only damps sound on the way to rest. Te is linear, the pressure uniform, and the wall temperature solves one equation.
[S3] Cold gas injected with warmer electrons into a straight channel that ends at a given pressure: the exact state is uniform."""
import os, sys
src = open(os.path.dirname(os.path.abspath(__file__)) + '/run_verify.py').read(); exec(src[:src.index('if len(sys.argv) < 3')])
g, Ri, Re, mr = 5/3, .5, .5, .01; ok = True
base = f'gamma {g:.16g}; Ri {Ri}; Re {Re}; planar true; mu0 1; twoTemperature true; heatExchange false; massRatio {mr}; '
def orders(title, ns, E, N, names, least):
    global ok; table(title, ns, E, N, names); o = np.log(np.array(E[-2])/np.array(E[-1]))/np.log(ns[-1]/ns[-2]); good = bool(np.all(o > least) and all('CONVERGED' in q for q in N)); ok &= good
    print(f'   {"PASS" if good else "FAIL"}: smallest order {o.min():.2f}, needed {least}', flush=True)
# [S1]
eta, qm, L, h = 1., 1., 2., 1.
def reference(p0, M=96, above=0.):      # above: the option attractingSheath
    k = np.arange(1, M+1)*np.pi/L; X = (np.arange(4*M) + .5)*L/(4*M); s, c = np.sin(np.outer(X, k)), np.cos(np.outer(X, k))*k; Gi = .607*(Re + Ri)**.5
    P = (2/len(X))*s.T; q = Re/qm**2; Gs = (Re/(2*np.pi*mr))**.5
    def slope(Ge):      # of V/(Re Te/qm) with -ln Ge, and its derivative with Ge. 1 for the logarithm
        d = np.log(Gs/Ge); t = np.sqrt(d*d + .01); n, n1, n2 = (t - d)/2, (d/t - 1)/2, .005/t**3; E = np.exp(n)
        g, g1 = (1 + above*n1, above*n2) if above > 0 else (1 + above*E*n1, above*E*(n1*n1 + n2)); return g, -g1/Ge
    e = np.exp(-k*h); near, far = k*(1 + e*e)/(1 - e*e), k*2*e/(1 - e*e); w = np.zeros(2*M)      # wall values, lower then upper
    for a in np.linspace(.1, 1, 10):      # raise the sheath voltage and the Hall field in steps
        for _ in range(50):
            lo, up = w[:M], w[M:]; u, ux, uxx = p0*X/L + s @ lo, p0/L + c @ lo, -(s*k**2) @ lo; v, vx = p0*X/L + s @ up, p0/L + c @ up; Ge = Gi - ux/qm
            g, dg = slope(Ge); res = np.r_[eta*(far*up - near*lo) - a*(P @ (u*ux/qm - q*uxx*g/Ge)), eta*(near*up - far*lo) - a*(P @ (v*vx/qm))]
            Ju = (s*ux[:, None] + c*u[:, None])/qm + q*(s*k**2)*(g/Ge)[:, None] - (q*uxx*(g/Ge**2 - dg/Ge)/qm)[:, None]*c; Jv = (s*vx[:, None] + c*v[:, None])/qm
            step = np.linalg.solve(np.block([[-eta*np.diag(near) - a*(P @ Ju), eta*np.diag(far)], [-eta*np.diag(far), eta*np.diag(near) - a*(P @ Jv)]]), -res); w = w + step
            if np.abs(step).max() < 1e-12: break
        assert np.abs(step).max() < 1e-10 and Ge.min() > 0, 'reference solution'
    lo, up = w[:M], w[M:]; sh = lambda y: np.exp(k*(y - h))*(1 - np.exp(-2*k*y))/(1 - e*e)
    psi = lambda x, y: p0*x/L + np.array([(lo*sh(h - b) + up*sh(b)) @ np.sin(k*a) for a, b in zip(x, y)])
    return psi, lambda x: (Gi - (p0/L + (np.cos(np.outer(x, k))*k) @ lo)/qm)/(Re/(2*np.pi*mr))**.5
def field(a):
    n, p0, V, above = (*a, 0.)[:4]; CFL = 1e3 if above <= 0 else 1; psi, load = reference(p0, above=above)
    d, l = case(f'field_{n}_{p0}_{V}_{above:g}', (0., L), (1., 1. + h), 2*n, n, base + f'eta {eta}; chargeToMass {qm}; electronDrift true; sheathVoltage {V}; attractingSheath {above}; frozenFlow true; tolerance 1e-10; CFL {CFL}; maxIter 400;\n'
      + 'reference { rho 1; U 1; b 1; L 1; } initial { rho 1; U (0 0 0); T 1; }\n' + f'patches {{ left {{ type wall; psi 0; }} right {{ type wall; psi {p0}; }} outer {{ type wall; }} inner {{ type wall; T 1; sheath true; }} }}\n', planar=True)
    c = np.genfromtxt(f'{d}/cells.csv', delimiter=',', names=True); y = c['r'] - 1; q = y < .5*h; v = np.array([[float(t) for t in m] for m in re.findall(r'SHEATH x (\S+) r \S+ load (\S+)', l)])
    rms = lambda e: np.sqrt(np.mean(e**2)); return [rms(c['psi'][q] - psi(c['x'][q], y[q])), rms(v[:, 1] - load(v[:, 0]))], info(l) + f'  load {v[:, 1].min():.2f} to {v[:, 1].max():.2f}'
ns = (16, 32, 64)
for p0, what in ((-1., 'electrons collected'), (.6, 'fewer than the ion current')):
    r = pmap(lambda n: field((n, p0, 1)), ns); orders(f'[S1] sheath voltage in the field equation, {what}', ns, [q[0] for q in r], [q[1] for q in r], ('psi', 'load'), .9)
for above, what in ((0., 'logarithm continued'), (1., 'no drop'), (-1., 'steep drop')):
    r = pmap(lambda n: field((n, -3., 1, above)), ns); orders(f'[S1] more electrons collected than the random flux, {what}', ns, [q[0] for q in r], [q[1] for q in r], ('psi', 'load'), .9)
e = field((64, -1., 1e-9))[0]; print(f'   without the sheath voltage the same case is off by {e[0]:.2e} and {e[1]:.2e}, so the test sees it')
# [S2]
POT = (2., 3.); LEV = (((0, 1), (1.5, 3)), ((0, 2), (2, 4)), ((0, 1),)); SAHA = 40.
ION = 'ionization { saha 40; eV 1; potentials (2 3); levels (((0 1)(1.5 3)) ((0 2)(2 4)) ((0 1))); }\n'
def equilibrium(rho, T):        # charge and energy per heavy particle
    Q = [sum(w*np.exp(-E/T) for E, w in l) for l in LEV]; U = [sum(w*E*np.exp(-E/T) for E, w in l)/q for l, q in zip(LEV, Q)]; X = np.cumsum((0,) + POT)
    x = lambda ne: (lambda a: a/a.sum())(np.cumprod([1.] + [SAHA*T**1.5*Q[k+1]/Q[k]*np.exp(-POT[k]/T)/ne for k in range(len(POT))]))
    ne = brentq(lambda q: rho*(x(q) @ np.arange(len(Q))) - q, 1e-12*rho, 2*rho, xtol=1e-15); y = x(ne); Z = y @ np.arange(len(Q)); return Z, 1.5*Z*T + y @ (X + np.array(U))
def slab(a):
    n, ion = a; kE = 1.; Z = lambda r, T: equilibrium(r, T)[0] if ion else 1.
    d, l = case(f'slab_{n}_{bool(ion)}', (0., 1.), (1., 1.25), n, max(2, n//8), base + f'eta 0.05; chargeToMass 1; kappa 1; kappaE {kE}; tolerance 1e-6; CFL 5; CFLmax 1e4; maxIter 400; ionViscosity true; mu 0.1;\n' + (ION if ion else '')
      + 'reference { rho 1; U 1; b 1; L 1; } initial { rho 1; U (0 0 0); T 1; }\n' + f'patches {{ left {{ type wall; T 1; }} right {{ type wall; T 1; sheath true; {"ionLoss true;" if ion else ""} }} outer {{ type wall; psi 0; }} inner {{ type wall; psi 0; }} }}\n', planar=True)
    # the gas is enclosed, so its pressure is that of the result. All else follows from it
    c = np.genfromtxt(f'{d}/cells.csv', delimiter=',', names=True); P = np.array([q['rho']*(Ri*q['T'] + Re*Z(q['rho'], q['Te'])*q['Te']) for q in c]); p = P.mean()
    rho = lambda T: brentq(lambda r: r*(Ri + Re*Z(r, T)*T) - p, 1e-3, 1e2, xtol=1e-14)
    def loss(T):
        r = rho(T); z = Z(r, T); Gi = .607*r*z*(Re*T + Ri)**.5; q = Re*T*Gi*(2 + np.log(r*z*(Re*T/(2*np.pi*mr))**.5/Gi)); return q + (Re*Gi*(equilibrium(r, T)[1]/z - 1.5*T) if ion else 0)
    Tw = brentq(lambda T: kE*(1 - T) - loss(T), .05, .999, xtol=1e-14); T = 1 - (1 - Tw)*c['x']; rms = lambda e: np.sqrt(np.mean(e**2))
    return [rms(c['Te'] - T), rms(c['rho'] - np.array([rho(t) for t in T]))], info(l) + f'  wall Te {Tw:.4f}, pressure {p:.4f}, uneven by {P.std()/p:.0e}'
for ion in (0, 1):
    r = pmap(lambda n: slab((n, ion)), ns); orders(f'[S2] heat to an insulated wall, {"with ionization and recombination at the wall" if ion else "no ionization"}', ns, [q[0] for q in r], [q[1] for q in r], ('Te', 'rho'), .9)
# [S3]
for ion in (0, 1):
    T, Te, p, G = .2, .9, .5, .3; Z = lambda r: equilibrium(r, Te)[0] if ion else 1.; rho = brentq(lambda r: r*(Ri*T + Re*Z(r)*Te) - p, 1e-3, 1e2, xtol=1e-14)
    d, l = case(f'inlet_{bool(ion)}', (0., 1.), (1., 1.1), 32, 2, base + 'eta 0.05; chargeToMass 1; tolerance 1e-10; CFL 1; maxIter 400; limiter firstOrder;\n' + (ION if ion else '')
      + 'reference { rho 1; U 1; b 1; L 1; } initial { rho 1.2; U (0.2 0 0); T 0.5; }\n' + f'patches {{ left {{ type massFlow; massFlux {G}; T {T}; Te {Te}; psi 0; }} right {{ type outlet; psi 0; p {p}; }} outer {{ type wall; psi 0; }} inner {{ type wall; psi 0; }} }}\n', planar=True)
    c = np.genfromtxt(f'{d}/cells.csv', delimiter=',', names=True); e = max(abs(c['rho']/rho - 1).max(), abs(c['ux']*rho/G - 1).max(), abs(c['T']/T - 1).max(), abs(c['Te']/Te - 1).max()); good = e < 1e-7 and 'CONVERGED' in info(l); ok &= bool(good)
    print(f'[S3] cold gas with warmer electrons, {"with" if ion else "no"} ionization: largest error {e:.1e}  {info(l)}  {"PASS" if good else "FAIL"}', flush=True)
print('SHEATH_' + ('PASS' if ok else 'FAIL'))
