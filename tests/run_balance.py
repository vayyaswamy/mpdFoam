"""Terms of the electron drift that must vanish exactly, whatever the density does between two cells. Usage: run_balance.py <run folder>
The density changes by a factor of up to about 100 from cell to cell, so an error that only vanishes with the mesh is seen at once.
[B1] Uniform Te and no current: the electron pressure gradient over the density is the gradient of Te ln(n), so it drives no field.
[B2] Uniform entropy per electron, with a current: as many electrons enter a cell as leave it, so the drift changes the entropy of no cell.
     The difference between the residuals with and without drift is compared, away from the boundary, without the heat of the upwinding.
[B3] Conducting walls, uniform Te and psi, hence no current: neither field nor electron entropy changes, in the wall cells as elsewhere.
     Without electron pressure, which drives a real current along a conductor where the density is uneven, and as the difference with and without drift.
[B4] The same with psi = 0.3 + 0.2 r^2, a uniform axial current around a conductor that carries one: the current through every face between two columns is the exact one.
[B5] An uneven field over an uneven density, both even in the two outer rows: the drift takes no power from the field.
[B6] The power that the upwinding of the drift takes from the field arrives in the electrons."""
import os, sys
src = open(os.path.dirname(os.path.abspath(__file__)) + '/run_verify.py').read(); exec(src[:src.index('if len(sys.argv) < 3')])
n = 16; ok = True; rng = np.random.default_rng(1); x = np.tile((np.arange(n) + .5)/n, n); y = 1 + np.repeat((np.arange(n) + .5)/n, n)
rho = np.exp(4.6*(rng.random(n*n) - .5)); os.makedirs(run, exist_ok=True)
base = 'gamma 1.6666666666666667; Ri 0.5; Re 0.5; mu0 1; eta 0.05; chargeToMass 2; twoTemperature true; heatExchange false; massRatio 0.01; electronDrift true; limiter firstOrder; reference { rho 1; U 1; b 1; L 1; }\n'
walls = lambda p: 'patches { ' + ' '.join(f'{b} {{ type wall; psi {p}; }}' for b in ('left', 'right', 'outer', 'inner')) + ' }\n'
def go(name, state, extra, p, walls=walls):
    f = os.path.abspath(f'{run}/{name}.txt'); np.savetxt(f, state, fmt='%.17g')
    d, l = case(name, (0., 1.), (1., 2.), n, n, base + extra + f'initial {{ rho 1; U (0 0 0); T 1; file "{f}"; fileHasTe true; }}\n' + walls(p)); c = np.genfromtxt(f'{d}/cells.csv', delimiter=',', names=True)
    assert np.allclose(c['rho'], state[:, 0]) and np.allclose(c['Te'], state[:, 5]), 'initial state'; return c
one = np.ones(n*n)
c = go('pressure', np.c_[rho, 0*one, 0*one, one, 0*one, one], 'deltaT 1; nSteps 0; ', 0); e = abs(c['r4']).max(); good = e < 1e-8; ok &= bool(good)
print(f'[B1] uniform Te, density uneven by {rho.max()/rho.min():.0f}: largest residual of the field {e:.1e}  {"PASS" if good else "FAIL"}')
S = np.c_[rho, 0*one, 0*one, one, .3*np.sin(3*x)*np.cos(2*y), 3*rho**(2/3)]          # entropy away from zero, or the error would not show
a, b = [go(f'drift_{k}', S, f'deltaT 1; nSteps 0; driftHeat false; driftFactor {k}; ', 0) for k in (0, 1)]; q = (c['x'] > 1.5/n) & (c['x'] < 1 - 1.5/n) & (c['r'] > 1 + 1.5/n) & (c['r'] < 2 - 1.5/n)
e, scale = abs(b['r5'] - a['r5'])[q].max(), abs(b['r4'] - a['r4'])[q].max(); good = e < 1e-10*max(scale, 1) and scale > 1e-3; ok &= bool(good)
print(f'[B2] uniform entropy per electron: drift changes the entropy residual by {e:.1e}, the field residual by {scale:.1e}  {"PASS" if good else "FAIL"}')
cond = lambda p: 'patches { ' + ' '.join(f'{b} {{ type wall; psi {p}; }}' for b in ('left', 'right')) + ' inner { type wall; } outer { type wall; } }\n'
a, b = [go(f'conductor_{k}', np.c_[rho, 0*one, 0*one, one, .7*one, one], f'deltaT 1; nSteps 0; electronPressure 0; driftFactor {k}; ', .7, cond) for k in (0, 1)]; c = b
e = max(abs(b['r4'] - a['r4']).max(), abs(b['r5'] - a['r5']).max()); good = e < 1e-8; ok &= bool(good)
print(f'[B3] conducting walls without current: drift changes the residuals of field and entropy by {e:.1e}  {"PASS" if good else "FAIL"}')
# uniform density, Te twice as large in the right half: the current carries entropy into one column next to the jump, the same per volume in every row
S = np.c_[one, 0*one, 0*one, one, .3 + .2*c['r']**2, np.where(np.tile(np.arange(n), n) < n//2, 1., 2.)]
a, b = [go(f'axial_{k}', S, f'deltaT 1; nSteps 0; electronPressure 0; driftFactor {k}; ', 0, cond) for k in (0, 1)]; q = np.isclose(c['x'], (n//2 + .5)/n) | np.isclose(c['x'], (n//2 - .5)/n)
d = abs(b['r5'] - a['r5'])[q].reshape(n, 2).max(1); e = abs(d/np.median(d) - 1).max(); good = e < 1e-8 and np.median(d) > 1e-3; ok &= bool(good)
print(f'[B4] conducting walls, uniform axial current: change of entropy from row to row {e:.1e} of its value  {"PASS" if good else "FAIL"}')
ring = np.minimum(np.minimum(np.arange(n*n) % n, n - 1 - np.arange(n*n) % n), np.minimum(np.arange(n*n)//n, n - 1 - np.arange(n*n)//n)) >= 3
S = np.c_[np.where(ring, rho, 1), 0*one, 0*one, one, .5 + np.where(ring, .4*(rng.random(n*n) - .5), 0), one]; w = {}
for k in ('true', 'false'):
    go(f'work_{k}', S, f'deltaT 1; nSteps 0; electronPressure 0; conservativeDrift {k}; ', .5); l = open(f'{run}/work_{k}/log.mpdFoam').read(); p = re.findall(r'(?m)^POWER (.*)', l)[-1].split(); w[k] = {p[i]: float(p[i+1]) for i in range(0, len(p), 2)}
e, scale = abs(w['true']['drift']), abs(w['false']['drift']); good = e < 1e-10*w['true']['driftSheet'] and w['true']['driftSheet'] > 0; ok &= bool(good)
print(f"[B5] power taken by the drift {e:.1e}, by its upwinding {w['true']['driftSheet']:.1e}, drift without the conservative form {scale:.1e}  {'PASS' if good else 'FAIL'}")
a, b = [go(f'heat_{k}', S, f'deltaT 1; nSteps 0; electronPressure 0; driftHeat {k}; ', .5) for k in ('false', 'true')]; heat = -((b['r5'] - a['r5'])*a['V']*.5*a['Te']).sum(); e = abs(heat/w['true']['driftSheet'] - 1); good = e < 1e-5; ok &= bool(good)
print(f"[B6] electrons receive what the upwinding of the drift takes from the field, relative difference {e:.1e}  {'PASS' if good else 'FAIL'}")
print('BALANCE_' + ('PASS' if ok else 'FAIL'))
