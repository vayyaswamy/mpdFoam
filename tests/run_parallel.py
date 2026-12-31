"""Checks that two-fluid solutions do not depend on the number of processes. Run run_two.py and run_sheath.py in the same folder first.
Usage: run_parallel.py <run folder of run_two.py>"""
import os, shutil, subprocess, sys, numpy as np
run = os.path.abspath(sys.argv[1]); ok = True
def solve(name, n):
    s, d = f'{run}/{name}', f'{run}/{name}_np{n}'; shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(s, d, ignore=shutil.ignore_patterns('processor*', 'log.*', 'cells.csv')); ny = 1 if n < 4 else 2
    open(f'{d}/system/decomposeParDict', 'w').write('FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }\n'
        f'numberOfSubdomains {n}; method hierarchical; decomposer hierarchical; distributor hierarchical; hierarchicalCoeffs {{ n ({n//ny} {ny} 1); delta 0.001; order xyz; }}\n')
    c = f'mpirun --oversubscribe --bind-to none -np {n} mpdFoam -case {d} -parallel' if n > 1 else f'mpdFoam -case {d}'
    if n > 1: subprocess.run(f'decomposePar -force -case {d} > {d}/log.decompose 2>&1', shell=True)
    subprocess.run(f'{c} > {d}/log.mpdFoam 2>&1', shell=True)
    return np.genfromtxt(f'{d}/cells.csv', delimiter=',', names=True) if os.path.exists(f'{d}/cells.csv') else None
for name in ('two_annulus_q2_none_32', 'two_axis_q2_none_32', 'two_ion_axis_32_none_True', 'two_viscosity_Braginskii_axis_32_none', 'field_32_-1.0_1_0', 'field_32_-3.0_1_0'):       # the last two: wall sheath, repelling and attracting
    a = solve(name, 1)
    for n in (2, 4, 8):
        b = solve(name, n)
        if a is None or b is None: print(f'{name} on {n} processes: no result'); ok = False; continue
        e = max(abs(a[k]-b[k]).max() for k in ('rho', 'ux', 'ur', 'T', 'b', 'Te')); ok &= bool(e < 1e-7)
        print(f'{name} on {n} processes: largest difference from one process {e:.1e}', flush=True)
print('PARALLEL', 'PASSED' if ok else 'FAILED')
