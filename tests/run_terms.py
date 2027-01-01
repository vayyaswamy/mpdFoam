"""One group of the last tests of run_two.py, so that they can run side by side. Usage: run_terms.py <run folder> <name of a T7 case | exact>"""
import os, sys
two_ = open(os.path.dirname(os.path.abspath(__file__)) + '/run_two.py').read()
exec(two_[:two_.index('J = [(t, r, qm')]); SLANT = 0.
rest = two_[two_.index('def more(a):'):]; i = rest.index('for what, x in ('); j = rest.index("Q = [(tag, r, 32, 'firstOrder', 'both'"); name = sys.argv[2]
exec(next(q for q in two_.split('\n') if q.startswith('ION = '))); exec(rest[:i])
if name == 'exact': exec(rest[j:])
else:
    a = 'for tag, r in ('; loop = rest[i:j]; assert f"('{name}'" in loop, name
    exec(loop.replace('    ' + a, f'    if what != {name!r}: continue\n    ' + a, 1)); print('TERM_DONE', name)
