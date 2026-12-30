# mpdFoam

A coupled implicit solver for self-field magnetoplasmadynamic (MPD) thrusters, released as an add-on library and application for
[OpenFOAM-10](https://openfoam.org) with [PETSc](https://petsc.org).

**Status: under development.** The equations below are implemented and tested on problems with known solutions. A first comparison with a measured
thruster is under way (see *Example*), but the model is not validated yet, so do not use it for design. See *Known limits*.

## What it solves

Axisymmetric flow with an azimuthal magnetic field, in one block matrix for all cells:

- quasi-neutral ions and electrons, with ion mass and momentum, and separate ion and electron temperatures;
- electron velocity from Ampere's law, and the electric field from the electron momentum equation (Hall and electron-pressure terms, no electron inertia);
- the magnetic field through `b = B_theta/r`, which behaves as a conserved scalar;
- ionization equilibrium (Saha) at the electron temperature, for any number of stages with their excited levels;
- Spitzer or constant resistivity, collisional heat exchange, Braginskii or constant heat conduction, and Braginskii or constant ion viscosity;
- walls that are insulators or metals, optionally behind a sheath: electron heat loss, sheath voltage in the field equation, and the energy of ions that
  recombine on the wall;
- inlets for gas that is colder than its electrons.

Each two-fluid term has a switch. With all of them off, the equations are those of single-fluid resistive MHD.

The steady state is found with pseudo-time steps that grow into Newton steps. The matrix comes from automatic differentiation. Transients use BDF2, and the
current, the strength of the electron drift, the order of the scheme or the sheath voltage can be raised in steps with a predictor. The equations are written out in `src/mpd/mhdModel.H`.

The electron drift is built from values at the cell corners, so the current is conserved exactly and the electron pressure creates no magnetic field
where the density is uniform.

## Build

You need OpenFOAM-10 and PETSc (tested with 3.23) built with the same MPI, and Python 3 with numpy, scipy, matplotlib and sympy for the tests.

```
source /path/to/OpenFOAM-10/etc/bashrc
export PETSC_DIR=/path/to/petsc     # and PETSC_ARCH for a PETSc that was not installed under a prefix
./Allwmake
```

This builds `libmpd.so` and `mpdFoam` in your OpenFOAM user folders. Set `MPI_INC` if `mpicc -show` does not list the folder with `mpi.h`.

## Run

`mpdFoam` reads the mesh and `constant/mpdProperties`, and writes `cells.csv` with one line per cell. The scripts write complete cases that serve as examples:

```
python3 tests/run_verify.py run/verify            # single-fluid tests with known solutions
python3 tests/run_two.py run/two                  # manufactured two-fluid solutions
python3 tests/run_sheath.py run/two               # wall sheath and inlet against reference solutions
python3 tests/run_parallel.py run/two             # same answer on 1 to 8 processes, after the two before
python3 cases/benchmark/run_benchmark.py run/bench
```

## Example

`cases/benchmark` sets up the Princeton full-scale benchmark thruster with 6 g/s of argon. By default it runs 8 kA with current only on the lip of the
anode, as in the modified thruster of Gallimore (Princeton thesis, 1992), first without electron drift and then with it. A last
step towards second-order fluxes stops at about 88 % of them and reports `FAILED`, which is expected. It prints thrust and plasma
voltage beside the thrust and voltage fits of Choueiri and Ziemer (2001), which hold from about 11 to 23 kA for the standard anode. The measured voltage
includes the electrode falls and the leads, so it is not the plasma voltage.

To call the solver from your own application, link `libmpd` and use `mpd::solve(runTime, mesh)` from `mpdSolver.H`.

## Known limits

- Ionization is in equilibrium, and neutral atoms move with the ions. Electron collisions with neutrals, the thermal force and anomalous transport are left out.
- With full electron drift the thruster case converges with first-order fluxes, at 8 and 12 kA and 6 g/s with current on the lip only. It has not converged
  with second-order fluxes and full drift, nor with the whole anode face conducting, where the drift ramp stops at the outer rim.
- The sheath voltage follows a logarithmic law also where a wall collects more than the random electron flux, so the current is not strictly limited there.
- Raising the current in steps can fail at the first step. The solver then goes on with the next current from the initial state.

## License

GPL-3.0-or-later, see `COPYING`. Copyright (C) 2026 Venkattraman Ayyaswamy.

This offering is not approved or endorsed by OpenCFD Limited, producer and distributor of the OpenFOAM software via www.openfoam.com, and owner of the
OPENFOAM and OpenCFD trade marks.
