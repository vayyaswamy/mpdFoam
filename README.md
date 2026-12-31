# mpdFoam

A coupled implicit solver for self-field magnetoplasmadynamic (MPD) thrusters, released as an add-on library and application for
[OpenFOAM-10](https://openfoam.org) with [PETSc](https://petsc.org).

**Status: under development.** The equations below are implemented and tested on problems with known solutions. Computed thrust has been compared with
measurements on two argon thrusters and current lines on a third. The terminal voltage is not predicted, since the anode fall is missing. See *Known limits*.

## What it solves

Axisymmetric flow with an azimuthal magnetic field, in one block matrix for all cells:

- quasi-neutral ions and electrons, with ion mass and momentum, and separate ion and electron temperatures;
- electron velocity from Ampere's law, and the electric field from the electron momentum equation (Hall and electron-pressure terms, no electron inertia);
- the magnetic field through `b = B_theta/r`, which behaves as a conserved scalar;
- ionization equilibrium (Saha) at the electron temperature, for any number of stages with their excited levels;
- Spitzer or constant resistivity, with a constant or a local Coulomb logarithm (`coulombLogarithm { reference 7; }`), collisional heat exchange, Braginskii or constant heat conduction, and Braginskii or constant ion viscosity;
- walls that are insulators or metals, optionally behind a sheath: electron heat loss, sheath voltage in the field equation, and the energy of ions that
  recombine on the wall;
- inlets for gas that is colder than its electrons.

Each two-fluid term has a switch. With all of them off, the equations are those of single-fluid resistive MHD.

The steady state is found with pseudo-time steps that grow into Newton steps. The matrix comes from automatic differentiation of the first-order part.
With `newtonKrylov true`, GMRES works on the full residual with that matrix as preconditioner, which second-order fluxes need. `limiter smooth` is
`vanLeer` with its corners rounded over `limiterWidth`, and `lineSearch true` shortens steps that do not lower the residual.
`patience` ends a steady solve without progress and prints the cell with the largest residual. Transients use BDF2 with variable steps (`deltaT`, `maxDeltaT`, `nSteps`).
The current, the strength of the electron drift, the order of the scheme, the sheath voltage or the anomalous resistivity (`waves`) can be changed in steps with a predictor, up or down (`last`),
and `arcLength true` follows a branch that turns back. The equations are written out in `src/mpd/mhdModel.H`.

The electron drift is built from values at the cell corners, so the current is conserved exactly. It carries `j/e` electrons through every face, so it
neither makes nor loses electrons, and the electron pressure drives no field where the electron temperature is uniform, however uneven the density.
`tests/run_balance.py` checks both.

For a pure `B_theta` the drift is a Burgers equation for `psi = r B_theta`, so the field steepens into current sheets where `ne r^2` varies. Three measures
keep the error of such a sheet small (all on by default):

- `conservativeDrift`: the central flux exchanges no power with the field between interior cells, for any density (test B5);
- `driftFitting`: the upwinding is multiplied by `coth(Pe/2) - 2/Pe` with the cell Peclet number `Pe = mu0 v dn/eta`, so it acts only where the resistivity does not
  resolve the sheet;
- `driftHeat`: the power that this upwinding takes from the field heats the electrons (test B6).

They do not replace cells that resolve the sheet. `POWER` in the log divides the power (W per wedge) brought in by the current into the flow, the resistivity, the electron
pressure, the sheath and the numerical parts `upwinding`, `drift` and `driftSheet`. The last three should be small. `powerFaces N` lists the N faces with the largest drift part.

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
python3 tests/run_balance.py run/two              # drift and electron pressure make no entropy or field of their own
python3 tests/run_sheath.py run/two               # wall sheath and inlet against reference solutions
python3 tests/run_parallel.py run/two             # same answer on 1 to 8 processes, after the two before
python3 cases/benchmark/run_benchmark.py run/bench
```

## Example

`cases/benchmark` sets up the Princeton full-scale benchmark thruster with 6 g/s of argon. By default it runs 8 kA with current only on the lip of the
anode, as in the modified thruster of Gallimore (Princeton thesis, 1992), first without electron drift and then with it. A last
step changes to second-order fluxes. All steps should report `CONVERGED`, and the last gives a thrust of about 21.4 N and a plasma voltage of about 26.1 V. It prints thrust and plasma
voltage beside the thrust and voltage fits of Choueiri and Ziemer (2001), which hold from about 11 to 23 kA for the standard anode. The measured voltage
includes the electrode falls and the leads, so it is not the plasma voltage.

To call the solver from your own application, link `libmpd` and use `mpd::solve(runTime, mesh)` from `mpdSolver.H`.

## Known limits

- Ionization is in equilibrium, and neutral atoms move with the ions. Electron collisions with neutrals, the thermal force and radiation are left out.
- `transverseResistivity 1;` gives the resistivity its dependence on the electron Hall parameter (Braginskii, Z = 1, 0.51 without a field and 1 in a strong one). It is off by
  default, and then the value for a strong field is used everywhere, which overstates the voltage of a weakly magnetized plasma. Continuation parameter `transverse`.
- Options for numerical experiments, off by default and not meant as physical models: `hallForce` (factor on j x B/(e ne) in the field equation alone), `heldResistivity 1; heldTemperature <K>;`
  (collisional resistivity without its dependence on Te), `attractingSheath` (sheath above the random electron flux: 0 continues the logarithm, 1 has no voltage, a negative value adds a steep one).
  `continuation { maxStep ...; }` limits the growth of the step.
- With second-order fluxes, steady states near a current sheet at the anode are often not found. First-order fluxes (`limiter firstOrder`) are more robust there.
- There is no turbulence model. `anomalousResistivity { threshold 1.5; width 0.3; maxHall 11; factor 1; }` adds the resistivity of current-driven waves of
  Choueiri, Phys. Plasmas 6, 2290 (1999), to the current and its heating. It is off by default.
- The full electron drift needs fine cells where the field forms a sheet, which is the anode lip of a thruster. The `POWER` line shows the numerical parts of the
  voltage (`drift`, `driftSheet`, `upwinding`); if they are not small, refine there.
- With second-order fluxes the benchmark thruster converges with current on the anode lip only, up to about 18 kA at 6 g/s. With the whole anode face conducting it
  converges with first-order fluxes only, and a flared anode needs an insulated downstream face.
- `limiter smooth` does not converge on the 50-cell channel test.
- The sheath voltage follows a logarithmic law also where a wall collects more than the random electron flux, so the current is not strictly limited there.
- Raising the current in steps can fail at the first step. The solver then goes on with the next current from the initial state.

## License

GPL-3.0-or-later, see `COPYING`. Copyright (C) 2026 Venkattraman Ayyaswamy.

This offering is not approved or endorsed by OpenCFD Limited, producer and distributor of the OpenFOAM software via www.openfoam.com, and owner of the
OPENFOAM and OpenCFD trade marks.
