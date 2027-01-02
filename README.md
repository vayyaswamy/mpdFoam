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

## Set up and run a thruster

A thruster is one file, `case.yaml`, with the electrodes, the inlets, the mass flow and the current, in the style of the case files of SOMAFOAM. `mpdcase.py` writes all
OpenFOAM input files from it. It needs Python 3.8 or newer with numpy, scipy, matplotlib and yaml.

```
python3 mpdcase.py new mycase                  # a commented case.yaml to start from, or: new mycase --like flared
python3 mpdcase.py check mycase/case.yaml      # draws the mesh with every boundary labeled, mycase/mesh.png
python3 mpdcase.py setup mycase/case.yaml      # writes the input files of every stage, without running them
python3 mpdcase.py run mycase/case.yaml        # sets up and runs: steady state, then the sweep in current if the file has one
```

    geometry:
      cathode: {radius: 0.95cm, length: 10cm}
      anode:
        profile: [[0cm, 5cm], [20cm, 5cm]]   # inner surface as points [x, r], from where the anode starts to the exit plane
        outerRadius: 7cm                     # of the downstream face
        conductingTo: face                   # face, bore (insulated face), or the radius up to which the faces conduct
      chamber: {radius: 6.4cm}               # only for an anode that starts downstream of the backplate
      plume: {length: 40cm, radius: 15cm}    # end of the domain
      inlets:                                # rings in the backplate, share: part of the mass flow
        - {from: 0.95cm, to: 5cm, share: 1}
    gas: {mdot: 6g/s, temperature: 0.06eV, electronTemperature: 0.6eV}
    run:
      current: 12kA
      sweep: [8kA, 20kA]                     # optional
      model: standard                        # or full: local Coulomb logarithm and anomalous resistivity
      order: 1                               # or 2, with limiter: minmod, vanAlbada or vanLeer
      np: 4
      start: other/drift                     # optional: a stage folder or a state in a file, on any mesh, in place of the uniform flow
    mesh: {cell: 3.5mm, lipCell: 1.2mm}      # or nx, gx, nr, gr: cells and expansion ratios of the blocks that check prints
    foam: {hallForce: 0}                     # optional: any other entry of constant/mpdProperties

Quantities take units (`m cm mm um`, `A kA`, `kg/s g/s mg/s`, `K eV`), and a bare number is in SI units. Lengths are measured from the backplate and the axis.
Values can be changed without editing the file, for example `run mycase --current 15kA --mdot 3g/s --model full --refine 1.5 --np 8 --out fine`. `--start mycase/drift`
begins from an earlier state on any mesh, which is often the way to a finer mesh.

The full equations rarely converge from a uniform flow, so the steady state is reached in stages. The gas is cooled in steps without electron drift, then the drift, the
anomalous resistivity and the order of the fluxes are raised. Where a stage stalls, other routes are tried, beginning with the full drift at once and damped steps. The results are written next to `case.yaml`:

- `result.txt`: thrust, plasma voltage, specific impulse and efficiency, and the current at which the voltage starts to rise steeply;
- `sweep.csv`: thrust, voltage and the division of the voltage at every current;
- `result.png`: electron density, electron temperature, current lines and the curves of the sweep;
- one folder per stage with the complete OpenFOAM case, its log and `cells.csv`.

| Example in `cases` | Thruster |
|---|---|
| `benchmark` | Princeton full-scale benchmark thruster, standard model, 9 to 19 kA. Starts from a state that is supplied |
| `onset` | the same with the full model and second-order fluxes, to the steep increase of the voltage |
| `villani` | long straight thruster of Villani with measured current lines, 15 kA |
| `flared` | Princeton flared-anode thruster, 15 to 30 kA |
| `narrow_anode`, `wide_anode`, `long_cathode`, `thick_lip` | the thruster of `onset` with one electrode dimension changed, first-order fluxes, 12 or 10 to 27 kA |

Expected results, for the plasma voltage without the cathode fall and the leads:

| Example | Current | Thrust | Voltage | Steep increase of the voltage |
|---|---|---|---|---|
| `benchmark` | 12 kA | 30.4 N | 28.5 V | from about 17.5 kA |
| `onset` | 12 kA | 30.9 N | 28.7 V | from about 15.7 kA, also with `--refine 1.5` and 2 |
| `villani` | 15 kA | 41.6 N | 29.0 V | no sweep |
| `flared` | 15 kA | 39.0 N | 24.2 V | none up to 30 kA with first-order fluxes |
| `narrow_anode` | 12 kA | 27.9 N | 25.9 V | from about 24.7 kA |
| `wide_anode` | 12 kA | 33.4 N | 33.2 V | from about 17.3 kA |
| `long_cathode` | 12 kA | 30.5 N | 27.9 V | from about 21.4 kA |
| `thick_lip` | 10 kA | 23.2 N | 21.7 V | from about 23.6 kA |

The start of the steep increase varies by about 0.3 kA with the steps of the sweep.

The tool covers a rod cathode, an anode with any inner profile r(x) and a flat downstream face, an optional chamber in front of the anode, and argon. For other geometries, use any
OpenFOAM mesh of a 5 degree wedge and take `constant/mpdProperties` of one of these cases as the pattern.

## Tests

```
python3 tests/run_verify.py run/verify            # single-fluid tests with known solutions
python3 tests/run_two.py run/two                  # manufactured two-fluid solutions
python3 tests/run_balance.py run/two              # drift and electron pressure make no entropy or field of their own
python3 tests/run_sheath.py run/two               # wall sheath and inlet against reference solutions
python3 tests/run_parallel.py run/two             # same answer on 1 to 8 processes, after the two before
python3 tests/run_terms.py run/terms_waves waves  # closure terms: transverse, waves, waves_threshold, waves_ionization, buneman, buneman_threshold, Coulomb_logarithm, exact
python3 tests/run_benchmark.py run/bench          # benchmark thruster at 8 kA with second-order fluxes, about 21.4 N and 26.0 V
```

## Use in other applications

To call the solver from your own application, link `libmpd` and use `mpd::solve(runTime, mesh)` from `mpdSolver.H`.

## Known limits

- Ionization is in equilibrium, and neutral atoms move with the ions. Electron collisions with neutrals, the thermal force and radiation are left out.
- `transverseResistivity 1;` gives the resistivity its dependence on the electron Hall parameter (Braginskii, Z = 1, 0.51 without a field and 1 in a strong one). It is off by
  default, and then the value for a strong field is used everywhere, which overstates the voltage of a weakly magnetized plasma. Continuation parameter `transverse`.
- Options for numerical experiments, off by default and not meant as physical models: `hallForce` (factor on j x B/(e ne) in the field equation alone), `heldResistivity 1; heldTemperature <K>;`
  (collisional resistivity without its dependence on Te), `attractingSheath` (sheath above the random electron flux: 0 continues the logarithm, 1 has no voltage, a negative value adds a steep one).
  `continuation { maxStep ...; }` limits the growth of the step.
- Limiters for second-order fluxes: `vanLeer`, `minmod`, `vanAlbada`, `MC`, `superbee`, `venkatakrishnan` (threshold `limiterNoise`, default 0.01) and `smooth`. For the benchmark
  thruster, the first three converge from 8 to about 15 kA in the standard model, and `minmod` and `vanAlbada` in the full model to about 16 kA, shortly after the steep increase of the voltage has started. The others found no steady state at
  12 kA. Near a current sheet at the anode, `limiter firstOrder` is more robust, but it delays the steep increase: on the standard mesh it starts at 21.4 kA
  instead of 15.7 kA.
- There is no turbulence model. `anomalousResistivity { threshold 1.5; width 0.3; maxHall 11; factor 1; }` adds the resistivity of current-driven waves of
  Choueiri, Phys. Plasmas 6, 2290 (1999), to the current and its heating. It is off by default.
  The theory describes waves in an ionized plasma. With `ionizationRange (0.02 0.1);` in the same dictionary, the addition fades out between 0.1 and 0.02 free electrons per
  heavy particle. Without it, the waves also act on the cold gas behind an anode, which can keep a run from converging.
- `bunemanResistivity { factor 0.5; threshold 1; width 0.5; }` adds a resistivity with the collision frequency `factor` (m_e/m_i)^1/3 times the electron plasma frequency where the electrons
  drift faster than about `threshold` (k Te/m_e)^1/2, which the model of massless electrons allows in the thin plasma beside an anode near onset. It is off by default, needs SI units, and
  changed the voltage of the benchmark thruster at the start of the steep increase by about 0.1 V. Continuation parameter `buneman`: raise it in steps from a converged state.
- The full electron drift needs fine cells where the field forms a sheet, which is the anode lip of a thruster. The `POWER` line shows the numerical parts of the
  voltage (`drift`, `driftSheet`, `upwinding`); if they are not small, refine there.
- With the whole anode face conducting, the benchmark thruster
  converges with first-order fluxes only, and a flared anode needs an insulated downstream face.
- `limiter smooth` does not converge on the 50-cell channel test, and `MC` and `superbee` do not converge on any mesh of it. `minmod` stalls at a residual of 1.4e-9 on 400 cells.
- The sheath voltage follows a logarithmic law also where a wall collects more than the random electron flux, so the current is not strictly limited there.
- Raising the current in steps can fail at the first step. The solver then goes on with the next current from the initial state.

## License

GPL-3.0-or-later, see `COPYING`. Copyright (C) 2026 Venkattraman Ayyaswamy.

This offering is not approved or endorsed by OpenCFD Limited, producer and distributor of the OpenFOAM software via www.openfoam.com, and owner of the
OPENFOAM and OpenCFD trade marks.
