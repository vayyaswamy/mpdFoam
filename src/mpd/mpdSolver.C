/*---------------------------------------------------------------------------*\
Function
    mpd::solve

Description
    Coupled implicit finite-volume solver for a quasi-neutral plasma of ions and
    electrons, axisymmetric with an azimuthal magnetic field. See mhdModel.H
    for the equations. All unknowns of all cells are solved in one PETSc block
    matrix. The steady state is reached by pseudo-time steps that grow into
    Newton steps, transients by BDF2. The matrix is exact (automatic
    differentiation) except for the MUSCL and non-orthogonal parts, which are
    lagged. The electron drift uses psi and the electron pressure at the cell
    corners, so its rows reach all cells that share a corner. Input: constant/mpdProperties.

License
    mpdFoam is free software: you can redistribute it and/or modify it under the
    terms of the GNU General Public License as published by the Free Software
    Foundation, either version 3 of the License, or (at your option) any later
    version. It is distributed WITHOUT ANY WARRANTY. See the file COPYING.
    Copyright (C) 2026 Venkattraman Ayyaswamy
\*---------------------------------------------------------------------------*/
#include "fvCFD.H"
#include "wedgeFvPatch.H"
#include "emptyFvPatch.H"
#include "processorFvPatch.H"
#include "processorPolyPatch.H"
#include "wedgePolyPatch.H"
#include "PstreamBuffers.H"
#include "labelIOList.H"
#include "mpdSolver.H"
#include "mpdPetscSystem.H"
#include "mhdModel.H"
#include "mms.H"
#include "mms2.H"
#include "mmsNumeric.H"
#include "OFstream.H"
#include <vector>
#include <fstream>
#include <array>
#include <map>
#include <set>
using namespace mpd;
namespace
{
typedef std::array<double, NV> State;
typedef Dual<NV+2> D1;        // cell unknowns, d psi/d tau, d pe/d tau
typedef Dual<2*NV+2> D2;

struct Face { label P, N, bc; double nx, nr, S, x, r, w; label f = -1; label a = -1, b = -1; double len = 0, rm = 1; };   // f: mesh face, a to b: corners along tau
// Corner of the cells in the x-r plane: weights of the cells around it, or a given psi (fixed), or the exact solution
struct Corner { double x, r; bool fixed, exact; double psi; std::vector<label> c; std::vector<double> w; };
enum { WALL, FIXED, MASSFLOW, OUTLET, EXACT };
struct Bc { word name; double sum[NV+1]; int type; bool noSlip; bool sheath; bool ionLoss; bool psiFixed; double psi; bool TFixed; double T; double Te; double G; double pOut; State W; };

struct Exact
{
    word name; double k, I, a, t; Gas m;
    State operator()(double x, double r) const
    {
        State W; W.fill(0);
        if (name == "mms") mmsState(x, r, W.data());
        else if (name == "mms2") { mms2State(x, r, W.data()); W[4] *= m.mmsB; return W; }
        else if (name == "bennett")
        {
            const double s = r*r + a*a, p = m.mu0*I*I*a*a/(8*sqr(constant::mathematical::pi)*s*s);
            W[0] = std::log(p/(m.Ri + m.Re)); W[4] = m.mu0*I/(2*constant::mathematical::pi*s);
        }
        else if (name == "bessel")
            W[4] = (r > 1e-8 ? ::j1(k*r)/r : 0.5*k)*std::exp(-m.eta0*k*k*t/m.mu0);
        W[LTE] = W[LTI];
        return W;
    }
};

}   // End anonymous namespace

bool mpd::solve(Foam::Time& runTime, Foam::fvMesh& mesh)
{
    using Foam::min; using Foam::max; using mpd::min; using mpd::max;     // for numbers and for Dual

    IOdictionary dict(IOobject("mpdProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE));
    Gas m;
    m.g = dict.lookup<scalar>("gamma"); m.Ri = dict.found("Ri") ? dict.lookup<scalar>("Ri") : dict.lookup<scalar>("R"); m.Re = dict.lookupOrDefault<scalar>("Re", 0); m.mu0 = dict.lookup<scalar>("mu0");
    m.eta0 = dict.lookup<scalar>("eta"); m.Teta = dict.lookupOrDefault<scalar>("Teta", 0); m.kappa = dict.lookupOrDefault<scalar>("kappa", 0);
    m.twoT = dict.lookupOrDefault<Switch>("twoTemperature", false); m.qm = dict.lookupOrDefault<scalar>("chargeToMass", 0);
    m.kappaE = dict.lookupOrDefault<scalar>("kappaE", 0); m.mr = dict.lookupOrDefault<scalar>("massRatio", 0);
    m.hallPe = dict.lookupOrDefault<scalar>("electronPressure", 1); const bool fieldUpwind = dict.lookupOrDefault<Switch>("fieldUpwind", true);
    m.hall = dict.lookupOrDefault<scalar>("driftFactor", 1); const word energy = dict.lookupOrDefault<word>("energy", m.twoT ? "separate" : "fluid");      // separate | fluid | total
    if ((energy != "separate" || !m.twoT) && energy != "fluid" && energy != "total") FatalErrorInFunction << "energy " << energy << " is not possible here" << exit(FatalError);
    m.ionE = energy == "separate"; m.fluidE = energy != "total";
    m.braginskii = dict.lookupOrDefault<Switch>("braginskii", false); m.exchange = dict.lookupOrDefault<Switch>("heatExchange", m.twoT);
    const bool hall = dict.lookupOrDefault<Switch>("electronDrift", false);
    m.viscous = dict.lookupOrDefault<Switch>("ionViscosity", false); m.mu = dict.lookupOrDefault<scalar>("mu", 0);
    if (m.viscous && (!m.ionE || (m.mu <= 0 && !m.braginskii))) FatalErrorInFunction << "ionViscosity needs energy separate, and braginskii or mu" << exit(FatalError);
    Ionization ionization;
    if (dict.found("ionization"))
    {
        const dictionary& d = dict.subDict("ionization"); if (!m.ionE) FatalErrorInFunction << "ionization needs twoTemperature and energy separate" << exit(FatalError);
        if (mag(m.g - 5.0/3.0) > 1e-9) FatalErrorInFunction << "ionization needs gamma 5/3" << exit(FatalError);
        const double eV = d.lookupOrDefault<scalar>("eV", 1.602176634e-19/1.380649e-23), e = 1.602176634e-19, kB = 1.380649e-23, h = 6.62607015e-34;    // eV: K per unit of energy
        if (!d.found("saha") && (m.qm <= 0 || m.mr <= 0)) FatalErrorInFunction << "ionization needs chargeToMass and massRatio" << exit(FatalError);
        ionization.lnSaha = d.found("saha") ? std::log(d.lookup<scalar>("saha")) : std::log(2*e/m.qm) + 1.5*std::log(2*constant::mathematical::pi*(m.mr*e/m.qm)*kB/(h*h));
        const scalarList I(d.lookup("potentials")); const List<List<Pair<scalar>>> lv(d.lookup("levels"));
        if (lv.size() != I.size() + 1) FatalErrorInFunction << "levels must have one list more than potentials" << exit(FatalError);
        double x = 0; forAll(lv, k) { if (k) x += I[k-1]*eV; ionization.X.push_back(x); ionization.levels.push_back({}); for (const Pair<scalar>& q : lv[k]) ionization.levels.back().push_back({{q.first()*eV, q.second()}}); }
        m.ion = &ionization;
    }
    auto lneOf = [&m](const std::array<double, NV>& q) { return lnElectrons(m, q[LR], q[LTE]); };
    if ((hall || m.braginskii || m.exchange) && m.qm <= 0) FatalErrorInFunction << "chargeToMass is needed" << exit(FatalError);
    if (m.twoT && m.Re <= 0) FatalErrorInFunction << "two temperatures need Re > 0" << exit(FatalError);
    const bool conduct = m.braginskii || m.kappa > 0 || m.kappaE > 0; const double Rt = m.Ri + m.Re;
    const bool planar = dict.lookupOrDefault<Switch>("planar", false);
    const bool frozen = dict.lookupOrDefault<Switch>("frozenFlow", false);
    const bool residualOnly = dict.lookupOrDefault<Switch>("residualOnly", false);
    const bool kineticEnergy = m.ionE && dict.lookupOrDefault<Switch>("consistentKineticEnergy", true);
    const bool heatRow = m.ionE && dict.lookupOrDefault<Switch>("ionHeatRow", true);      // solve the energy row minus the kinetic energy of the mass and momentum rows. Same steady state, but a step cannot turn an error of the velocity into ion heat
    const bool numericSource = m.ion || dict.lookupOrDefault<Switch>("numericSource", dict.found("mmsField")); if (numericSource && !m.ionE) FatalErrorInFunction << "numericSource needs energy separate" << exit(FatalError);
    double sheathV = dict.lookupOrDefault<scalar>("sheathVoltage", 0);     // factor on the sheath voltage in the field equation, 0: the plasma at a conducting wall is an equipotential
    double order = dict.lookupOrDefault<scalar>("reconstruction", 1);     // factor on the reconstruction, 0: first-order fluxes
    const word limiter = dict.lookupOrDefault<word>("limiter", "none");   // none | vanLeer | firstOrder
    const double dt = dict.lookupOrDefault<scalar>("deltaT", 0);          // 0: steady
    const label nSteps = dt > 0 ? dict.lookup<label>("nSteps") : 1;
    const label maxIter = dict.lookupOrDefault<label>("maxIter", 200);
    const double tol = dict.lookupOrDefault<scalar>("tolerance", 1e-10);
    const double cfl0 = dict.lookupOrDefault<scalar>("CFL", 10), cflMax = dict.lookupOrDefault<scalar>("CFLmax", 1e12), cflMin = dict.lookupOrDefault<scalar>("CFLmin", 1e-5);
    const bool linearBnd = dict.lookupOrDefault<Switch>("linearBoundary", true);     // extrapolate linearly to the boundary faces, without limiter
    const double rejectBelow = dict.lookupOrDefault<scalar>("rejectBelow", 0);       // repeat a step with a smaller CFL if less than this part of it is allowed
    const double maxGrowth = dict.lookupOrDefault<scalar>("maxResidualGrowth", 0);   // undo a step after which the residual is larger by this factor, 0: never
    const double maxLog = dict.lookupOrDefault<scalar>("maxLogChange", 0.5);
    const dictionary& ref = dict.subDict("reference");
    const double rho0 = ref.lookup<scalar>("rho"), u0 = ref.lookup<scalar>("U"), b0 = ref.lookup<scalar>("b"), L0 = ref.lookup<scalar>("L");
    const double Qs[NV] = {rho0, rho0*u0, rho0*u0, rho0*u0*u0, b0, rho0}, Ws[NV] = {1, u0, u0, 1, b0, 1};

    m.mmsB = dict.lookupOrDefault<scalar>("mmsField", 1); Exact ex; ex.m = m; ex.t = 0; ex.k = ex.I = ex.a = 0; ex.name = dict.lookupOrDefault<word>("exactSolution", "none");
    if (ex.name == "bessel") ex.k = dict.lookup<scalar>("k");
    if (ex.name == "bennett") { ex.I = dict.lookup<scalar>("current"); ex.a = dict.lookup<scalar>("radius"); }

    // ---- geometry: x is the axis, y the radius
    const label nC = mesh.nCells();
    // ghost cells: one per processor face, numbered after the local cells
    struct Halo { label proc, first; labelList cells; };
    std::vector<Halo> halos; label nA = nC;
    forAll(mesh.boundary(), pi) if (isA<processorFvPatch>(mesh.boundary()[pi]))
    {
        const processorFvPatch& p = refCast<const processorFvPatch>(mesh.boundary()[pi]);
        halos.push_back({p.neighbProcNo(), nA, labelList(p.faceCells())}); nA += p.size();
    }
    auto swap = [&](auto& v)            // v: std::vector<std::array<double, K>> of size nA
    {
        if (!Pstream::parRun()) return;
        const label K = v[0].size(); PstreamBuffers bufs(Pstream::commsTypes::nonBlocking);
        for (const Halo& h : halos)
        {
            scalarList out(h.cells.size()*K); forAll(h.cells, i) for (label k = 0; k < K; k++) out[i*K+k] = v[h.cells[i]][k];
            UOPstream to(h.proc, bufs); to << out;
        }
        bufs.finishedSends();
        for (const Halo& h : halos)
        {
            UIPstream from(h.proc, bufs); scalarList in(from);
            forAll(h.cells, i) for (label k = 0; k < K; k++) v[h.first+i][k] = in[i*K+k];
        }
    };
    label start = nC; { labelList n(Pstream::nProcs(), 0); n[Pstream::myProcNo()] = nC; Pstream::listCombineGather(n, plusEqOp<label>()); Pstream::listCombineScatter(n); start = 0; for (label q = 0; q < Pstream::myProcNo(); q++) start += n[q]; }
    std::vector<label> gid(nA); { std::vector<std::array<double,1>> g(nA); for (label c = 0; c < nC; c++) g[c][0] = start + c; swap(g); for (label c = 0; c < nA; c++) gid[c] = label(g[c][0] + 0.5); }
    std::vector<double> xc(nA), rc(nA), V(nA), Sw(nA, 0.0);
    forAll(mesh.C(), c) { xc[c] = mesh.C()[c].x(); rc[c] = mesh.C()[c].y(); V[c] = mesh.V()[c]; }
    { std::vector<std::array<double,3>> g(nA); for (label c = 0; c < nC; c++) g[c] = {{xc[c], rc[c], V[c]}}; swap(g); for (label c = nC; c < nA; c++) { xc[c] = g[c][0]; rc[c] = g[c][1]; V[c] = g[c][2]; } }
    std::vector<Face> fs; std::vector<Bc> bcs;
    forAll(mesh.owner(), f)
    {
        const vector S = mesh.Sf()[f], C = mesh.Cf()[f]; const double s = mag(S);
        const label P = mesh.owner()[f], N = mesh.neighbour()[f]; const vector n = S/s;
        const double dP = n & (C - mesh.C()[P]), dN = n & (mesh.C()[N] - C);
        fs.push_back({P, N, -1, n.x(), n.y(), s, C.x(), C.y(), dN/(dP + dN), f});
    }
    forAll(mesh.boundary(), pi)
    {
        const fvPatch& p = mesh.boundary()[pi];
        if (isA<wedgeFvPatch>(p) || isA<emptyFvPatch>(p)) continue;
        if (isA<processorFvPatch>(p))
        {
            label g = -1; for (const Halo& h : halos) if (h.proc == refCast<const processorFvPatch>(p).neighbProcNo()) g = h.first;
            forAll(p, i)
            {
                const vector S = p.Sf()[i], C = p.Cf()[i]; const double s = mag(S), nx = S.x()/s, nr = S.y()/s; const label P = p.faceCells()[i], N = g + i;
                const double dP = nx*(C.x() - xc[P]) + nr*(C.y() - rc[P]), dN = nx*(xc[N] - C.x()) + nr*(rc[N] - C.y());
                fs.push_back({P, N, -1, nx, nr, s, C.x(), C.y(), dN/(dP + dN), p.start() + i});
            }
            continue;
        }
        const dictionary& d = dict.subDict("patches").subDict(p.name()); const word t(d.lookup("type"));
        Bc b; b.name = p.name(); b.W.fill(0); b.psiFixed = d.found("psi"); b.psi = d.lookupOrDefault<scalar>("psi", 0);
        b.noSlip = d.lookupOrDefault<Switch>("noSlip", false); b.sheath = d.lookupOrDefault<Switch>("sheath", false); b.ionLoss = d.lookupOrDefault<Switch>("ionLoss", false); b.TFixed = d.found("T"); b.T = d.lookupOrDefault<scalar>("T", 0); b.Te = d.lookupOrDefault<scalar>("Te", b.T); b.G = 0; b.pOut = d.lookupOrDefault<scalar>("p", 0);
        if (b.sheath && (t != "wall" || !b.TFixed || !m.ionE || m.qm <= 0)) FatalErrorInFunction << "sheath needs a wall with T, energy separate and chargeToMass" << exit(FatalError);
        if (b.ionLoss && (!b.sheath || !m.ion)) FatalErrorInFunction << "ionLoss needs a wall with sheath, and ionization" << exit(FatalError);
        if (t == "wall") b.type = WALL;
        else if (t == "outlet") b.type = OUTLET;
        else if (t == "exact") b.type = EXACT;
        else if (t == "massFlow") { b.type = MASSFLOW; b.G = d.lookup<scalar>("massFlux"); }
        else if (t == "fixedState")
        {
            b.type = FIXED; const vector U(d.lookup("U"));
            b.W[0] = std::log(d.lookup<scalar>("rho")); b.W[1] = U.x(); b.W[2] = U.y(); b.W[3] = std::log(b.T); b.W[LTE] = std::log(b.Te);
        }
        else FatalErrorInFunction << "unknown patch type " << t << exit(FatalError);
        const label id = bcs.size(); bcs.push_back(b);
        forAll(p, i)
        {
            const vector S = p.Sf()[i], C = p.Cf()[i]; const double s = mag(S);
            fs.push_back({p.faceCells()[i], -1, id, S.x()/s, S.y()/s, s, C.x(), C.y(), 1, p.start() + i});
        }
    }
    for (const Face& f : fs) { Sw[f.P] -= f.S*f.nr; if (f.N >= 0) Sw[f.N] += f.S*f.nr; }
    // The resistive flux of b varies as 1/r, so area times flux stays finite on the axis: it is
    // (eta/mu0) 2 b per unit angle and length. axisA is that angle times length, zero off the axis.
    std::vector<double> axisA(nA, 0.0);
    if (!planar)
    {
        std::vector<char> onAxis(nA, 0); const double eps = 1e-9*mesh.bounds().max().y();
        forAll(mesh.cellPoints(), c) forAll(mesh.cellPoints()[c], i) if (mag(mesh.points()[mesh.cellPoints()[c][i]].y()) < eps) onAxis[c] = 1;
        for (const Face& f : fs)
        {
            if (onAxis[f.P]) axisA[f.P] += f.S*f.nr/f.r;
            if (f.N >= 0 && onAxis[f.N]) axisA[f.N] -= f.S*f.nr/f.r;
        }
    }
    auto R1 = [&](double r) { return planar ? 1.0 : r; };
    // metric distance along the radius: psi is linear in r^2/2 for a uniform axial current
    auto ds = [&](double rP, double rN, double rf) { return planar ? rN - rP : 0.5*(rN*rN - rP*rP)/rf; };

    // least-squares gradients over the face neighbours (a direction without neighbours is dropped)
    std::vector<std::array<double,3>> G(nA, {{0, 0, 0}});
    for (const Face& f : fs) if (f.N >= 0)
    {
        const double dx = xc[f.N]-xc[f.P], dr = rc[f.N]-rc[f.P], w = 1/(dx*dx + dr*dr);
        for (label c : {f.P, f.N}) { G[c][0] += w*dx*dx; G[c][1] += w*dx*dr; G[c][2] += w*dr*dr; }
    }
    for (label c = 0; c < nC; c++)
    {
        auto& g = G[c];
        const double tr = g[0]+g[2], det = g[0]*g[2]-g[1]*g[1];
        if (det > 1e-8*tr*tr) g = {{g[2]/det, -g[1]/det, g[0]/det}};
        else { const double t2 = tr*tr; g = {{g[0]/t2, g[1]/t2, g[2]/t2}}; }
    }

    std::vector<double> joinOut(nC, 0.0);       // part of the cell volume covered by its faces along r, for the axis cells
    for (const Face& f : fs) for (label c : {f.P, f.N}) if (c >= 0 && c < nC && axisA[c] > 0) joinOut[c] += f.S*(c == f.P ? 1 : -1)*f.nr*(f.r*f.r - rc[c]*rc[c])/(2*f.r);

    /* ---- corners, for the electron drift. The drift flux of psi and pe through a face is the difference between its two
       corners. The current then is conserved exactly, and grad(pe)/n has no curl when n is uniform, as in the continuous
       equations. Differences of cell gradients lack the second property next to the axis and are unstable there. */
    std::vector<Corner> corners; std::vector<std::array<label, 2>> axisCorner(nC, {{-1, -1}});
    std::vector<label> starts(1, 0);
    // conducting walls with a sheath: faces of this process, and for either corner the faces that meet there (number in the list of all
    // processes, weight), which give the sheath voltage at the corner by interpolation along the wall
    struct Sheath { label f; std::vector<std::pair<label, double>> at[2]; double V, load; bool weak; }; std::vector<Sheath> sheaths; std::vector<label> sheathCols;
    struct Send { label proc; std::vector<label> cells; }; std::vector<Send> farSend, farRecv;  // cells known to this process only through a corner
    if (hall)
    {
        const double eps = 1e-9*mesh.bounds().max().y(); const pointField& pts = mesh.points();
        labelList at(mesh.nPoints(), -1), point;
        auto corner = [&](label p)
        {
            if (at[p] < 0) { at[p] = corners.size(); point.append(p); corners.push_back({pts[p].x(), pts[p].y(), false, false, 0, {}, {}}); }
            return at[p];
        };
        for (Face& f : fs)
        {
            label q[2], n = 0; forAll(mesh.faces()[f.f], i) { const label p = mesh.faces()[f.f][i]; if (pts[p].z() > -eps) { if (n == 2) FatalErrorInFunction << "faces need two corners in the x-r plane" << exit(FatalError); q[n++] = corner(p); } }
            if (n != 2) FatalErrorInFunction << "faces need two corners in the x-r plane" << exit(FatalError);
            const double along = -f.nr*(corners[q[1]].x - corners[q[0]].x) + f.nx*(corners[q[1]].r - corners[q[0]].r);
            f.a = along > 0 ? q[0] : q[1]; f.b = along > 0 ? q[1] : q[0]; f.len = std::abs(along); f.rm = planar ? 1 : 0.5*(corners[f.a].r + corners[f.b].r);
        }
        for (label c = 0; c < nC; c++) if (axisA[c] > 0)
        {
            label n = 0; for (label p : mesh.cellPoints()[c]) if (pts[p].y() < eps && n < 2) axisCorner[c][n++] = corner(p);
            if (n != 2) FatalErrorInFunction << "a cell touches the axis in one point only" << exit(FatalError);
            if (corners[axisCorner[c][0]].x > corners[axisCorner[c][1]].x) std::swap(axisCorner[c][0], axisCorner[c][1]);
        }
        // cells around each corner, and values given by the patches: rows (point, cell, x, r) and (point, -1 fixed or -2 exact, psi, 0)
        labelList global(mesh.nPoints()); forAll(global, i) global[i] = i;
        if (Pstream::parRun()) global = labelIOList(IOobject("pointProcAddressing", mesh.facesInstance(), polyMesh::meshSubDir, mesh, IOobject::MUST_READ, IOobject::NO_WRITE));
        DynamicList<scalar> mine, toAll; boolList shared(mesh.nPoints(), false);
        forAll(mesh.boundaryMesh(), pi) if (isA<processorPolyPatch>(mesh.boundaryMesh()[pi])) for (label p : mesh.boundaryMesh()[pi].meshPoints()) shared[p] = true;
        // a shared point can also touch this process at a point without processor face, so all boundary points are sent
        if (Pstream::parRun()) forAll(mesh.boundaryMesh(), pi) if (!isA<wedgePolyPatch>(mesh.boundaryMesh()[pi])) for (label p : mesh.boundaryMesh()[pi].meshPoints()) shared[p] = true;
        auto row = [&](label p, double a, double b, double c) { const scalar v[4] = {scalar(global[p]), a, b, c}; for (scalar q : v) { mine.append(q); if (shared[p]) toAll.append(q); } };
        forAll(point, i) for (label c : mesh.pointCells()[point[i]]) row(point[i], gid[c], xc[c], rc[c]);
        for (const Face& f : fs) if (f.N < 0) for (label k : {f.a, f.b})
        {
            const Bc& b = bcs[f.bc]; if (b.type == EXACT) row(point[k], -2, 0, 0); else if (b.psiFixed) row(point[k], -1, b.psi, 0);
        }
        List<scalarList> all(Pstream::nProcs()); all[Pstream::myProcNo()] = toAll; Pstream::gatherList(all); Pstream::scatterList(all); all[Pstream::myProcNo()] = mine;
        std::map<label, label> byGlobal; forAll(point, i) byGlobal[global[point[i]]] = i;
        std::vector<std::map<label, std::array<double, 2>>> around(corners.size());     // ordered, so that every process gets the same weights
        forAll(all, q) for (label i = 0; i < all[q].size(); i += 4)
        {
            const auto it = byGlobal.find(label(all[q][i] + 0.5)); if (it == byGlobal.end()) continue;
            Corner& k = corners[it->second]; const double a = all[q][i+1], b = all[q][i+2];
            if (a > -0.5) around[it->second][label(a + 0.5)] = {{b, all[q][i+3]}};
            else if (a < -1.5) k.exact = true;
            else { if (!k.fixed || mag(b) > mag(k.psi)) k.psi = b; k.fixed = true; }
        }
        // cells of other processes that are not ghosts
        { labelList n(Pstream::nProcs(), 0); n[Pstream::myProcNo()] = nC; Pstream::listCombineGather(n, plusEqOp<label>()); Pstream::listCombineScatter(n); forAll(n, q) starts.push_back(starts.back() + n[q]); }
        std::map<label, label> local; for (label c = nA - 1; c >= 0; c--) local[gid[c]] = c;
        std::set<label> far; for (const auto& m_ : around) for (const auto& e : m_) if (!local.count(e.first)) far.insert(e.first);
        List<labelList> ask(Pstream::nProcs()); { DynamicList<label> l; for (label g : far) l.append(g); ask[Pstream::myProcNo()] = l; } Pstream::gatherList(ask); Pstream::scatterList(ask);
        forAll(ask, q)
        {
            Send in{q, {}}, out{q, {}};
            for (label g : ask[Pstream::myProcNo()]) if (g >= starts[q] && g < starts[q+1]) { local[g] = gid.size(); in.cells.push_back(gid.size()); gid.push_back(g); }
            for (label g : ask[q]) if (q != Pstream::myProcNo() && g >= start && g < start + nC) out.cells.push_back(g - start);
            if (in.cells.size()) farRecv.push_back(in); if (out.cells.size()) farSend.push_back(out);
        }
        {
            List<scalarList> ends(Pstream::nProcs()); DynamicList<scalar> l;
            for (size_t i = 0; i < fs.size(); i++) if (fs[i].N < 0 && bcs[fs[i].bc].sheath && !bcs[fs[i].bc].psiFixed)
            { sheaths.push_back({label(i), {}, 0, 0, false}); l.append(global[point[fs[i].a]]); l.append(global[point[fs[i].b]]); l.append(fs[i].len); }
            ends[Pstream::myProcNo()] = l; Pstream::gatherList(ends); Pstream::scatterList(ends);
            for (Sheath& q : sheaths) for (label k = 0; k < 2; k++)
            {
                const label g = global[point[k ? fs[q.f].b : fs[q.f].a]]; label n = 0; double sum = 0;
                for (const scalarList& e : ends) for (label i = 0; i < e.size(); i += 3, n++) if (label(e[i] + 0.5) == g || label(e[i+1] + 0.5) == g) { q.at[k].push_back({n, 1/e[i+2]}); sum += 1/e[i+2]; }
                for (auto& e : q.at[k]) e.second /= sum;
            }
        }
        // weights that reproduce linear functions, constant in a direction without cells
        for (size_t i = 0; i < corners.size(); i++)
        {
            Corner& k = corners[i]; double sx = 0, sr = 0, xx = 0, xr = 0, rr = 0, sum = 0;
            for (const auto& e : around[i]) { const double dx = e.second[0] - k.x, dr = e.second[1] - k.r; sx += dx; sr += dr; }
            const double n = around[i].size(), mx = sx/n, mr = sr/n;
            for (const auto& e : around[i]) { const double dx = e.second[0] - k.x - mx, dr = e.second[1] - k.r - mr; xx += dx*dx; xr += dx*dr; rr += dr*dr; }
            const double tr = xx + rr, det = xx*rr - xr*xr; double lx = 0, lr = 0;       // mean value minus gradient times mean offset
            if (det > 1e-8*tr*tr) { lx = -(rr*mx - xr*mr)/det; lr = -(xx*mr - xr*mx)/det; }
            else if (tr > 0) { lx = -(xx*mx + xr*mr)/(tr*tr); lr = -(xr*mx + rr*mr)/(tr*tr); }
            for (const auto& e : around[i]) { const double w = 1/n + lx*(e.second[0] - k.x - mx) + lr*(e.second[1] - k.r - mr); k.c.push_back(local[e.first]); k.w.push_back(w); sum += w; }
            if (mag(sum - 1) > 1e-10) FatalErrorInFunction << "corner weights" << exit(FatalError);
        }
    }
    const label nB = gid.size();        // local cells, ghosts, and cells reached through corners
    auto swapFar = [&](std::vector<State>& v)
    {
        if (!Pstream::parRun() || !hall) return;
        PstreamBuffers bufs(Pstream::commsTypes::nonBlocking);
        for (const Send& q : farSend) { scalarList out(q.cells.size()*NV); for (size_t i = 0; i < q.cells.size(); i++) for (label k = 0; k < NV; k++) out[i*NV+k] = v[q.cells[i]][k]; UOPstream to(q.proc, bufs); to << out; }
        bufs.finishedSends();
        for (const Send& q : farRecv) { UIPstream from(q.proc, bufs); scalarList in(from); for (size_t i = 0; i < q.cells.size(); i++) for (label k = 0; k < NV; k++) v[q.cells[i]][k] = in[i*NV+k]; }
    };

    // number of each cell in the undecomposed mesh
    labelList cellNo(nC); forAll(cellNo, c) cellNo[c] = c;
    if (Pstream::parRun()) cellNo = labelIOList(IOobject("cellProcAddressing", mesh.facesInstance(), polyMesh::meshSubDir, mesh, IOobject::MUST_READ, IOobject::NO_WRITE));

    // ---- state
    std::vector<State> W(nB), Qn(nC), Qnn(nC);
    const dictionary& ini = dict.subDict("initial");
    forAll(mesh.C(), c)
    {
        if (ex.name != "none") { W[c] = ex(xc[c], rc[c]); continue; }
        const vector U(ini.lookup("U")); const double L = ini.lookupOrDefault<scalar>("psiLength", 0);
        W[c] = {{std::log(ini.lookup<scalar>("rho")), U.x(), U.y(), std::log(ini.lookup<scalar>("T")), 0, std::log(ini.lookup<scalar>("T"))}};
        const double psi = ini.lookupOrDefault<scalar>("psi", 0)*(L > 0 ? max(0.0, 1 - xc[c]/L) : 1.0);
        W[c][4] = psi/sqr(R1(rc[c]));
    }
    if (ini.found("file"))      // one line per cell: rho ux ur T psi Te
    {
        std::ifstream in(fileName(ini.lookup("file")).c_str()); std::vector<std::array<double,6>> all; std::array<double,6> a; const bool six = ini.lookupOrDefault<Switch>("fileHasTe", false);
        while (in >> a[0] >> a[1] >> a[2] >> a[3] >> a[4]) { if (six) in >> a[5]; else a[5] = a[3]; all.push_back(a); }
        for (label c = 0; c < nC; c++)
        {
            if (size_t(cellNo[c]) >= all.size()) FatalErrorInFunction << "initial file too short" << exit(FatalError);
            a = all[cellNo[c]];
            W[c] = {{std::log(a[0]), a[1], a[2], std::log(a[3]), a[4]/sqr(R1(rc[c])), std::log(a[5])}};
        }
    }
    const double shift = ini.lookupOrDefault<scalar>("shift", 0.1);     // start away from the exact state
    if ((ex.name == "mms" || ex.name == "mms2") && !residualOnly)      // start away from the solution
        forAll(mesh.C(), c) { W[c][0] += 2*shift*std::sin(5*xc[c]); W[c][3] -= shift; W[c][LTE] -= shift; W[c][1] *= 1 - shift; W[c][4] *= 1 + shift; }

    labelList dB(nC, 1), oB(nC, 0), one;
    for (const Face& f : fs) if (f.N >= nC) oB[f.P]++; else if (f.N >= 0) { dB[f.P]++; dB[f.N]++; }
    if (hall)
    {
        std::vector<std::vector<label>> cols(nC);
        for (const Face& f : fs) for (label row : {f.P, f.N}) if (row >= 0 && row < nC) for (label c : {f.P, f.N}) if (c >= 0) cols[row].push_back(gid[c]);
        for (const Face& f : fs) for (label row : {f.P, f.N}) if (row >= 0 && row < nC) for (label k : {f.a, f.b}) for (label c : corners[k].c) cols[row].push_back(gid[c]);
        for (label c = 0; c < nC; c++) if (axisA[c] > 0) for (label k : axisCorner[c]) for (label q : corners[k].c) cols[c].push_back(gid[q]);
        // a wall cell also depends on the cells that set the sheath voltage of the wall faces next to it
        {
            std::vector<std::vector<label>> all; List<labelList> l(Pstream::nProcs()); DynamicList<label> mine;
            for (const Sheath& q : sheaths) { const Face& f = fs[q.f]; std::set<label> g{gid[f.P]}; for (label k : {f.a, f.b}) for (label c : corners[k].c) g.insert(gid[c]); mine.append(g.size()); for (label c : g) mine.append(c); }
            l[Pstream::myProcNo()] = mine; Pstream::gatherList(l); Pstream::scatterList(l);
            for (const labelList& e : l) for (label i = 0; i < e.size(); i += e[i] + 1) { all.push_back({}); for (label j = 1; j <= e[i]; j++) all.back().push_back(e[i+j]); }
            for (const Sheath& q : sheaths) for (label k = 0; k < 2; k++) for (const auto& e : q.at[k]) for (label c : all[e.first]) cols[fs[q.f].P].push_back(c);
        }
        for (label c = 0; c < nC; c++)
        {
            std::sort(cols[c].begin(), cols[c].end()); cols[c].erase(std::unique(cols[c].begin(), cols[c].end()), cols[c].end());
            dB[c] = oB[c] = 0; for (label q : cols[c]) (q >= start && q < start + nC ? dB[c] : oB[c])++;
        }
    }
    labelList d(nC*NV), o(nC*NV); forAll(d, i) { d[i] = NV*dB[i/NV]; o[i] = NV*oB[i/NV]; }
    mpdLinear::petscSystem A(nC*NV, NV, d, o, dB, oB, "baij", false, "mpd", dict.lookupOrDefault<scalar>("linearTolerance", 1e-10), 1000, std::string(dict.lookupOrDefault<string>("petscOptions", "")));

    double load = 1;    // factor on every prescribed psi, i.e. on the current
    std::vector<State> Res(nA); std::vector<std::array<double, 2*NV>> grad(nA);
    typedef std::array<double, NV*NV> Block; std::vector<Block> diag(nA);
    const double t0 = L0/u0;
    // Optional budget of the electrons and of b in each cell, as rates of ln Te and b: transport of entropy by the ions and by the drift,
    // resistive heat, conduction, exchange, then b carried by the ions, by the drift, by the electron pressure, by resistivity
    const bool budget = dict.lookupOrDefault<Switch>("budget", false); std::vector<std::array<double, 9>> bud(budget ? nA : 0); std::vector<std::array<double, 4>> ibud(budget ? nA : 0);     // ibud: ion heat, by flow, by compression and friction, by conduction, from electrons

    // residual (integrated over cells) and, if jac, the matrix
    auto assemble = [&](bool jac)
    {
        swap(W); swapFar(W);
        for (label c = 0; c < nA; c++) { Res[c].fill(0); diag[c].fill(0); grad[c].fill(0); }
        for (auto& q : bud) q.fill(0);
        for (auto& q : ibud) q.fill(0);
        for (Bc& b : bcs) for (double& q : b.sum) q = 0;
        for (const Face& f : fs) if (f.N >= 0)
        {
            const double dx = xc[f.N]-xc[f.P], dr = rc[f.N]-rc[f.P], w = 1/(dx*dx + dr*dr);
            for (int k = 0; k < NV; k++) { const double q = w*(W[f.N][k]-W[f.P][k]); for (label c : {f.P, f.N}) { grad[c][2*k] += q*dx; grad[c][2*k+1] += q*dr; } }
        }
        for (label c = 0; c < nC; c++) for (int k = 0; k < NV; k++)
        {
            const double a = grad[c][2*k], b = grad[c][2*k+1];
            grad[c][2*k] = G[c][0]*a + G[c][1]*b; grad[c][2*k+1] = G[c][1]*a + G[c][2]*b;
        }
        swap(grad);
        auto recon = [&](label c, label o, const Face& f, int k)
        {
            const double ex_ = f.x - xc[c], er = f.r - rc[c], gx = grad[c][2*k], gr = grad[c][2*k+1];
            if (limiter == "firstOrder") return 0.0;
            if (o < 0 && !linearBnd) return 0.0;
            if (limiter == "none" || o < 0) return order*(gx*ex_ + gr*er);
            const double dx = xc[o]-xc[c], dr = rc[o]-rc[c], D = W[o][k]-W[c][k], U = 2*(gx*dx + gr*dr) - D;
            const double part = std::sqrt((ex_*ex_ + er*er)/(dx*dx + dr*dr));
            // Velocity: never beyond the middle of the two cells, or the friction in kineticFlux changes sign and takes heat from the ions
            // where the flow accelerates. That is the minmod limiter.
            if (kineticEnergy && (k == 1 || k == 2)) return D*U > 0 ? order*min(part, 0.5)*(mag(D) < mag(U) ? D : U) : 0.0;
            return D*U > 0 ? order*part*2*D*U/(D + U) : 0.0;
        };
        auto gradPsi = [&](label c, double& gx, double& gs)
        { const double r = R1(rc[c]); gx = r*r*grad[c][8]; gs = r*r*grad[c][9] + (planar ? 0 : 2*r*W[c][4]); };
        // psi at a face. It is reconstructed in x and r^2, in which psi is linear for a uniform current density and constant without current,
        // so the upwinding acts on the enclosed current and leaves a current-free field alone
        auto reconPsi = [&](label c, label o, const Face& f)
        {
            if (limiter == "firstOrder" || (o < 0 && !linearBnd)) return 0.0;
            double gx, gs; gradPsi(c, gx, gs); auto sq = [&](double r) { return planar ? r : 0.5*r*r; }; if (!planar) gs /= rc[c];
            const double ex_ = f.x - xc[c], es = sq(f.r) - sq(rc[c]); if (limiter == "none" || o < 0) return order*(gx*ex_ + gs*es);
            const double dx = xc[o]-xc[c], dS = sq(rc[o]) - sq(rc[c]), D = W[o][IB]*sqr(R1(rc[o])) - W[c][IB]*sqr(R1(rc[c])), U = 2*(gx*dx + gs*dS) - D, q = planar ? 1 : 1/f.r;
            return D*U > 0 ? order*std::sqrt((ex_*ex_ + es*es*q*q)/(dx*dx + dS*dS*q*q))*2*D*U/(D + U) : 0.0;
        };
        auto putG = [&](label row, label col, const double* v)       // col: global cell number
        {
            if (row >= nC) return;      // assembled by the neighbour
            if (gid[row] == col) { for (int i = 0; i < NV*NV; i++) diag[row][i] += v[i]; return; }
            double h[NV*NV]; if (heatRow && !frozen)       // the diagonal blocks are combined in the same way after the time terms
            {
                const State& q = W[row]; for (int i = 0; i < NV*NV; i++) h[i] = v[i];
                for (int j = 0; j < NV; j++) h[3*NV+j] += -q[1]*v[NV+j] - q[2]*v[2*NV+j] + 0.5*(q[1]*q[1] + q[2]*q[2])*v[j];
                v = h;
            }
            label r[NV], c[NV]; for (int k = 0; k < NV; k++) { r[k] = gid[row]*NV + k; c[k] = col*NV + k; }
            double s[NV*NV]; for (int i = 0; i < NV; i++) for (int j = 0; j < NV; j++) s[i*NV+j] = (frozen && i != IB) || (!m.twoT && i == LTE) ? 0 : v[i*NV+j]*t0/(V[row]*Qs[i])*Ws[j];
            A.add(NV, r, NV, c, s);
        };
        auto put = [&](label row, label col, const double* v) { putG(row, gid[col], v); };
        // psi and pe at the corners, and their differences per length from corner a to corner b
        std::vector<std::array<double, 3>> at(corners.size());       // third: 1/rho
        for (size_t i = 0; i < corners.size(); i++)
        {
            const Corner& k = corners[i]; const double r2 = planar ? 1 : k.r*k.r; double b = 0, pe = 0, v = 0;
            if (k.exact) { const State E = ex(k.x, k.r); const double l = lneOf(E); at[i] = {{E[IB]*r2, m.Re*std::exp(l + E[LTE]), std::exp(-l)}}; continue; }
            for (size_t j = 0; j < k.c.size(); j++) { const State& q = W[k.c[j]]; b += k.w[j]*q[IB]; const double l = lneOf(q); pe += k.w[j]*m.Re*std::exp(l + q[LTE]); v += k.w[j]*std::exp(-l); }
            at[i] = {{k.fixed ? load*k.psi : b*r2, pe, v}};
        }
        // derivatives of a row with respect to the cells around the corners: fPsi, fPe are its sensitivities to the two differences
        auto chain = [&](label row, double sign, label a, label b, double len, const double* fPsi, const double* fPe)
        {
            if (row >= nC) return;
            for (label side = 0; side < 2; side++)
            {
                const Corner& k = corners[side ? b : a]; if (k.exact) continue; const double z = sign*(side ? 1 : -1)/len, r2 = k.fixed ? 0 : planar ? 1 : k.r*k.r;
                for (size_t j = 0; j < k.c.size(); j++)
                {
                    const State& q = W[k.c[j]]; const Dual<2> l = lnElectrons(m, Dual<2>::var(q[LR], 0), Dual<2>::var(q[LTE], 1)); const double y = z*k.w[j]*m.Re*std::exp(l.v + q[LTE]), x = z*k.w[j]*r2; double v[NV*NV] = {0};
                    for (int i = 0; i < NV; i++) { v[i*NV+IB] = x*fPsi[i]; v[i*NV+LR] = y*fPe[i]*l.d[0]; v[i*NV+LTE] = y*fPe[i]*(1 + l.d[1]); }
                    putG(row, gid[k.c[j]], v);
                }
            }
        };
        if (jac) A.beginAssembly(0);

        // Conducting walls with a sheath: the plasma is at V above the metal, so the field along the wall is -dV/dtau, and the flux of b
        // through a face is (V_a - V_b)/(r len). V follows from the current that the face collects, at the full current for any driftFactor.
        if (sheathV > 0)
        {
            Gas mf = m; mf.hall = 1; List<scalarList> all(Pstream::nProcs()); DynamicList<scalar> mine;      // per face: V, number of cells, then for each its global number and the derivatives of V
            for (Sheath& q : sheaths)
            {
                const Face& f = fs[q.f]; const State& w = W[f.P]; D1 c[NV]; for (int k = 0; k < NV; k++) c[k] = D1::var(w[k], k);
                const D1 lnI = lnElectrons(m, c[LR], c[LTE]), Gn = exp(lnI)*drift(mf, D1::var((at[f.b][0] - at[f.a][0])/f.len, NV), lnI, f.rm), Gi = sheathCollected(m, lnI, c[LTI], c[LTE], D1(0.0));
                const D1 V = sheathVoltage(m, lnI, c[LTE], Gi, Gn, q.weak)*sheathV; q.V = V.v; q.load = (Gi.v + Gn.v)/(std::exp(lnI.v)*std::sqrt(m.Re*std::exp(w[LTE])/(2*M_PI*m.mr)));
                std::map<label, std::array<double, NV>> dV; for (int k = 0; k < NV; k++) dV[gid[f.P]][k] = V.d[k];
                for (label side = 0; side < 2; side++)
                {
                    const Corner& k = corners[side ? f.b : f.a]; if (k.exact || k.fixed) continue; const double z = (side ? 1 : -1)/f.len*(planar ? 1 : k.r*k.r)*V.d[NV];
                    for (size_t j = 0; j < k.c.size(); j++) { auto e = dV.insert({gid[k.c[j]], std::array<double, NV>{}}); e.first->second[IB] += z*k.w[j]; }
                }
                mine.append(V.v); mine.append(dV.size()); for (const auto& e : dV) { mine.append(e.first); for (double x : e.second) mine.append(x); }
            }
            all[Pstream::myProcNo()] = mine; Pstream::gatherList(all); Pstream::scatterList(all);
            std::vector<const scalar*> of; for (const scalarList& e : all) for (label i = 0; i < e.size(); i += 2 + (NV + 1)*label(e[i+1] + 0.5)) of.push_back(&e[i]);
            for (const Sheath& q : sheaths)
            {
                const Face& f = fs[q.f]; const double rf = R1(f.r), c0 = f.S/(f.len*rf); double F4 = 0;
                for (label k = 0; k < 2; k++) for (const auto& e : q.at[k])
                {
                    const scalar* v = of[e.first]; const double c = (k ? -1 : 1)*e.second*c0; F4 += c*v[0];
                    if (jac) for (label i = 0; i < label(v[1] + 0.5); i++)
                    {
                        const scalar* u = v + 2 + i*(NV + 1); double x[NV*NV] = {0}; for (int j = 0; j < NV; j++) x[IB*NV+j] = c*u[1+j];
                        putG(f.P, label(u[0] + 0.5), x);
                    }
                }
                Res[f.P][IB] += F4; Bc& b = bcs[f.bc]; b.sum[IB] += F4; b.sum[3] += F4*W[f.P][IB]*sqr(R1(rc[f.P]))/m.mu0; if (budget) bud[f.P][5] += F4;
            }
        }

        for (const Face& f : fs)
        {
            const double rf = R1(f.r);
            if (f.N >= 0)
            {
                D2 L[NV], Rr[NV], cP[NV], cN[NV], F[NV];
                for (int k = 0; k < NV; k++)
                {
                    cP[k] = D2::var(W[f.P][k], k); cN[k] = D2::var(W[f.N][k], NV + k);
                    L[k] = cP[k] + recon(f.P, f.N, f, k); Rr[k] = cN[k] + recon(f.N, f.P, f, k);
                }
                L[IB] = (cP[IB]*sqr(R1(rc[f.P])) + reconPsi(f.P, f.N, f))/(rf*rf); Rr[IB] = (cN[IB]*sqr(R1(rc[f.N])) + reconPsi(f.N, f.P, f))/(rf*rf);
                D2 pm, Fd, eP, eN;                          // eP, eN: outflow of fluid energy that differs between the two sides
                hll(m, L, Rr, f.nx, f.nr, rf, F, pm, Fd); if (kineticEnergy) kineticFlux(m, L, Rr, cP + 1, cN + 1, f.nx, f.nr, rf, pm, F);
                if (budget && kineticEnergy)
                {
                    const double u0 = W[f.P][1], v0 = W[f.P][2], u1 = W[f.N][1], v1 = W[f.N][2], fx = F[1].v - pm.v*f.nx, fr = F[2].v - pm.v*f.nr;
                    const double h = 0.5*((fx - 0.5*F[0].v*(u0 + u1))*(u0 - u1) + (fr - 0.5*F[0].v*(v0 + v1))*(v0 - v1)), th = F[3].v - 0.5*(fx*(u0 + u1) + fr*(v0 + v1)) + 0.25*F[0].v*(u0*u0 + v0*v0 + u1*u1 + v1*v1);
                    ibud[f.P][0] -= th*f.S; ibud[f.N][0] += th*f.S; ibud[f.P][1] += h*f.S; ibud[f.N][1] += h*f.S;
                }
                auto note = [&](int i, double a, double b) { if (budget) { bud[f.P][i] += a*f.S; bud[f.N][i] += b*f.S; } };     // outflow
                auto noteS = [&](int i, double Fs, double Fm) { note(i, Fs - Fm*entropy(m, W[f.P].data()), -Fs + Fm*entropy(m, W[f.N].data())); };
                noteS(0, F[5].v, F[0].v); note(5, F[4].v, -F[4].v);
                const double rP = R1(rc[f.P]), rN = R1(rc[f.N]), dx = xc[f.N]-xc[f.P], dr = rc[f.N]-rc[f.P], dS = ds(rc[f.P], rc[f.N], f.r);
                const double dn = f.nx*dx + f.nr*dS, dnT = f.nx*dx + f.nr*dr;
                double gx1, gs1, gx2, gs2; gradPsi(f.P, gx1, gs1); gradPsi(f.N, gx2, gs2);
                const double gx = f.w*gx1 + (1-f.w)*gx2, gs = f.w*gs1 + (1-f.w)*gs2;
                const double corr = gx*(dx - f.nx*dn) + gs*(dS - f.nr*dn);
                D2 dpsi = (cN[4]*(rN*rN) - cP[4]*(rP*rP) - corr)/dn;
                const D2 bf = cP[4]*f.w + cN[4]*(1-f.w), lTe = cP[LTE]*f.w + cN[LTE]*(1-f.w), lTi = cP[LTI]*f.w + cN[LTI]*(1-f.w);
                const Electrons<D2> qP = electrons(m, cP[LR], cP[LTE]), qN = electrons(m, cN[LR], cN[LTE]); auto mid = [&](const D2& a, const D2& b) { return D2(a*f.w + b*(1-f.w)); };
                const D2 lrf = mid(qP.lne, qN.lne), eta = resistivity(m, lTe, mid(qP.zeff, qN.zeff));      // lrf: electrons
                F[4] = F[4] - eta*dpsi/(m.mu0*rf*rf); note(8, -eta.v*dpsi.v/(m.mu0*rf*rf), eta.v*dpsi.v/(m.mu0*rf*rf));
                if (!m.fluidE) F[3] = F[3] - eta*bf*dpsi/(m.mu0*m.mu0);
                D2 hP, hN;                                  // electron heating per unit area on the two sides
                if (m.twoT || m.fluidE)
                {
                    // eta j^2 from the faces: the flux times the change of psi between the cell and the face. The sum over the faces of
                    // n (x_f - x_P) S is V times the unit tensor for cells of any shape, and the two sides add up to what the field loses.
                    const D2 q = eta*dpsi/(m.mu0*m.mu0*rf*rf); const double ax = f.x - xc[f.P], as = ds(rc[f.P], f.r, f.r), an = f.nx*ax + f.nr*(f.r - rc[f.P]);
                    const D2 toFace = dpsi*(dn*an/dnT) + gx*(ax - f.nx*(f.nx*ax + f.nr*as)) + gs*(as - f.nr*(f.nx*ax + f.nr*as));
                    hP = q*toFace; hN = q*(dpsi*dn + corr - toFace);
                }
                if (m.twoT) note(2, -hP.v/(m.Re*std::exp(W[f.P][LTE])), -hN.v/(m.Re*std::exp(W[f.N][LTE])));
                if (m.fluidE)       // work of the same magnetic force as in the momentum rows, resistive heat, and the field lost in the upwinding
                {
                    const D2 z = Fd*(cN[IB]*(rN*rN) - cP[IB]*(rP*rP))*(1/(2*m.mu0));      // <= 0, exactly what the field loses
                    eP = pm*(cP[1]*f.nx + cP[2]*f.nr); eN = D2(0.0) - pm*(cN[1]*f.nx + cN[2]*f.nr);
                    if (m.ionE) { hP = hP - z; hN = hN - z; } else { eP = eP + z; eN = eN + z; }        // it acts as a resistance, so it heats the electrons
                    if (!m.ionE) { eP = eP - hP; eN = eN - hN; }
                }
                if (m.viscous)
                {
                    D2 v0, v1, Gu[2][2], P[2][2], Pt; viscosity(m, lrf, lTi, lTe, D2(bf*rf), eta, mid(qP.fKi, qN.fKi), mid(qP.fY, qN.fY), v0, v1); const double nd[2] = {f.nx, f.nr};
                    for (int i = 0; i < 2; i++)
                    {
                        const double tx = f.w*grad[f.P][2+2*i] + (1-f.w)*grad[f.N][2+2*i], tr = f.w*grad[f.P][3+2*i] + (1-f.w)*grad[f.N][3+2*i];
                        const D2 jump = (cN[1+i] - cP[1+i] - (tx*dx + tr*dr))/dnT; Gu[i][0] = jump*nd[0] + tx; Gu[i][1] = jump*nd[1] + tr;
                    }
                    const D2 uf[2] = {cP[1]*f.w + cN[1]*(1-f.w), cP[2]*f.w + cN[2]*(1-f.w)}; stress(Gu, planar ? D2(0.0) : D2(uf[1]/f.r), v0, v1, P, Pt);
                    for (int i = 0; i < 2; i++) { const D2 t = P[i][0]*nd[0] + P[i][1]*nd[1]; F[1+i] = F[1+i] + t; F[3] = F[3] + t*(cP[1+i] + cN[1+i])*0.5; }
                }
                if (conduct)
                {
                    D2 ki, ke; conductivity(m, lrf, lTi, lTe, D2(bf*rf), eta, mid(qP.fKi, qN.fKi), mid(qP.fY, qN.fY), ki, ke);
                    auto normal = [&](int k)
                    {
                        const double TP = std::exp(W[f.P][k]), TN = std::exp(W[f.N][k]);
                        const double tx = f.w*TP*grad[f.P][2*k] + (1-f.w)*TN*grad[f.N][2*k], tr = f.w*TP*grad[f.P][2*k+1] + (1-f.w)*TN*grad[f.N][2*k+1];
                        return D2((exp(cN[k]) - exp(cP[k]) - (tx*(dx - f.nx*dnT) + tr*(dr - f.nr*dnT)))/dnT);
                    };
                    const D2 qe = ke*normal(LTE); { const D2 qi = ki*normal(LTI); F[3] = F[3] - qi; if (budget) { ibud[f.P][2] += qi.v*f.S; ibud[f.N][2] -= qi.v*f.S; } } if (!m.ionE) F[3] = F[3] - qe;
                    hP = hP + qe; hN = hN - qe; note(3, -qe.v/(m.Re*std::exp(W[f.P][LTE])), qe.v/(m.Re*std::exp(W[f.N][LTE])));
                }
                if (hall)
                {
                    const D2 dpsiT = D2::var((at[f.b][0] - at[f.a][0])/f.len, 2*NV), dpeT = D2::var((at[f.b][1] - at[f.a][1])/f.len, 2*NV+1);
                    const D2 wn = drift(m, dpsiT, lrf, f.rm); D2 bw = (wn.v > 0 ? L : Rr)[IB]*wn;
                    if (fieldUpwind)
                    {
                        const double v = std::abs(fieldSpeed(m, bf.v, rf, f.nx, std::exp(lrf.v), (at[f.b][2] - at[f.a][2])/f.len, planar));
                        bw = (L[IB] + Rr[IB])*0.5*wn - (Rr[IB] - L[IB])*(0.5*v);
                    }
                    {
                        const D2* U = wn.v > 0 ? L : Rr; const double e = -dpeT.v*std::exp(-lrf.v)*(m.hallPe*m.hall/(f.rm*m.qm)), q = std::exp(lnElectrons(m, U[LR], U[LTE]).v)*wn.v;
                        note(1, q*(driftEntropy(m, U).v - driftEntropy(m, W[f.P].data())), -q*(driftEntropy(m, U).v - driftEntropy(m, W[f.N].data()))); note(6, bw.v, -bw.v); note(7, e, -e);
                    }
                    driftFlux(m, wn, dpeT, wn.v > 0 ? L : Rr, lrf, bf, f.rm, planar ? 1 : f.rm*rf, F, bw);
                    if (m.fluidE && !m.ionE)   // w.grad(pe)
                    {
                        const D2 pf = exp(lrf + lTe)*m.Re;
                        eP = eP - wn*(pf - exp(cP[LR] + cP[LTE])*m.Re); eN = eN + wn*(pf - exp(cN[LR] + cN[LTE])*m.Re);
                    }
                }
                auto sides = [&](int i, const D2& a, const D2& b)       // row i of the two cells
                {
                    Res[f.P][i] += a.v; Res[f.N][i] += b.v; if (!jac) return;
                    double z[NV*NV]; auto one = [&](label row, label col, const D2& q, int off) { for (double& y : z) y = 0; for (int j = 0; j < NV; j++) z[i*NV+j] = q.d[off+j]; put(row, col, z); };
                    one(f.P, f.P, a, 0); one(f.P, f.N, a, NV); one(f.N, f.P, b, 0); one(f.N, f.N, b, NV);
                };
                // the heating enters the electron entropy of each side divided by its own temperature
                if (m.twoT) sides(LTE, hP*exp(-cP[LTE])*(-f.S/m.Re), hN*exp(-cN[LTE])*(-f.S/m.Re));
                if (m.fluidE) sides(3, eP*f.S, eN*f.S);
                double jP[NV*NV], jN[NV*NV], mP[NV*NV], mN[NV*NV];
                for (int i = 0; i < NV; i++)
                {
                    Res[f.P][i] += F[i].v*f.S; Res[f.N][i] -= F[i].v*f.S;
                    for (int j = 0; j < NV; j++) { jP[i*NV+j] = F[i].d[j]*f.S; jN[i*NV+j] = F[i].d[NV+j]*f.S; mP[i*NV+j] = -jP[i*NV+j]; mN[i*NV+j] = -jN[i*NV+j]; }
                }
                if (jac) { put(f.P, f.P, jP); put(f.P, f.N, jN); put(f.N, f.P, mP); put(f.N, f.N, mN); }
                if (jac && hall)
                {
                    double a[NV], b[NV]; for (int i = 0; i < NV; i++) { a[i] = F[i].d[2*NV]*f.S; b[i] = F[i].d[2*NV+1]*f.S; }
                    const double a3 = a[3];
                    a[3] = a3 + eP.d[2*NV]*f.S; chain(f.P, 1, f.a, f.b, f.len, a, b); a[3] = a3 - eN.d[2*NV]*f.S; chain(f.N, -1, f.a, f.b, f.len, a, b);
                }
            }
            else
            {
                Bc& b = bcs[f.bc]; const label P = f.P; const double rP = R1(rc[P]);
                D1 c[NV], I[NV], Wb[NV], F[NV], Q[NV], un, a, pm, Fd, eB, eOut;          // eOut: electron energy flux, for the report
                for (int k = 0; k < NV; k++) { c[k] = D1::var(W[P][k], k); I[k] = c[k] + recon(P, -1, f, k); }
                I[IB] = (c[IB]*(rP*rP) + reconPsi(P, -1, f))/(rf*rf);
                bool psiFixed = b.psiFixed, TFixed = b.TFixed; double psib = load*b.psi, Tb = b.T, Teb = b.Te;
                State E; E.fill(0);
                if (b.type == EXACT) { E = ex(f.x, f.r); psiFixed = TFixed = true; psib = E[4]*rf*rf; Tb = std::exp(E[3]); Teb = std::exp(E[LTE]); }
                const D1 bb = psiFixed ? D1(psib/(rf*rf)) : c[4]*(rP*rP/(rf*rf));
                if (b.type == WALL)
                {
                    pm = bb*bb*(rf*rf/(2*m.mu0)); const D1 pt = pressure(m, I) + pm; if (m.ionE) pm = pm + pressureE(m, I);
                    F[1] = pt*f.nx; F[2] = pt*f.nr;
                }
                else if (b.type == EXACT) { for (int k = 0; k < NV; k++) Wb[k] = D1(E[k]); hll(m, I, Wb, f.nx, f.nr, rf, F, pm, Fd); if (kineticEnergy) kineticFlux(m, I, Wb, c + 1, Wb + 1, f.nx, f.nr, rf, pm, F); }
                else
                {
                    if (b.type == FIXED) for (int k = 0; k < NV; k++) Wb[k] = D1(b.W[k]);
                    else for (int k = 0; k < NV; k++) Wb[k] = I[k];
                    if (b.type == MASSFLOW)
                    {
                        // choked orifice: the injected gas is at most sonic, so the pressure is at least G (RT/g)^1/2
                        // the electrons may come in warmer than the gas (Te), since cold gas in equilibrium has no electrons to carry a drift
                        const double RT = m.Ri*Tb + (Rt - m.Ri)*Teb, lpMin = std::log(b.G*std::sqrt(RT/m.g));
                        Wb[3] = D1(std::log(Tb)); Wb[LTE] = D1(std::log(Teb));
                        if (!m.ion) Wb[0] = max(log(pressure(m, I)), D1(lpMin)) - std::log(RT);
                        else        // the gas constant depends on the density, so solve p(rho) = p of the plasma, and rho^2 (Ri + Z Re) T g = G^2 at the sonic state
                        {
                            auto Rr = [&](const D1& l) { return D1(exp(lnElectrons(m, l, Wb[LTE]) - l)*(m.Re*Teb) + m.Ri*Tb); };
                            const D1 lp = log(pressure(m, I)); double yp = lp.v - std::log(RT), ys = std::log(b.G) - 0.5*std::log(RT*m.g), slope = 1;
                            for (int i = 0; i < 40; i++) { const D1 h = D1::var(yp, 0), q = h + log(Rr(h)); slope = q.d[0]; yp += (lp.v - q.v)/slope; }
                            for (int i = 0; i < 40; i++) { const D1 h = D1::var(ys, 0), q = h + log(Rr(h))*0.5; ys += (std::log(b.G) - 0.5*std::log(m.g) - q.v)/q.d[0]; }
                            Wb[0] = max(D1((lp - lp.v)/slope + yp), D1(ys));
                        }
                        const D1 us = exp(-Wb[0])*(-b.G); Wb[1] = us*f.nx; Wb[2] = us*f.nr;
                    }
                    if (b.type == OUTLET && b.pOut > 0)
                    {
                        // subsonic outflow: rarefaction towards pOut, stopped at the sonic state
                        const D1 ui = I[1]*f.nx + I[2]*f.nr, ci = sqrt(pressure(m, I)*exp(-I[0])*m.g);
                        if (ui.v < ci.v)
                        {
                            const double g1 = m.g - 1;
                            D1 cs = (ui*g1 + ci*2.0)/(m.g + 1);                          // u = c in the fan
                            const D1 cp = ci*exp((std::log(b.pOut) - log(pressure(m, I)))*(g1/(2*m.g)));
                            if (cp.v > cs.v) cs = cp;
                            const D1 lc = log(cs/ci), du = (ci - cs)*(2/g1);
                            Wb[0] = I[0] + lc*(2/g1); Wb[3] = I[3] + lc*2.0; Wb[LTE] = I[LTE] + lc*2.0;
                            Wb[1] = I[1] + du*f.nx; Wb[2] = I[2] + du*f.nr;
                        }
                    }
                    Wb[4] = bb;
                    mhdFlux(m, Wb, f.nx, f.nr, rf, F, Q, un, a); pm = bb*bb*(rf*rf/(2*m.mu0)); if (m.ionE) { pm = pm + pressureE(m, Wb); eOut = un*enthalpyE(m, Wb); if (kineticEnergy) kineticFlux(m, Wb, Wb, c + 1, Wb + 1, f.nx, f.nr, rf, pm, F); }
                }
                const double dx = f.x - xc[P], dnT = f.nx*dx + f.nr*(f.r - rc[P]);
                const Electrons<D1> qe_ = electrons(m, c[LR], c[LTE]); const D1 eta = resistivity(m, c[LTE], qe_.zeff); D1 heat;             // heat: electron heating per unit area
                if (psiFixed)
                {
                    const double dn = f.nx*dx + f.nr*ds(rc[P], f.r, f.r);
                    double gx, gs; gradPsi(P, gx, gs); const double dS = ds(rc[P], f.r, f.r), along = gx*(dx - f.nx*dn) + gs*(dS - f.nr*dn);
                    const D1 jump = psib - c[4]*(rP*rP), dpsi = (jump - along)/dn;
                    F[4] = F[4] - eta*dpsi/(m.mu0*rf*rf); if (!m.fluidE) F[3] = F[3] - eta*bb*dpsi/(m.mu0*m.mu0);
                    if (m.twoT || m.fluidE) heat = eta*dpsi*jump*(1/(m.mu0*m.mu0*rf*rf));
                }
                if (m.fluidE) eB = pm*(c[1]*f.nx + c[2]*f.nr); if (m.fluidE && !m.ionE) eB = eB - heat;
                if (m.viscous && (b.type == EXACT || b.type == WALL))      // none through inlets and outlets; a slip wall takes the normal stress only
                {
                    D1 v0, v1, Gu[2][2], Ps[2][2], Pt; viscosity(m, qe_.lne, c[LTI], c[LTE], D1(bb*rf), eta, qe_.fKi, qe_.fY, v0, v1); const double nd[2] = {f.nx, f.nr}, dr = f.r - rc[P];
                    const bool slip = b.type == WALL && !b.noSlip; const D1 un_ = c[1]*f.nx + c[2]*f.nr; D1 uw[2], t[2];
                    for (int i = 0; i < 2; i++)
                    {
                        uw[i] = b.type == EXACT ? D1(E[1+i]) : slip ? D1(c[1+i] - un_*nd[i]) : D1(0.0); const double tx = grad[f.P][2+2*i], tr = grad[f.P][3+2*i];
                        const D1 jump = (uw[i] - c[1+i] - (tx*dx + tr*dr))/dnT; Gu[i][0] = jump*nd[0] + tx; Gu[i][1] = jump*nd[1] + tr;
                    }
                    stress(Gu, planar ? D1(0.0) : D1(uw[1]/f.r), v0, v1, Ps, Pt); for (int i = 0; i < 2; i++) t[i] = Ps[i][0]*nd[0] + Ps[i][1]*nd[1];
                    if (slip) { const D1 tn = t[0]*nd[0] + t[1]*nd[1]; t[0] = tn*nd[0]; t[1] = tn*nd[1]; }
                    for (int i = 0; i < 2; i++) { F[1+i] = F[1+i] + t[i]; F[3] = F[3] + t[i]*uw[i]; }
                }
                if (conduct && TFixed)
                {
                    D1 ki, ke; conductivity(m, qe_.lne, c[LTI], c[LTE], D1(bb*rf), eta, qe_.fKi, qe_.fY, ki, ke);
                    auto along = [&](int k) { return std::exp(W[P][k])*(grad[P][2*k]*(dx - f.nx*dnT) + grad[P][2*k+1]*(f.r - rc[P] - f.nr*dnT)); };
                    // Te 0: the sheath keeps the electrons from conducting heat to the wall
                    const D1 qe = Teb > 0 && !b.sheath ? D1(ke*(Teb - exp(c[LTE]) - along(LTE))/dnT) : D1(0.0); F[3] = F[3] - ki*(Tb - exp(c[LTI]) - along(LTI))/dnT; if (m.ionE) eOut = eOut - qe; else F[3] = F[3] - qe; heat = heat + qe;
                }
                bool sheathDone = false;
                if (b.sheath)
                {
                    const D1 lnI = lnElectrons(m, I[LR], I[LTE]); D1 Gn(0.0); if (hall && !psiFixed) Gn = exp(lnI)*drift(m, D1::var((at[f.b][0] - at[f.a][0])/f.len, NV), lnI, f.rm);
                    const D1 Ge = sheathCollected(m, lnI, c[LTI], c[LTE], Gn);
                    if (b.ionLoss)
                    {
                        const D1 q = recombinationLoss(m, c[LR], c[LTE], sheathCollected(m, lnI, c[LTI], c[LTE], D1(0.0)));
                        eOut = eOut + q; heat = heat - q;
                    }
                    if (Ge.v > 0)       // else the wall emits: treated below with the wall temperature
                    {
                        const D1 q = sheathLoss(m, lnI, c[LTE], Ge); sheathDone = true;
                        eOut = eOut + q; heat = heat - (q - exp(c[LTE])*Gn*(m.Re*m.g/(m.g - 1)));       // the entropy row has the enthalpy of Gn already
                    }
                }
                if (hall)
                {
                    const double a = (at[f.b][0] - at[f.a][0])/f.len, e = (at[f.b][1] - at[f.a][1])/f.len;
                    const D1 lnI = lnElectrons(m, I[LR], I[LTE]), wn = drift(m, D1::var(a, NV), lnI, f.rm);
                    if (b.type == WALL && !psiFixed)
                    {
                        // ideal conductor: no tangential field, hence no flux of b and no Poynting flux. The current is carried by
                        // electrons: they leave with the plasma temperature and are emitted with the wall temperature Te.
                        F[5] = F[5] + exp(lnI)*driftEntropy(m, c)*wn;
                        const double ge = m.Re*m.g/(m.g - 1);
                        const bool leave = wn.v > 0 || Teb <= 0; const D1 he = leave ? exp(lnI + c[LTE])*wn*ge : exp(lnI)*wn*(ge*Teb);
                        if (!sheathDone) { if (m.ionE) eOut = eOut + he; else F[3] = F[3] + he; }
                        if (!leave && !sheathDone) { if (m.twoT) heat = heat - exp(lnI)*wn*(Teb - exp(c[LTE]))*ge; }
                    }
                    else
                    {
                        D1 X[NV]; for (int k = 0; k < NV; k++) X[k] = b.type == EXACT ? D1(E[k]) : b.type == WALL ? I[k] : Wb[k];
                        driftFlux(m, wn, D1::var(e, NV+1), wn.v > 0 && b.type != MASSFLOW && b.type != FIXED ? I : X, lnElectrons(m, X[LR], X[LTE]), bb, f.rm, planar ? 1 : f.rm*rf, F, (wn.v > 0 && b.type != MASSFLOW && b.type != FIXED ? I : X)[IB]*wn);
                        if (m.ionE) eOut = eOut + pressureE(m, wn.v > 0 && b.type != MASSFLOW && b.type != FIXED ? I : X)*wn*(m.g/(m.g - 1));
                        if (m.fluidE && !m.ionE) eB = eB - wn*(exp(X[LR] + X[LTE]) - exp(c[LR] + c[LTE]))*m.Re;
                    }
                }
                if (budget) { bud[P][0] += (F[5].v - F[0].v*entropy(m, W[P].data()))*f.S; bud[P][5] += F[4].v*f.S; bud[P][2] -= heat.v*f.S/(m.Re*std::exp(W[P][LTE])); }
                if (m.twoT)
                {
                    const D1 a = heat*exp(-c[LTE])*(-f.S/m.Re); Res[P][LTE] += a.v; for (int j = 0; j < NV; j++) diag[P][LTE*NV+j] += a.d[j];
                    if (jac && hall) { double x[NV] = {0}, z[NV] = {0}; x[LTE] = a.d[NV]; chain(P, 1, f.a, f.b, f.len, x, z); }
                }
                for (int i = 0; i < NV; i++) b.sum[i] += F[i].v*f.S;
                if (m.fluidE) b.sum[3] += (F[4].v*bb.v*rf*rf/m.mu0 + eOut.v)*f.S;      // the reported energy flux includes the Poynting flux
                b.sum[NV] += bb.v*bb.v*rf*rf/(2*m.mu0)*f.nx*f.S;
                if (m.fluidE) F[3] = F[3] + eB;
                double jP[NV*NV];
                for (int i = 0; i < NV; i++) { Res[P][i] += F[i].v*f.S; for (int j = 0; j < NV; j++) jP[i*NV+j] = F[i].d[j]*f.S; }
                if (jac) put(P, P, jP);
                if (jac && hall)
                {
                    double x[NV], z[NV]; for (int i = 0; i < NV; i++) { x[i] = F[i].d[NV]*f.S; z[i] = F[i].d[NV+1]*f.S; }
                    chain(P, 1, f.a, f.b, f.len, x, z);
                }
            }
        }
        auto toRow = [&](double* S, const State& E, double r)      // the exact sources are those of e_t
        {
            if (m.fluidE) S[3] -= E[IB]*r*r/m.mu0*S[4];
            if (m.ionE) S[3] -= m.Re*std::exp(E[LTE])*(S[LTE] + (m.g/(m.g - 1) - E[LTE]/(m.g - 1) + E[LR])*S[0]);
        };
        for (label c = 0; c < nC; c++)
        {
            D1 w[NV]; for (int k = 0; k < NV; k++) w[k] = D1::var(W[c][k], k);
            const D1 b = w[IB], eta = resistivity(m, w[LTE], electrons(m, w[LR], w[LTE]).zeff); const double r = R1(rc[c]);
            const D1 g = (pressure(m, w) - b*b*(r*r/(2*m.mu0)))*Sw[c];
            D1 heat;
            if (axisA[c] > 0)       // uniform current density inside the axis cell
            {
                D1 e = eta*b*(2*axisA[c]/m.mu0); double x[NV] = {0}, z[NV] = {0};
                if (hall)           // E_x on the axis includes the electron pressure
                {
                    const label ka = axisCorner[c][0], kb = axisCorner[c][1]; const double len = corners[kb].x - corners[ka].x, q = (at[kb][1] - at[ka][1])/len; const D1 h = D1::var(q, NV+1)*exp(-lnElectrons(m, w[LR], w[LTE]))*(-axisA[c]*m.hallPe*m.hall/m.qm);
                    e = e + h; z[IB] = h.d[NV+1]; if (jac) chain(c, 1, ka, kb, len, x, z);
                }
                Res[c][4] += e.v; for (int j = 0; j < NV; j++) diag[c][4*NV+j] += e.d[j];
                if (m.twoT || m.fluidE) heat = eta*b*b*(4*(V[c] - joinOut[c])/(m.mu0*m.mu0));
            }
            if (m.fluidE)
            {
                D1 e = D1(0.0) - w[2]*b*b*(r*r/(2*m.mu0)*Sw[c]);
                if (m.ionE) e = e + w[2]*pressureE(m, w)*Sw[c] - exchangeHeat(m, w, eta)*V[c]; else e = e - heat;
                Res[c][3] += e.v; for (int j = 0; j < NV; j++) diag[c][3*NV+j] += e.d[j];
            }
            if (budget && c < nC) { ibud[c][3] += exchangeHeat(m, w, eta).v*V[c]; ibud[c][1] -= w[2].v*(pressure(m, w).v - pressureE(m, w).v)*Sw[c]; }
            if (budget) { bud[c][2] -= heat.v/(m.Re*std::exp(W[c][LTE])); bud[c][4] += exchangeHeat(m, w, eta).v*V[c]/(m.Re*std::exp(W[c][LTE])); }
            if (m.twoT)
            {
                heat = (heat - exchangeHeat(m, w, eta)*V[c])*exp(-w[LTE])*(-1/m.Re);
                Res[c][LTE] += heat.v; for (int j = 0; j < NV; j++) diag[c][LTE*NV+j] += heat.d[j];
            }
            if (m.viscous && !planar)        // stress along theta
            {
                const Electrons<D1> q = electrons(m, w[LR], w[LTE]); D1 v0, v1; viscosity(m, q.lne, w[LTI], w[LTE], D1(b*r), eta, q.fKi, q.fY, v0, v1);
                const D1 t = v0*(w[2]*(4/r) - 2*(grad[c][2] + grad[c][5]))*(-Sw[c]/3); Res[c][2] += t.v; for (int j = 0; j < NV; j++) diag[c][2*NV+j] += t.d[j];
            }
            Res[c][2] += g.v; for (int j = 0; j < NV; j++) diag[c][2*NV+j] += g.d[j];
            if (ex.name == "mms") { double S[NV] = {0}; mmsSource(m, xc[c], rc[c], S); toRow(S, ex(xc[c], rc[c]), r); for (int k = 0; k < NV; k++) Res[c][k] -= S[k]*V[c]; }
            if (ex.name == "mms2") { double S[NV]; if (numericSource) mmsNumericSource(m, xc[c], rc[c], S); else { mms2Source(m, xc[c], rc[c], S); toRow(S, ex(xc[c], rc[c]), r); } for (int k = 0; k < NV; k++) Res[c][k] -= S[k]*V[c]; }
        }
    };
    auto cellQ = [&](label c, State& Q, Block* J)
    {
        D1 w[NV], q[NV]; for (int k = 0; k < NV; k++) w[k] = D1::var(W[c][k], k);
        conserved(m, w, R1(rc[c]), q);
        for (int i = 0; i < NV; i++) { Q[i] = q[i].v; if (J) for (int j = 0; j < NV; j++) (*J)[i*NV+j] = q[i].d[j]; }
    };
    auto errors = [&](const char* what, bool ofResidual)
    {
        double e[NV] = {0}, vt = 0;
        for (label c = 0; c < nC; c++)
        {
            const State E = ex(xc[c], rc[c]); vt += V[c];
            for (int k = 0; k < NV; k++) e[k] += V[c]*sqr(ofResidual ? Res[c][k]/V[c]*t0/Qs[k] : (W[c][k]-E[k])/Ws[k]);
        }
        reduce(vt, sumOp<scalar>()); for (double& q : e) reduce(q, sumOp<scalar>());
        Info<< what; for (int k = 0; k < NV; k++) Info<< " " << std::sqrt(e[k]/vt); Info<< endl;
    };

    const label nAll = returnReduce(nC, sumOp<label>());
    Info<< "cells " << nAll << " unknowns " << nAll*NV << " processes " << Pstream::nProcs() << endl;
    if (residualOnly) { assemble(false); errors("RESIDUAL_L2", true); return true; }

    if (dt > 0)
    {
        std::vector<State> W0 = W;
        ex.t = -dt; for (label c = 0; c < nC; c++) { if (ex.name != "none") W[c] = ex(xc[c], rc[c]); cellQ(c, Qn[c], nullptr); }
        W = W0; ex.t = 0;
    }
    bool ok = true; label totalIter = 0;
    auto advance = [&](label step, double cflStart)     // one steady solve or one time step
    {
        if (dt > 0) { Qnn = Qn; for (label c = 0; c < nC; c++) cellQ(c, Qn[c], nullptr); ex.t = (step + 1)*dt; }
        const bool bdf2 = step > 0 || ex.name != "none"; const double a0 = bdf2 ? 1.5 : 1, a1 = bdf2 ? -2 : -1, a2 = bdf2 ? 0.5 : 0;
        label linIts = 0; double res0 = 0, resOld = 0, cfl = cflStart; ok = false; std::vector<State> Wold = W;
        for (label it = 0; it < maxIter; it++)
        {
            assemble(true);
            scalarField rhs(nC*NV), dx(nC*NV, 0.0); double rn[NV] = {0}, vt = 0;
            for (label c = 0; c < nC; c++)
            {
                State Q; Block J; cellQ(c, Q, &J);
                const double B = W[c][4]*R1(rc[c]);
                const double cf = std::sqrt(m.g*(m.Ri*std::exp(W[c][LTI]) + m.Re*std::exp(W[c][LTE] + lneOf(W[c]) - W[c][LR])) + B*B/(m.mu0*std::exp(W[c][0]))), h = std::sqrt(V[c]/max(mesh.bounds().span().z()*rc[c]/mesh.bounds().max().y(), SMALL));
                const double dtau = cfl*h/(std::hypot(W[c][1], W[c][2]) + cf);
                for (int i = 0; i < NV; i++)
                {
                    if (dt > 0) Res[c][i] += V[c]*(a0*Q[i] + a1*Qn[c][i] + a2*Qnn[c][i])/dt;
                    for (int j = 0; j < NV; j++) diag[c][i*NV+j] += V[c]*J[i*NV+j]*((dt > 0 ? a0/dt : 0) + (dt > 0 ? 0 : 1/dtau));
                    if (heatRow && !frozen && i == 3)
                    {
                        const double u = W[c][1], w = W[c][2], ke = 0.5*(u*u + w*w); Block& D = diag[c];
                        for (int j = 0; j < NV; j++) D[3*NV+j] += -u*D[NV+j] - w*D[2*NV+j] + ke*D[j];
                        D[3*NV+1] += u*Res[c][0] - Res[c][1]; D[3*NV+2] += w*Res[c][0] - Res[c][2]; Res[c][3] += -u*Res[c][1] - w*Res[c][2] + ke*Res[c][0];
                    }
                    if (!m.twoT && i == LTE)     // Te = Ti
                    { Res[c][i] = V[c]*Qs[i]/t0*(W[c][LTE] - W[c][LTI]); for (int j = 0; j < NV; j++) diag[c][i*NV+j] = V[c]*Qs[i]/t0*(j == LTE ? 1 : j == LTI ? -1 : 0); }
                    if (frozen && i != IB) { Res[c][i] = 0; for (int j = 0; j < NV; j++) diag[c][i*NV+j] = i == j ? V[c]*Qs[i]/(t0*Ws[i]) : 0; }
                    const double s = t0/(V[c]*Qs[i]); rhs[c*NV+i] = -Res[c][i]*s; rn[i] += V[c]*sqr(Res[c][i]*s);
                }
                vt += V[c];
                label r[NV]; double s[NV*NV];
                for (int i = 0; i < NV; i++) { r[i] = gid[c]*NV + i; for (int j = 0; j < NV; j++) s[i*NV+j] = diag[c][i*NV+j]*t0/(V[c]*Qs[i])*Ws[j]; }
                A.add(NV, r, NV, r, s);
            }
            A.endAssembly();
            reduce(vt, sumOp<scalar>()); for (double& q : rn) reduce(q, sumOp<scalar>());
            double res = 0; for (int i = 0; i < NV; i++) { rn[i] = std::sqrt(rn[i]/vt); res = max(res, rn[i]); }
            if (it == 0) { res0 = res; resOld = res; }
            if (maxGrowth > 0 && dt <= 0 && !(res <= maxGrowth*resOld))
            {
                W = Wold; cfl *= 0.2; Info<< "UNDO residual " << res << " after " << resOld << " CFL " << cfl << endl;
                if (cfl < cflMin) { Info<< "stalled, CFL " << cfl << endl; break; }
                continue;
            }
            if (dt <= 0) Info<< "ITER " << it << " res " << res << " CFL " << cfl << " linear " << linIts << " time " << runTime.elapsedClockTime() << endl;
            if (res < tol) { ok = true; totalIter += it; break; }
            if (res > 1e6*max(res0, 1.0)) { Info<< "DIVERGED" << endl; break; }
            if (!std::isfinite(res)) { Info<< "residual is not finite" << endl; break; }
            if (!A.solve(rhs, dx)) { Info<< "linear solve failed, PETSc reason " << A.reason() << endl; break; }
            linIts = A.nIterations(); double big = 0; for (label c = 0; c < nC; c++) big = max(big, max(mag(dx[c*NV]), max(mag(dx[c*NV+LTI]), mag(dx[c*NV+LTE]))));
            reduce(big, maxOp<scalar>());
            const double al = min(1.0, maxLog/max(big, SMALL));
            if (al < 1 && dt <= 0)      // the cell that limits the step
                for (label c = 0; c < nC; c++) for (int k : {int(LR), int(LTI), int(LTE)}) if (mag(dx[c*NV+k]) == big)
                    Pout<< "LIMIT " << (k == LR ? "rho" : k == LTI ? "Ti" : "Te") << " " << dx[c*NV+k] << " at x " << xc[c] << " r " << rc[c] << " rho " << std::exp(W[c][LR]) << " Ti " << std::exp(W[c][LTI]) << " Te " << std::exp(W[c][LTE]) << endl;
            if (al < rejectBelow) { cfl *= 0.2; if (cfl < cflMin) { Info<< "stalled, CFL " << cfl << endl; break; } resOld = res; Wold = W; continue; }
            Wold = W;
            for (label c = 0; c < nC; c++) for (int k = 0; k < NV; k++) W[c][k] += al*dx[c*NV+k]*Ws[k];
            // switched evolution relaxation, no growth while updates are cut
            cfl = al < 1 ? 0.5*cfl : min(cflMax, cfl*min(3.0, max(0.2, 1.5*resOld/res)));
            resOld = res;
            if (dt <= 0 && cfl < cflMin) { Info<< "stalled, CFL " << cfl << endl; break; }
        }
        if (!ok) Info<< "NOT CONVERGED in step " << step << endl;
    };
    if (dict.found("continuation") && dt <= 0)
    {
        // Raise the current, or the strength of the electron drift, in converged steps with a secant predictor. A failed step is undone
        // and halved.
        const dictionary& cd = dict.subDict("continuation"); const word what = cd.lookupOrDefault<word>("parameter", "current");
        if (what != "current" && what != "drift" && what != "reconstruction" && what != "sheathVoltage") FatalErrorInFunction << "continuation parameter is current, drift, reconstruction or sheathVoltage" << exit(FatalError);
        double& p = what == "drift" ? m.hall : what == "reconstruction" ? order : what == "sheathVoltage" ? sheathV : load;
        double dl = cd.lookup<scalar>("step"); const double dlMin = cd.lookup<scalar>("minStep"), cflNext = cd.lookupOrDefault<scalar>("CFL", 100);
        const std::vector<State> W0 = W;
        p = cd.lookup<scalar>("first"); advance(0, cfl0);
        while (!ok && p < 1)     // any converged state can start the ramp, so try the next current from the initial state
        {
            Info<< "LOAD " << p << " failed total iterations " << totalIter << endl;
            W = W0; p = min(1.0, p + dl); advance(0, cfl0);
        }
        Info<< "LOAD " << p << (ok ? " converged" : " failed") << " total iterations " << totalIter << endl;
        std::vector<State> Wa = W, Wb = W; double la = p, lb = p;       // last two converged states
        while (ok && lb < 1)
        {
            p = min(1.0, lb + dl); const double f = lb > la ? (p - lb)/(lb - la) : 0;
            for (label c = 0; c < nC; c++) for (int k = 0; k < NV; k++) W[c][k] = Wb[c][k] + f*(Wb[c][k] - Wa[c][k]);
            const label before = totalIter; advance(0, cflNext);
            Info<< "LOAD " << p << (ok ? " converged" : " failed") << " total iterations " << totalIter << endl;
            if (ok) { Wa = Wb; la = lb; Wb = W; lb = p; if (totalIter - before < 40) dl *= 1.5; }
            else { W = Wb; p = lb; dl *= 0.5; if (dl > dlMin) ok = true; }
        }
        Info<< "LAST CONVERGED LOAD " << lb << endl;
    }
    else for (label step = 0; step < nSteps && ok; step++) advance(step, cfl0);
    Info<< (ok ? "CONVERGED" : "FAILED") << " iterations " << totalIter << " time " << runTime.elapsedCpuTime() << " s" << endl;
    if (ex.name != "none") errors("ERROR_L2", false);

    // outward integrals over the mesh wedge: mass, x and r momentum, energy, b flux, magnetic pressure along x
    assemble(false);
    for (Bc& b : bcs) { for (double& q : b.sum) reduce(q, sumOp<scalar>()); Info<< "PATCH " << b.name; for (double q : b.sum) Info<< " " << q; Info<< endl; }

    if (sheathV > 0)        // collected electrons over the random flux, sheath voltage. Marked where the wall would have to emit
        for (const Sheath& q : sheaths) Pout<< "SHEATH x " << fs[q.f].x << " r " << fs[q.f].r << " load " << q.load << " V " << q.V << (q.weak ? " emits" : "") << endl;

    // one line per cell in the order of the undecomposed mesh; r0 to r5 are the scaled residuals
    const label nCol = 17; List<scalarList> all(Pstream::nProcs()); List<labelList> no(Pstream::nProcs());
    scalarList& mine = all[Pstream::myProcNo()]; mine.setSize(nC*nCol); no[Pstream::myProcNo()] = cellNo;
    for (label c = 0; c < nC; c++)
    {
        const double v[] = {xc[c], rc[c], V[c], std::exp(W[c][0]), W[c][1], W[c][2], std::exp(W[c][3]), W[c][4], W[c][4]*sqr(R1(rc[c])), std::exp(W[c][LTE]),
            Res[c][0]*t0/(V[c]*Qs[0]), Res[c][1]*t0/(V[c]*Qs[1]), Res[c][2]*t0/(V[c]*Qs[2]), Res[c][3]*t0/(V[c]*Qs[3]), Res[c][4]*t0/(V[c]*Qs[4]), m.twoT ? Res[c][5]*t0/(V[c]*Qs[5]) : 0.0, std::exp(lneOf(W[c]) - W[c][LR])};
        for (label k = 0; k < nCol; k++) mine[c*nCol+k] = v[k];
    }
    if (budget)
    {
        assemble(false); std::vector<std::pair<double, label>> hot; for (label c = 0; c < nC; c++) hot.push_back({-W[c][LTE], c}); std::sort(hot.begin(), hot.end());
        for (label i = 0; i < min(label(4), nC); i++)
        {
            const label c = hot[i].second; const char* name[] = {"ionFlow", "drift", "joule", "conduction", "exchange", "ionFlow", "drift", "pe", "resistive"};
            Pout<< "BUDGET x " << xc[c] << " r " << rc[c] << " rho " << std::exp(W[c][LR]) << " Te/eV " << std::exp(W[c][LTE])/11604.5 << " Ti/eV " << std::exp(W[c][LTI])/11604.5 << " psi " << W[c][IB]*sqr(R1(rc[c])) << " | dlnTe/dt 1/s:";
            for (label k = 0; k < 5; k++) Pout<< " " << name[k] << " " << -(m.g - 1)*bud[c][k]/(V[c]*std::exp(W[c][LR]));
            Pout<< " | dlnb/dt:"; for (label k = 5; k < 9; k++) Pout<< " " << name[k] << " " << -bud[c][k]/(V[c]*W[c][IB]);
            Pout<< endl;
        }
        for (auto& q : hot) q.first = W[q.second][LTI]; std::sort(hot.begin(), hot.end());
        for (label i = 0; i < min(label(3), nC); i++)
        {
            const label c = hot[i].second; const double e = 1.5*V[c]*std::exp(W[c][LR])*m.Ri*11604.5;
            Pout<< "COLD x " << xc[c] << " r " << rc[c] << " rho " << std::exp(W[c][LR]) << " Ti/eV " << std::exp(W[c][LTI])/11604.5 << " Te/eV " << std::exp(W[c][LTE])/11604.5 << " u " << W[c][1] << " " << W[c][2]
                << " | eV/s: flow " << ibud[c][0]/e << " compression+friction " << ibud[c][1]/e << " conduction " << ibud[c][2]/e << " electrons " << ibud[c][3]/e << endl;
        }
    }
    Pstream::gatherList(all); Pstream::gatherList(no);
    if (Pstream::master())
    {
        std::vector<std::pair<label,label>> at(nAll); forAll(no, q) forAll(no[q], c) at[no[q][c]] = {q, c};
        OFstream os(runTime.rootPath()/runTime.globalCaseName()/"cells.csv"); os.precision(12);
        os << "x,r,V,rho,ux,ur,T,b,psi,Te,r0,r1,r2,r3,r4,r5,Z\n";
        for (const auto& a : at) for (label k = 0; k < nCol; k++) os << all[a.first][a.second*nCol+k] << (k < nCol - 1 ? "," : "\n");
    }
    Info<< "End" << endl;
    return ok;
}
