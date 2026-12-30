// Part of mpdFoam. Copyright (C) 2026 Venkattraman Ayyaswamy. License: GPL-3.0-or-later, see COPYING.
/* Quasi-neutral ion and electron fluids, axisymmetric, azimuthal field, singly charged ions or ionization equilibrium.
   Unknowns per cell  W = (ln rho, u_x, u_r, ln Ti, b, ln Te),  rho = m_i n, u = ion velocity, b = B_theta/r.
   Electron velocity  u_e = u + w,  w = -j/(e n),  j from Ampere's law (psi = r B_theta):  j.n = d psi/d tau /(mu0 r),
                      tau = (-n_r, n_x).
   Electron momentum (no inertia, no thermal force) gives  E = -u_e x B + eta j - grad(pe)/(e n).
   Conserved          Q = (rho, rho u_x, rho u_r, e_t, b, rho s),  s = ln Te/(g-1) - ln rho,
                      e_t = (pi+pe)/(g-1) + rho u^2/2 + B^2/(2 mu0),  pi = rho Ri Ti,  pe = rho Re Te.
   Electron energy    d(rho s)/dt + div(rho s u_e) = (eta j^2 - Q_ei - div q_e)/(Re Te).
   qm = e/m_i. Collision time from eta: tau_e = m_e/(eta e^2 n), so every closure below needs eta only.
   With fluidE the energy row is that of the two fluids alone, e = (pi+pe)/(g-1) + rho u^2/2, i.e. the row for e_t minus psi/mu0 times
   the row for b:     de/dt + div(u (e + p) + w pe g/(g-1) + q) = u.(j x B) + eta j^2 + w.grad(pe).
   With ionE, used for two temperatures, it is that of the ions alone, e = pi/(g-1) + rho u^2/2,
                      de/dt + div(u (e + pi) + q_i) = u.(j x B - grad(pe)) + Q_ei,
   so the ion energy is never a small difference of large magnetic or electron terms. fluidE is set as well.
   Without both, e_t is conserved exactly.
   With ion set, Z(rho, Te) is that of ionization.H and rhoE = Z rho replaces rho wherever the electron density is meant: pe, w, the
   electron pressure term of E, collisions. The entropy row carries s of ionization.H with the ions, and the entropy of the free
   electrons alone, se = ln Te/(g-1) - ln rhoE per electron, with the drift, since ionization energy does not move with the current.
   planar replaces r by 1. twoT = false sets Te = Ti, qm = 0 removes the drift. */
#ifndef mpd_mhdModel_H
#define mpd_mhdModel_H
#include "dual.H"
#include "ionization.H"
#include <algorithm>
namespace mpd
{
enum { NV = 6, LR = 0, LTI = 3, IB = 4, LTE = 5 };
struct Gas { double g, Ri, Re, mu0, eta0, Teta, kappa, kappaE, qm, mr, hall, hallPe; bool twoT, braginskii, exchange, fluidE, ionE; const Ionization* ion = nullptr; bool viscous = false; double mu = 0, mmsB = 1; };      // mmsB: factor on b in the manufactured state mms2   // mr = m_e/m_i, hall: factor on the electron drift, 1 for the real one

// Electron state that depends on ionization: ln rhoE, entropy per heavy particle, mean charge for collisions, factors on ion transport
template<class S> struct Electrons { S lne, s, zeff, fKi, fY; };
template<class S> inline Electrons<S> electrons(const Gas& m, const S& lr, const S& lTe)
{
    if (!m.ion) return {lr, lTe/(m.g - 1) - lr, S(1.0), S(1.0), S(1.0)};
    const double a = valueOf(lr), b = valueOf(lTe); const Ionization::State q = (*m.ion)(a, b);
    return {lr + lift(q.lZ, lr, lTe, a, b), lift(q.s, lr, lTe, a, b), lift(q.zeff, lr, lTe, a, b), lift(q.fKi, lr, lTe, a, b), lift(q.fY, lr, lTe, a, b)};
}
template<class S> inline S lnElectrons(const Gas& m, const S& lr, const S& lTe)
{ if (!m.ion) return lr; const double a = valueOf(lr), b = valueOf(lTe); return lr + lift((*m.ion)(a, b).lZ, lr, lTe, a, b); }

template<class S> inline S resistivity(const Gas& m, const S& lT, const S& zeff)        // electron-ion collisions, sum n_k k^2/n_e = zeff
{ using std::exp; if (m.Teta <= 0) return zeff*m.eta0; return zeff*exp(-1.5*(lT - std::log(m.Teta)))*m.eta0; }

template<class S> inline S pressureE(const Gas& m, const S W[NV]) { return exp(lnElectrons(m, W[LR], W[LTE]) + W[LTE])*m.Re; }
template<class S> inline S pressure(const Gas& m, const S W[NV]) { return exp(W[LR] + W[LTI])*m.Ri + pressureE(m, W); }

// Heat conductivities across the field (Braginskii 1965, coefficients for Z = 1), or constants. lr: ln rhoE. The ions collide at their mean charge.
template<class S> inline void conductivity(const Gas& m, const S& lr, const S& lTi, const S& lTe, const S& B, const S& eta, const S& fKi, const S& fY, S& ki, S& ke)
{
    using std::exp; ki = S(m.kappa); ke = S(m.kappaE); if (!m.braginskii) return;
    const double c = m.Re*m.Re/(m.qm*m.qm), f = std::sqrt(2/m.mr);
    const S x = B*exp(-lr)/(eta*m.qm), x2 = x*x, tr = exp(1.5*(lTi - lTe))*f, y = x*tr*fY*m.mr, y2 = y*y;    // omega tau of electrons, tau_i/tau_e, omega tau of ions
    ke = c*exp(lTe)/eta*(4.664*x2 + 11.92)/(x2*x2 + 14.79*x2 + 3.7703);
    ki = c*exp(lTi)/eta*(tr*fKi*m.mr)*(2.0*y2 + 2.645)/(y2*y2 + 2.70*y2 + 0.677);
}
// Ion viscosities of Braginskii: v0 along the field, v1 across it (his eta0 and eta1). The gyroviscous part is left out. mu > 0: v0 = mu, v1 = mu/2
template<class S> inline void viscosity(const Gas& m, const S& lr, const S& lTi, const S& lTe, const S& B, const S& eta, const S& fKi, const S& fY, S& v0, S& v1)
{
    using std::exp; if (m.mu > 0) { v0 = S(m.mu); v1 = S(0.5*m.mu); return; }
    const double c = m.Re/(m.qm*m.qm), f = std::sqrt(2/m.mr);
    const S tr = exp(1.5*(lTi - lTe))*f, y = B*exp(-1.0*lr)/(eta*m.qm)*tr*fY*m.mr, z = y*y*4.0, pt = c*exp(lTi)/eta*(tr*fKi*m.mr);      // pt: ion pressure times collision time
    v0 = pt*0.96; v1 = pt*(1.2*z + 2.23)/(z*z + 4.03*z + 2.33);
}
/* Stress P (momentum flux) for a field along theta and a velocity in the x-r plane. G[i][j]: derivative of u_i along j, h = u_r/r.
   W = grad u + transpose - 2/3 div u, traceless; the part of W along theta relaxes with v0, the rest with v1. */
template<class S> inline void stress(const S G[2][2], const S& h, const S& v0, const S& v1, S P[2][2], S& Ptt)
{
    const S d = (G[0][0] + G[1][1] + h)*(2.0/3.0), Wt = h*2.0 - d, a = v0*Wt*0.5 - v1*(Wt*0.5 - d);
    P[0][0] = a - v1*G[0][0]*2.0; P[1][1] = a - v1*G[1][1]*2.0; P[0][1] = P[1][0] = S(0.0) - v1*(G[0][1] + G[1][0]); Ptt = S(0.0) - v0*Wt;
}
/* Energy that the electrons lose to a wall behind a sheath, per area. lr: ln rhoE at the wall, Gn: net outflow of electrons that carries
   the current, as mass flux rhoE w.n. The wall collects Ge = Gi + Gn, with the ion flux Gi = 0.607 rhoE cB, cB^2 = Re Te + Ri Ti (singly
   charged ions). Each electron takes 2 k Te and the retarding sheath voltage, k Te ln(Gs/Ge), Gs = rhoE (Re Te/(2 pi me/mi))^1/2 being the
   random flux. Above Gs the sheath attracts and takes nothing. An insulated wall has Gn = 0. Valid for Ge > 0. */
template<class S> inline S sheathCollected(const Gas& m, const S& lr, const S& lTi, const S& lTe, const S& Gn)
{ using std::exp; using std::sqrt; return exp(lr)*sqrt(exp(lTe)*m.Re + exp(lTi)*m.Ri)*0.607 + Gn; }
template<class S> inline S sheathLoss(const Gas& m, const S& lr, const S& lTe, const S& Ge)
{
    using std::exp; using std::log; const S d = lr + lTe*0.5 + 0.5*std::log(m.Re/(2*M_PI*m.mr)) - log(Ge);
    return exp(lTe)*m.Re*Ge*(valueOf(d) > 0 ? S(d + 2.0) : S(2.0));
}
/* Ions that reach the wall leave it as neutral atoms, and the electrons pay for ionizing (and exciting) them again. Energy per area:
   Re Gi (eps - 1.5 Z Te)/Z, with eps of ionization.H per heavy particle. The mass flux to the wall stays zero. */
template<class S> inline S recombinationLoss(const Gas& m, const S& lr, const S& lTe, const S& Gi)
{
    using std::exp; if (!m.ion) return S(0.0); const double a = valueOf(lr), b = valueOf(lTe); const Ionization::State q = (*m.ion)(a, b);
    return Gi*(lift(q.eps, lr, lTe, a, b)*exp(-1.0*lift(q.lZ, lr, lTe, a, b)) - exp(lTe)*1.5)*m.Re;
}
/* Voltage of that sheath, plasma above metal: (Re Te/qm) ln(Gs/Ge). It grows without bound as Ge goes to zero, so a wall that does not emit
   cannot return more current than the ions bring. Below Ge = 0.05 Gi the logarithm goes on as its tangent, for the iterations only:
   weak tells whether that part was used. Above Gs the same law continues, a weaker limit than that of a real attracting sheath. */
template<class S> inline S sheathVoltage(const Gas& m, const S& lr, const S& lTe, const S& Gi, const S& Gn, bool& weak)
{
    using std::exp; using std::log; const S x = Gn/Gi + 1.0; weak = valueOf(x) < 0.05;
    const S l = weak ? S(x*20.0 + (std::log(0.05) - 1)) : S(log(x));
    return exp(lTe)*(m.Re/m.qm)*(lr + lTe*0.5 + 0.5*std::log(m.Re/(2*M_PI*m.mr)) - log(Gi) - l);
}
template<class S> inline S exchangeHeat(const Gas& m, const S W[NV], const S& eta)      // electrons to ions, 3 (me/mi) n nu k (Te - Ti)
{ using std::exp; return m.exchange ? exp(2.0*lnElectrons(m, W[LR], W[LTE]))*eta*(exp(W[LTE]) - exp(W[LTI]))*(3*m.qm*m.qm*m.Re) : S(0.0); }

template<class S> inline S entropy(const Gas& m, const S W[NV]) { return electrons(m, W[LR], W[LTE]).s; }
template<class S> inline S driftEntropy(const Gas& m, const S W[NV]) { return W[LTE]/(m.g - 1) - lnElectrons(m, W[LR], W[LTE]); }      // of one free electron
template<class S> inline S enthalpyE(const Gas& m, const S W[NV])       // of the electrons with ionization and excitation, per volume, moving with the ions
{ if (!m.ion) return pressureE(m, W)*(m.g/(m.g - 1)); const double a = valueOf(W[LR]), b = valueOf(W[LTE]); return exp(W[LR])*lift((*m.ion)(a, b).eps, W[LR], W[LTE], a, b)*m.Re + pressureE(m, W); }

template<class S> inline void conserved(const Gas& m, const S W[NV], double r, S Q[NV])
{
    S rho = exp(W[LR]); S B = W[IB]*r;
    Q[0] = rho; Q[1] = rho*W[1]; Q[2] = rho*W[2];
    Q[3] = (m.ionE ? exp(W[LR] + W[LTI])*m.Ri : pressure(m, W))/(m.g - 1) + 0.5*rho*(W[1]*W[1] + W[2]*W[2]); if (!m.fluidE) Q[3] = Q[3] + B*B/(2*m.mu0);
    Q[4] = W[IB]; Q[5] = rho*entropy(m, W);
}

// Flux moving with the ions, along the unit normal; also u_n and the fast speed
template<class S> inline void mhdFlux
(const Gas& m, const S W[NV], double nx, double nr, double r, S F[NV], S Q[NV], S& un, S& c)
{
    conserved(m, W, r, Q);
    S p = pressure(m, W); S B = W[IB]*r; S pB = B*B/(2*m.mu0); S pt = p + pB;
    un = W[1]*nx + W[2]*nr;
    c = sqrt((m.g*p + 2*pB)/Q[0]);
    F[0] = Q[0]*un; F[1] = Q[1]*un + pt*nx; F[2] = Q[2]*un + pt*nr;
    F[3] = un*(Q[3] + (m.ionE ? p - pressureE(m, W) : m.fluidE ? p : pt)); F[4] = un*W[IB]; F[5] = un*Q[5];
}

template<class S> inline void hll
(const Gas& m, const S L[NV], const S Rr[NV], double nx, double nr, double r, S F[NV], S& pm, S& Fd)       // pm: pressure in F that does work on the energy of the energy row, magnetic and with ionE electron, Fd: dissipative part of F[IB]
{
    S FL[NV], FR[NV], QL[NV], QR[NV], ul, ur, cl, cr;
    mhdFlux(m, L, nx, nr, r, FL, QL, ul, cl); mhdFlux(m, Rr, nx, nr, r, FR, QR, ur, cr);
    S sp = max(max(ul + cl, ur + cr), S(0.0)), sm = min(min(ul - cl, ur - cr), S(0.0));
    S w = 1.0/(sp - sm);
    for (int k = 0; k < NV; k++) F[k] = (sp*FL[k] - sm*FR[k] + sp*sm*(QR[k] - QL[k]))*w;
    pm = (sp*L[IB]*L[IB] - sm*Rr[IB]*Rr[IB])*w*(r*r/(2*m.mu0)); if (m.ionE) pm = pm + (sp*pressureE(m, L) - sm*pressureE(m, Rr))*w; Fd = sp*sm*(Rr[IB] - L[IB])*w;
}

/* Ion energy flux whose kinetic part follows from the mass and momentum fluxes, F[3] = Fe + (Fm - pm n).(uP + uN)/2 - F0 (uP^2 + uN^2)/4,
   with Fe the HLL flux of the thermal energy. Subtracting the kinetic energy that the mass and momentum rows give each cell leaves the
   heat (Fm - pm n - F0 (uP + uN)/2).(uP - uN)/2 on either side: compression, and the friction of the upwinding, which only heats.
   The sum over the cells is unchanged, so shocks keep their jump. For ionE. uP, uN: velocities of the two cells or of the boundary. */
template<class S> inline void kineticFlux
(const Gas& m, const S L[NV], const S Rr[NV], const S* uP, const S* uN, double nx, double nr, double r, const S& pm, S F[NV])
{
    auto e = [&](const S* W, S& un, S& c) { const S p = pressure(m, W), B = W[IB]*r; un = W[1]*nx + W[2]*nr; c = sqrt((m.g*p + B*B/m.mu0)*exp(-W[LR])); return S(exp(W[LR] + W[LTI])*(m.Ri/(m.g - 1))); };
    S ul, ur, cl, cr; const S eL = e(L, ul, cl), eR = e(Rr, ur, cr);
    const S sp = max(max(ul + cl, ur + cr), S(0.0)), sm = min(min(ul - cl, ur - cr), S(0.0));
    F[3] = (sp*eL*ul - sm*eR*ur + sp*sm*(eR - eL))/(sp - sm) + (F[1] - pm*nx)*(uP[0] + uN[0])*0.5 + (F[2] - pm*nr)*(uP[1] + uN[1])*0.5
         - F[0]*(uP[0]*uP[0] + uP[1]*uP[1] + uN[0]*uN[0] + uN[1]*uN[1])*0.25;
}

/* Flux carried by the electron drift. dpsi and dpe are the derivatives of psi and pe along tau, U the upwind state for the
   drift, lrf (of rhoE) and bf the face values, r the mean radius of the face, r2 its mean square. bw = b w.n. Adds bw and -(d pe/d tau)/(e n r) to the b flux, with their Poynting flux. */
template<class S> inline S drift(const Gas& m, const S& dpsi, const S& lrf, double r)
{ return S(0.0) - dpsi*exp(-lrf)*(m.hall/(m.mu0*r*m.qm)); }
/* Speed at which the drift carries b through a face. The drift depends on psi itself, and div(b w) = v.grad(b) + ... with
   v.n = b (r d(1/rho)/d tau - 2 n_x/rho)/(mu0 qm), set by the gradient of the density and not by w. */
inline double fieldSpeed(const Gas& m, double b, double r, double nx, double rho, double dv, bool planar)
{ return m.hall*b*(r*dv - (planar ? 0 : 2*nx/rho))/(m.mu0*m.qm); }
template<class S> inline void driftFlux
(const Gas& m, const S& wn, const S& dpe, const S U[NV], const S& lrf, const S& bf, double r, double r2, S F[NV], const S& bw)
{
    const S Fb = bw - dpe*exp(-lrf)*(m.hallPe*m.hall/(r*m.qm));
    F[4] = F[4] + Fb; if (!m.fluidE) F[3] = F[3] + Fb*bf*(r2/m.mu0);
    if (!m.ionE) F[3] = F[3] + pressureE(m, U)*wn*(m.g/(m.g - 1));
    F[5] = F[5] + exp(lnElectrons(m, U[LR], U[LTE]))*driftEntropy(m, U)*wn;
}
}
#endif
