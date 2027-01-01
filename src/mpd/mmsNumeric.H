// Part of mpdFoam. Copyright (C) 2026 Venkattraman Ayyaswamy. License: GPL-3.0-or-later, see COPYING.
/* Source terms of the manufactured state mms2State for the separate energy equations, with or without ionization, by sixth-order
   differences of the fluxes written out from the equations. Without ionization they must equal those of mms2.H. */
#ifndef mpd_mmsNumeric_H
#define mpd_mmsNumeric_H
#include "mhdModel.H"
#include "mms2.H"
namespace mpd
{
template<class F> inline double diff6(const F& f, double h) { return (45*(f(h) - f(-h)) - 9*(f(2*h) - f(-2*h)) + f(3*h) - f(-3*h))/(60*h); }
inline void mmsNumericSource(const Gas& m, double x0, double r0, double S[NV])
{
    const double h = 0.0093;
    struct P { double W[NV], ne, pi, pe, psi, rho; Electrons<double> e; };
    auto at = [&](double x, double r) { P p; mms2State(x, r, p.W); p.W[IB] *= m.mmsB; p.e = electrons(m, p.W[LR], p.W[LTE]); p.rho = std::exp(p.W[LR]); p.ne = std::exp(p.e.lne);
        p.pi = p.rho*m.Ri*std::exp(p.W[LTI]); p.pe = p.ne*m.Re*std::exp(p.W[LTE]); p.psi = r*r*p.W[IB]; return p; };
    struct G { double psi[2], pe[2], Ti[2], Te[2]; };
    auto gradAt = [&](double x, double r) { G g; for (int d = 0; d < 2; d++) { auto s = [&](double a) { return d ? at(x, r + a) : at(x + a, r); };
        g.psi[d] = diff6([&](double a) { return s(a).psi; }, h); g.pe[d] = diff6([&](double a) { return s(a).pe; }, h);
        g.Ti[d] = diff6([&](double a) { return std::exp(s(a).W[LTI]); }, h); g.Te[d] = diff6([&](double a) { return std::exp(s(a).W[LTE]); }, h); } return g; };
    auto visc = [&](double x, double r, double T[2][2])       // returns the stress along theta
    {
        const P q = at(x, r); double G[2][2], v0, v1, Pt; for (int i = 0; i < 2; i++) { G[i][0] = diff6([&](double a) { return at(x + a, r).W[1+i]; }, h); G[i][1] = diff6([&](double a) { return at(x, r + a).W[1+i]; }, h); }
        viscosity(m, q.e.lne, q.W[LTI], q.W[LTE], r*q.W[IB], resistivity(m, q.W[LTE], q.e.zeff, q.e.lne), q.e.fKi, q.e.fY, v0, v1); stress(G, q.W[2]/r, v0, v1, T, Pt); return Pt;
    };
    auto flux = [&](double x, double r, int d, int row)         // d: 0 axial, 1 radial
    {
        const P p = at(x, r); const G g = gradAt(x, r); const double* W = p.W; const double u = W[1+d], B = r*W[IB], eta = resistivity(m, W[LTE], p.e.zeff, p.e.lne);
        const double etaJ = withWaves(m, eta, p.e.lne, W[LTI], W[LTE], B, (g.psi[0]*g.psi[0] + g.psi[1]*g.psi[1])/(m.mu0*m.mu0*r*r), p.e.lne - W[LR]);
        const double along[2] = {g.psi[1], -g.psi[0]}, alongPe[2] = {g.pe[1], -g.pe[0]}, w = -m.hall*along[d]/(m.mu0*r*p.ne*m.qm); double ki, ke; conductivity(m, p.e.lne, W[LTI], W[LTE], B, eta, p.e.fKi, p.e.fY, ki, ke);
        if (row == 0) return p.rho*u;
        double T[2][2] = {{0, 0}, {0, 0}}; if (m.viscous && row > 0 && row < 4) visc(x, r, T);
        if (row < 3) return p.rho*u*W[row] + (row == 1 + d ? p.pi + p.pe + B*B/(2*m.mu0) : 0) + T[row-1][d];
        if (row == 3) return u*(p.pi*m.g/(m.g - 1) + 0.5*p.rho*(W[1]*W[1] + W[2]*W[2])) - ki*g.Ti[d] + W[1]*T[0][d] + W[2]*T[1][d];
        if (row == IB) return u*W[IB] + w*W[IB] - etaJ*g.psi[d]/(m.mu0*r*r) - m.hall*m.hallPe*alongPe[d]/(p.ne*m.qm*r);
        return p.rho*p.e.s*u + p.ne*(W[LTE]/(m.g - 1) - p.e.lne)*w;
    };
    const P p = at(x0, r0); const G g = gradAt(x0, r0); const double B = r0*p.W[IB], eta = resistivity(m, p.W[LTE], p.e.zeff, p.e.lne), Qei = exchangeHeat(m, p.W, eta);
    for (int i = 0; i < NV; i++) S[i] = diff6([&](double a) { return flux(x0 + a, r0, 0, i); }, h) + diff6([&](double a) { return (r0 + a)*flux(x0, r0 + a, 1, i); }, h)/r0;
    S[2] -= (p.pi + p.pe - B*B/(2*m.mu0))/r0; if (m.viscous) { double T[2][2]; S[2] -= visc(x0, r0, T)/r0; }
    for (int d = 0; d < 2; d++) S[3] -= p.W[1+d]*(-p.psi*g.psi[d]/(m.mu0*r0*r0) - g.pe[d]);
    S[3] -= Qei;
    auto qe = [&](double x, double r, int d) { const P q = at(x, r); double ki, ke; conductivity(m, q.e.lne, q.W[LTI], q.W[LTE], r*q.W[IB], resistivity(m, q.W[LTE], q.e.zeff, q.e.lne), q.e.fKi, q.e.fY, ki, ke); return -ke*gradAt(x, r).Te[d]; };
    const double divq = diff6([&](double a) { return qe(x0 + a, r0, 0); }, h) + diff6([&](double a) { return (r0 + a)*qe(x0, r0 + a, 1); }, h)/r0, j2 = (g.psi[0]*g.psi[0] + g.psi[1]*g.psi[1])/(m.mu0*m.mu0*r0*r0);
    S[LTE] -= (withWaves(m, eta, p.e.lne, p.W[LTI], p.W[LTE], B, j2, p.e.lne - p.W[LR])*j2 - Qei - divq)/(m.Re*std::exp(p.W[LTE]));
}
}
#endif
