// Part of mpdFoam. Copyright (C) 2026 Venkattraman Ayyaswamy. License: GPL-3.0-or-later, see COPYING.
/* Ionization equilibrium at the electron temperature, for any number of stages with their excited levels.
   Per heavy particle: x_k is the share of stage k, Z = sum k x_k, and rhoE = Z rho = m_i n_e.
     rhoE x_(k+1)/x_k = saha Te^1.5 Q_(k+1)/Q_k exp(-I_k/Te),   saha = 2 m_i (2 pi m_e k/h^2)^1.5,
     Q_k = sum g exp(-E/Te),   U_k = mean excitation energy,   X_k = sum of the potentials below stage k (energies in K).
   Electrons, excitation and ionization together have the energy  eps = 1.5 Z Te + sum x_k (X_k + U_k)  and the entropy
     s = Z (2.5 + ln(saha Te^1.5) - ln rhoE) + sum x_k (-ln x_k + ln Q_k + U_k/Te),   in units of k,
   which satisfy Te ds = d eps + Z Te rho d(1/rho) exactly, so one entropy equation contains the cost of ionization.
   All results carry their derivatives with respect to ln rho and ln Te. */
#ifndef mpd_ionization_H
#define mpd_ionization_H
#include "dual.H"
#include <vector>
#include <algorithm>
namespace mpd
{
class Ionization
{
public:
    typedef Dual<2> D;
    struct State { double lr, lT; D lZ, s, eps, zeff, fKi, fY; };     // zeff = <k^2>/<k>; fKi, fY: factors on the ion heat conductivity and ion Hall parameter
    double lnSaha = 0; std::vector<double> X; std::vector<std::vector<std::array<double, 2>>> levels;      // X_k and (E, g), energies in K

    const State& operator()(double lr, double lT) const
    {
        for (const State& q : memo) if (q.lr == lr && q.lT == lT) return q;
        State& q = memo[next]; next = (next + 1)%memo.size(); q = eval(lr, lT); return q;
    }
    State eval(double lr, double lT) const
    {
        const size_t n = X.size(); const D r = D::var(lr, 0), t = D::var(lT, 1), iT = exp(-t);
        std::vector<D> lQ(n), U(n), A(n), L(n);
        for (size_t k = 0; k < n; k++)
        {
            D Q(0.0), E(0.0); for (const auto& l : levels[k]) { const D g = exp(iT*(-l[0]))*l[1]; Q = Q + g; E = E + g*l[0]; }
            lQ[k] = log(Q); U[k] = E/Q; A[k] = lQ[k] - iT*X[k] + (t*1.5 + lnSaha)*double(k);
        }
        // y = ln rhoE from  F(y) = ln Z(y) - y + ln rho = 0;  F' = -1 - var/Z <= -1, so the root is unique
        D y(lr); double step = 1;
        auto newton = [&]() { for (size_t k = 0; k < n; k++) L[k] = A[k] - y*double(k); const D Z1 = sum(L, 1), Z2 = sum(L, 2), Z0 = sum(L, 0);
            const double z = std::exp(Z1.v - Z0.v), var = std::exp(Z2.v - Z0.v) - z*z; return D((Z1 - Z0 - y + r)/(1 + std::max(var, 0.0)/z)); };
        for (int i = 0; i < 200 && std::abs(step) > 1e-13; i++) { step = newton().v; y = D(y.v + std::max(-5.0, std::min(5.0, step))); }
        y = y + newton();           // one more step with derivatives makes them exact
        for (size_t k = 0; k < n; k++) L[k] = A[k] - y*double(k);
        State q; q.lr = lr; q.lT = lT; q.lZ = y - r; const D S0 = sum(L, 0), Z = exp(q.lZ);
        q.s = Z*(t*1.5 + (2.5 + lnSaha) - y); q.eps = Z*exp(t)*1.5;
        for (size_t k = 0; k < n; k++) { const D lx = L[k] - S0, x = exp(lx); q.s = q.s + x*(lQ[k] - lx + U[k]*iT); q.eps = q.eps + x*(U[k] + X[k]); }
        q.zeff = exp(sum(L, 2) - sum(L, 1));
        const D z = exp(sum(L, 1) - sum(L, 0, 1));       // mean charge of the ions alone
        q.fY = q.zeff/(z*z); q.fKi = q.fY/(z*z); return q;
    }
private:
    static D sum(const std::vector<D>& L, int p, size_t from = 0)       // ln sum k^p exp(L_k), without overflow
    {
        if (p > 0) from = std::max(from, size_t(1));
        double m = -1e300; for (size_t k = from; k < L.size(); k++) m = std::max(m, L[k].v);
        D s(0.0); for (size_t k = from; k < L.size(); k++) s = s + exp(L[k] - m)*(p == 0 ? 1.0 : std::pow(double(k), p)); return log(s) + m;
    }
    mutable std::array<State, 16> memo = blank(); mutable size_t next = 0;
    static std::array<State, 16> blank() { std::array<State, 16> a; for (State& q : a) q.lr = q.lT = 1e300; return a; }
};
inline double lift(const Dual<2>& f, double, double, double, double) { return f.v; }
template<int N> inline Dual<N> lift(const Dual<2>& f, const Dual<N>& lr, const Dual<N>& lT, double, double)
{ Dual<N> r(f.v); for (int i = 0; i < N; i++) r.d[i] = f.d[0]*lr.d[i] + f.d[1]*lT.d[i]; return r; }
inline double valueOf(double a) { return a; }
template<int N> inline double valueOf(const Dual<N>& a) { return a.v; }
}
#endif
