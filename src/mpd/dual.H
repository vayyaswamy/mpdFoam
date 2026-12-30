// Part of mpdFoam. Copyright (C) 2026 Venkattraman Ayyaswamy. License: GPL-3.0-or-later, see COPYING.
// Forward-mode automatic differentiation with N derivatives
#ifndef mpd_dual_H
#define mpd_dual_H
#include <cmath>
#include <array>
namespace mpd
{
template<int N> struct Dual
{
    double v; double d[N];
    Dual(): v(0) { for (int i=0;i<N;i++) d[i]=0; }
    Dual(double a): v(a) { for (int i=0;i<N;i++) d[i]=0; }
    static Dual var(double a, int k) { Dual r(a); r.d[k]=1; return r; }
};
#define FORN for (int i=0;i<N;i++)
template<int N> inline Dual<N> operator+(Dual<N> a, const Dual<N>& b){ a.v+=b.v; FORN a.d[i]+=b.d[i]; return a; }
template<int N> inline Dual<N> operator-(Dual<N> a, const Dual<N>& b){ a.v-=b.v; FORN a.d[i]-=b.d[i]; return a; }
template<int N> inline Dual<N> operator-(Dual<N> a){ a.v=-a.v; FORN a.d[i]=-a.d[i]; return a; }
template<int N> inline Dual<N> operator*(const Dual<N>& a, const Dual<N>& b){ Dual<N> r(a.v*b.v); FORN r.d[i]=a.d[i]*b.v+a.v*b.d[i]; return r; }
template<int N> inline Dual<N> operator/(const Dual<N>& a, const Dual<N>& b){ Dual<N> r(a.v/b.v); FORN r.d[i]=(a.d[i]-r.v*b.d[i])/b.v; return r; }
template<int N> inline Dual<N> operator+(Dual<N> a, double b){ a.v+=b; return a; }
template<int N> inline Dual<N> operator+(double b, Dual<N> a){ a.v+=b; return a; }
template<int N> inline Dual<N> operator-(Dual<N> a, double b){ a.v-=b; return a; }
template<int N> inline Dual<N> operator-(double b, const Dual<N>& a){ return (-a)+b; }
template<int N> inline Dual<N> operator*(Dual<N> a, double b){ a.v*=b; FORN a.d[i]*=b; return a; }
template<int N> inline Dual<N> operator*(double b, const Dual<N>& a){ return a*b; }
template<int N> inline Dual<N> operator/(const Dual<N>& a, double b){ return a*(1.0/b); }
template<int N> inline Dual<N> operator/(double b, const Dual<N>& a){ return Dual<N>(b)/a; }
template<int N> inline Dual<N> exp(const Dual<N>& a){ Dual<N> r(std::exp(a.v)); FORN r.d[i]=r.v*a.d[i]; return r; }
template<int N> inline Dual<N> log(const Dual<N>& a){ Dual<N> r(std::log(a.v)); FORN r.d[i]=a.d[i]/a.v; return r; }
template<int N> inline Dual<N> sqrt(const Dual<N>& a){ Dual<N> r(std::sqrt(a.v)); FORN r.d[i]=0.5*a.d[i]/r.v; return r; }
template<int N> inline Dual<N> max(const Dual<N>& a, const Dual<N>& b){ return a.v>=b.v?a:b; }
template<int N> inline Dual<N> min(const Dual<N>& a, const Dual<N>& b){ return a.v<=b.v?a:b; }
#undef FORN
}
#endif
