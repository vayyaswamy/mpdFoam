// Checks of the ionization model alone. Build: g++ -O2 -std=c++14 -I../src/mpd test_ionization.C
#include "ionization.H"
#include <cstdio>
using namespace mpd;
int main()
{
    const double kB = 1.380649e-23, me = 9.10938e-31, h = 6.62607015e-34, mi = 6.6335e-26, eV = 11604.5, pi = 3.14159265358979;
    Ionization a; a.lnSaha = std::log(2*mi*std::pow(2*pi*me*kB/(h*h), 1.5)); a.X = {0, 15.755*eV, 43.385*eV, 84.285*eV};
    a.levels = {{{0,1},{11.577,8},{11.802,4},{13.096,24},{13.319,12},{14.019,48},{14.242,24},{14.509,24},{14.690,12}},
        {{.059,6},{13.476,2},{16.420,20},{16.702,12},{17.177,6},{17.688,28},{18.016,6},{18.300,12},{18.438,10}},
        {{.111,29},{1.737,6},{4.124,2},{14.214,6},{17.856,1},{17.964,10},{19.460,14},{20.066,1},{20.222,8}},
        {{0,4},{3.478,16},{14.671,24},{31.133,24},{35.568,40}}};
    for (auto& s : a.levels) for (auto& l : s) l[0] *= eV;
    double e1 = 0, e2 = 0, e3 = 0, e4 = 0, each[5] = {0}; auto up = [](double& a, double b) { if (!(b <= a)) a = b; };
    for (double n = 1e16; n < 1e24; n *= 7) for (double T = .02; T < 100; T *= 1.13)
    {
        const double lr = std::log(n*mi), lT = std::log(T*eV), Te = T*eV, d = 1e-4/(1 + 16/T); const auto q = a.eval(lr, lT); const double Z = std::exp(q.lZ.v), P = Z*Te;
        const double c = std::abs(q.s.d[1]) + Z;
        up(e1, std::abs(Te*q.s.d[1] - q.eps.d[1])/(c*Te));                    // Te ds = d eps at constant density
        up(e2, std::abs(Te*q.s.d[0] - q.eps.d[0] + P)/(c*Te));                // Te ds = d eps - Z Te d ln rho at constant Te
        up(e3, std::abs(q.s.d[0] + Z*(1 + q.lZ.d[1]))/c);                     // Maxwell relation
        const auto p = a.eval(lr + d, lT), m = a.eval(lr - d, lT), u = a.eval(lr, lT + d), w = a.eval(lr, lT - d);
        auto D = [&](Dual<2> Ionization::State::*f, int i) { const double s = std::abs((q.*f).v) + std::abs((q.*f).d[0]) + std::abs((q.*f).d[1]) + (i == 1 ? 1e-3 : 1e-6);      // s vanishes in the cold gas
            up(each[i], std::abs(((p.*f).v - (m.*f).v)/(2*d) - (q.*f).d[0])/s); up(each[i], std::abs(((u.*f).v - (w.*f).v)/(2*d) - (q.*f).d[1])/s); up(e4, each[i]); };
        D(&Ionization::State::lZ, 0); D(&Ionization::State::s, 1); D(&Ionization::State::zeff, 2); D(&Ionization::State::fKi, 3); D(&Ionization::State::fY, 4);
    }
    printf("Te ds = d eps + p dv: %.1e %.1e   Maxwell: %.1e   derivatives against differences: %.1e\n", e1, e2, e3, e4);
    printf("derivatives of ln Z, s, zeff, fKi, fY: %.1e %.1e %.1e %.1e %.1e\n", each[0], each[1], each[2], each[3], each[4]);
    printf("Te (eV):   "); for (double T : {.5, .75, 1., 1.25, 1.5, 2., 3., 5., 10.}) printf("%7.2f", T);
    for (double n : {1e19, 1e20, 1e21, 1e22}) { printf("\nZ at %.0e:", n); for (double T : {.5, .75, 1., 1.25, 1.5, 2., 3., 5., 10.}) printf("%7.3f", std::exp(a.eval(std::log(n*mi), std::log(T*eV)).lZ.v)); }
    printf("\n"); const bool ok = e1 < 1e-9 && e2 < 1e-9 && e3 < 1e-9 && e4 < 1e-5; printf(ok ? "PASS\n" : "FAIL\n"); return !ok;
}
