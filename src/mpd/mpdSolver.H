// Part of mpdFoam. Copyright (C) 2026 Venkattraman Ayyaswamy. License: GPL-3.0-or-later, see COPYING.
// Solves the case described by constant/mpdProperties on the given mesh and writes cells.csv to the case folder.
// Returns true when every steady state or time step converged.
#ifndef mpdSolver_H
#define mpdSolver_H
namespace Foam { class Time; class fvMesh; }
namespace mpd { bool solve(Foam::Time& runTime, Foam::fvMesh& mesh); }
#endif
