/*---------------------------------------------------------------------------*\
Application
    mpdFoam

Description
    Two-fluid solver for self-field magnetoplasmadynamic thrusters, built on
    the library libmpd. Returns 1 when the solution did not converge.

License
    mpdFoam is free software: you can redistribute it and/or modify it under the
    terms of the GNU General Public License as published by the Free Software
    Foundation, either version 3 of the License, or (at your option) any later
    version. It is distributed WITHOUT ANY WARRANTY. See the file COPYING.
    Copyright (C) 2026 Venkattraman Ayyaswamy
\*---------------------------------------------------------------------------*/
#include "fvCFD.H"
#include "mpdSolver.H"

int main(int argc, char *argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"
    return mpd::solve(runTime, mesh) ? 0 : 1;
}
