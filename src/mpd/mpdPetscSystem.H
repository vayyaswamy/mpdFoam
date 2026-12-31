/*---------------------------------------------------------------------------*\
    mpdFoam is free software: you can redistribute it and/or modify it under the
    terms of the GNU General Public License as published by the Free Software
    Foundation, either version 3 of the License, or (at your option) any later
    version. It is distributed WITHOUT ANY WARRANTY. See the file COPYING.
    Copyright (C) 2026 Venkattraman Ayyaswamy
-------------------------------------------------------------------------------
Class
    Foam::mpdLinear::petscSystem

Description
    A block-coupled system in PETSc: a distributed matrix of block size bs
    (the unknowns of one cell), rows owned by the processor that owns the cell, so that the
    assembly never sends entries to another processor and the right-hand
    side is a plain local array.

    Matrices:
        base    the operator as assembled (assembleBase)
        work    base + a diagonal shift, rebuilt by setShift (time-varying
                conductivity, e.g. of a plasma); the solve uses work if a
                shift was set, base otherwise
        L       optional second operator for y = L x (the spatial operator
                of the Crank-Nicolson scheme)

    The KSP is set from the PETSc options database with the prefix given
    (default mpd_): defaults are set only where the database has no value,
    then the options string of the case is inserted (it overrides both).
    Defaults: serial: direct LU (preonly, nested dissection); parallel:
    GMRES(200), right preconditioned, additive Schwarz with overlap 2 and LU
    subdomain solves.  The factorization is reused while the operator does
    not change.

SourceFiles
    mpdPetscSystem.C

\*---------------------------------------------------------------------------*/

#ifndef mpdPetscSystem_H
#define mpdPetscSystem_H

#include "scalarField.H"
#include "labelList.H"
#include "word.H"
#include <string>
#include <functional>

typedef struct _p_Mat* mpdPetscMat;
typedef struct _p_Vec* mpdPetscVec;
typedef struct _p_KSP* mpdPetscKSP;

namespace Foam
{
namespace mpdLinear
{

class petscSystem
{
    // Private Data

        label nLocal_;
        label start_;
        label nGlobal_;
        label bs_;

        mpdPetscMat base_;
        mpdPetscMat work_;
        mpdPetscMat L_;
        mpdPetscVec x_;
        mpdPetscVec b_;
        mpdPetscVec y_;
        mpdPetscKSP ksp_;

        //- Which matrix the target of add() is: 0 base, 2 L
        label target_;

        //- The operator of the KSP changed since the last factorization
        bool operatorChanged_;

        //- A shift is active (work is the operator)
        bool shifted_;

        scalar relTol_;
        label maxIter_;

        label nIterations_;
        scalar initialResidual_;
        scalar residual_;
        label reason_;
        label nSolves_;

        //- Matrix type: aij or baij
        word matType_;

        //- Nonzeros per row (aij) and per block row in blocks (baij)
        labelList d_, o_, dB_, oB_;

        void createMat(mpdPetscMat& A);


public:

    // Constructors

        //- nLocal rows (a multiple of bs); d, o: nonzeros of every local row
        //  in the diagonal and off-diagonal parts, dB, oB: the same per
        //  block row in blocks; matType aij or baij (dense bs x bs blocks,
        //  block LU with pivoting inside the blocks); withL: create L
        petscSystem
        (
            const label nLocal,
            const label bs,
            const labelList& d,
            const labelList& o,
            const labelList& dB,
            const labelList& oB,
            const word& matType,
            const bool withL,
            const word& prefix,
            const scalar relTol,
            const label maxIter,
            const std::string& options
        );

        petscSystem(const petscSystem&) = delete;


    //- Destructor
    ~petscSystem();


    // Member Functions

        label nLocal() const { return nLocal_; }
        label start() const { return start_; }
        label nGlobal() const { return nGlobal_; }
        label blockSize() const { return bs_; }

        //- Begin an assembly of base (which = 0) or L (which = 2): zero it
        void beginAssembly(const label which);

        //- Add a dense block: nr rows x nc columns (global indices),
        //  values row-major
        void add
        (
            const label nr,
            const label* rows,
            const label nc,
            const label* cols,
            const scalar* vals
        );

        void add(const label row, const label col, const scalar v)
        {
            add(1, &row, 1, &col, &v);
        }

        //- End the assembly of base or L
        void endAssembly();

        //- Operator = base + diag(shift) (local rows); an empty shift
        //  returns to base
        void setShift(const scalarField& shift);

        //- As setShift, and further entries (global rows and columns, local
        //  rows only) added to the operator
        void setShift
        (
            const scalarField& shift,
            const labelUList& rows,
            const labelUList& cols,
            const scalarUList& vals
        );

        //- y = L x (local parts)
        void multL(const scalarField& x, scalarField& y);

        //- y = (operator) x (local parts)
        void mult(const scalarField& x, scalarField& y);

        //- Solve operator x = b; x is the initial guess (GMRES) and the
        //  result.  Returns true if converged.
        bool solve(const scalarField& b, scalarField& x);

        //- Solve J x = b from x = 0 with GMRES, where J is given by its
        //  product with a vector (local parts) and the assembled matrix is
        //  the preconditioner.  Returns true if the residual fell, also
        //  when relTol was not reached in maxIter iterations.
        bool solveMatrixFree
        (
            const std::function<void(const scalar*, scalar*)>& product,
            const scalarField& b,
            scalarField& x,
            const scalar relTol,
            const label maxIter
        );

        label nIterations() const { return nIterations_; }
        scalar initialResidual() const { return initialResidual_; }
        scalar residual() const { return residual_; }
        label reason() const { return reason_; }
};

} // End namespace mpdLinear
} // End namespace Foam

#endif

// ************************************************************************* //
