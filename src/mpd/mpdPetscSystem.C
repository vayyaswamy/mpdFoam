/*---------------------------------------------------------------------------*\
    mpdFoam is free software: you can redistribute it and/or modify it under the
    terms of the GNU General Public License as published by the Free Software
    Foundation, either version 3 of the License, or (at your option) any later
    version. It is distributed WITHOUT ANY WARRANTY. See the file COPYING.
    Copyright (C) 2026 Venkattraman Ayyaswamy
\*---------------------------------------------------------------------------*/

#include "mpdPetscSystem.H"
#include "error.H"
#include "Pstream.H"

#include <petscksp.h>
#include <fenv.h>
#include <cmath>
#include <vector>

// * * * * * * * * * * * * * * Local Functions * * * * * * * * * * * * * * //

namespace
{

// Floating-point trapping off inside PETSc, restored on scope exit
class noFpeTrap
{
    int saved_;

public:

    noFpeTrap()
    :
        saved_(fegetexcept())
    {
        fedisableexcept(FE_ALL_EXCEPT);
    }

    ~noFpeTrap()
    {
        feclearexcept(FE_ALL_EXCEPT);
        feenableexcept(saved_);
    }
};


void petscCheck(const PetscErrorCode ierr, const char* what)
{
    if (ierr)
    {
        FatalErrorInFunction
            << "PETSc error " << ierr << " in " << what
            << Foam::exit(Foam::FatalError);
    }
}


void emInitialisePetsc()
{
    PetscBool initialised = PETSC_FALSE;
    PetscInitialized(&initialised);

    if (!initialised)
    {
        noFpeTrap guard;
        petscCheck(PetscInitializeNoArguments(), "PetscInitialize");
        PetscPopSignalHandler();
    }
}


// Set "-key value" pairs of s where the database has no value
void emSetDefaults(const std::string& s)
{
    std::vector<std::string> tok;
    std::string w;
    for (const char ch : s + " ")
    {
        if (ch == ' ' || ch == '\t' || ch == '\n')
        {
            if (!w.empty())
            {
                tok.push_back(w);
                w.clear();
            }
        }
        else
        {
            w += ch;
        }
    }

    for (size_t i = 0; i < tok.size(); i++)
    {
        if (tok[i][0] != '-')
        {
            continue;
        }
        const bool hasValue = i + 1 < tok.size() && tok[i + 1][0] != '-';
        PetscBool set = PETSC_FALSE;
        petscCheck
        (
            PetscOptionsHasName(nullptr, nullptr, tok[i].c_str(), &set),
            "PetscOptionsHasName"
        );
        if (!set)
        {
            petscCheck
            (
                PetscOptionsSetValue
                (
                    nullptr,
                    tok[i].c_str(),
                    hasValue ? tok[i + 1].c_str() : nullptr
                ),
                "PetscOptionsSetValue"
            );
        }
    }
}

} // End anonymous namespace


// * * * * * * * * * * * * * Private Member Functions  * * * * * * * * * * * //

void Foam::mpdLinear::petscSystem::createMat(mpdPetscMat& A)
{
    Mat M;
    petscCheck(MatCreate(PETSC_COMM_WORLD, &M), "MatCreate");
    petscCheck(MatSetSizes(M, nLocal_, nLocal_, nGlobal_, nGlobal_), "MatSetSizes");
    petscCheck(MatSetType(M, matType_ == "baij" ? MATBAIJ : MATAIJ), "MatSetType");
    petscCheck(MatSetBlockSize(M, bs_), "MatSetBlockSize");

    if (matType_ == "baij")
    {
        std::vector<PetscInt> dn(dB_.size()), on(oB_.size());
        forAll(dB_, i)
        {
            dn[i] = dB_[i];
            on[i] = oB_[i];
        }
        petscCheck
        (
            MatSeqBAIJSetPreallocation(M, bs_, 0, dn.data()),
            "MatSeqBAIJSetPreallocation"
        );
        petscCheck
        (
            MatMPIBAIJSetPreallocation(M, bs_, 0, dn.data(), 0, on.data()),
            "MatMPIBAIJSetPreallocation"
        );
    }
    else
    {
        std::vector<PetscInt> dn(nLocal_), on(nLocal_);
        for (label i = 0; i < nLocal_; i++)
        {
            dn[i] = d_[i];
            on[i] = o_[i];
        }
        petscCheck
        (
            MatSeqAIJSetPreallocation(M, 0, dn.data()),
            "MatSeqAIJSetPreallocation"
        );
        petscCheck
        (
            MatMPIAIJSetPreallocation(M, 0, dn.data(), 0, on.data()),
            "MatMPIAIJSetPreallocation"
        );
    }
    petscCheck
    (
        MatSetOption(M, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE),
        "MatSetOption"
    );
    // Rows are always local
    petscCheck
    (
        MatSetOption(M, MAT_NO_OFF_PROC_ENTRIES, PETSC_TRUE),
        "MatSetOption"
    );
    A = M;
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

Foam::mpdLinear::petscSystem::petscSystem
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
)
:
    nLocal_(nLocal),
    start_(0),
    nGlobal_(nLocal),
    bs_(bs),
    base_(nullptr),
    work_(nullptr),
    L_(nullptr),
    x_(nullptr),
    b_(nullptr),
    y_(nullptr),
    ksp_(nullptr),
    target_(0),
    operatorChanged_(true),
    shifted_(false),
    relTol_(relTol),
    maxIter_(maxIter),
    nIterations_(0),
    initialResidual_(0),
    residual_(0),
    reason_(0),
    nSolves_(0),
    matType_(matType),
    d_(d),
    o_(o),
    dB_(dB),
    oB_(oB)
{
    emInitialisePetsc();

    if (matType_ != "aij" && matType_ != "baij")
    {
        FatalErrorInFunction
            << "matrixType aij | baij" << exit(FatalError);
    }

    noFpeTrap guard;

    {
        PetscInt n = nLocal_, s = 0, N = 0;
        MPI_Exscan(&n, &s, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD);
        MPI_Allreduce(&n, &N, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD);
        int rank = 0, size = 1;
        MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
        MPI_Comm_size(PETSC_COMM_WORLD, &size);
        start_ = rank ? s : 0;
        nGlobal_ = N;

        const std::string p("-" + prefix + "_");
        if (size == 1)
        {
            emSetDefaults
            (
                p + "ksp_type preonly " + p + "pc_type lu "
              + p + "pc_factor_mat_ordering_type nd"
            );
        }
        else
        {
            emSetDefaults
            (
                p + "ksp_type gmres " + p + "ksp_gmres_restart 200 "
              + p + "ksp_pc_side right "
              + p + "pc_type asm " + p + "pc_asm_overlap 2 "
              + p + "sub_pc_type lu " + p + "sub_pc_factor_mat_ordering_type nd"
            );
        }
    }

    if (!options.empty())
    {
        petscCheck
        (
            PetscOptionsInsertString(nullptr, options.c_str()),
            "PetscOptionsInsertString"
        );
    }

    createMat(base_);
    if (withL)
    {
        createMat(L_);
    }

    Vec x, b, y;
    petscCheck(MatCreateVecs(base_, &x, &b), "MatCreateVecs");
    petscCheck(VecDuplicate(b, &y), "VecDuplicate");
    x_ = x;
    b_ = b;
    y_ = y;

    KSP ksp;
    petscCheck(KSPCreate(PETSC_COMM_WORLD, &ksp), "KSPCreate");
    petscCheck
    (
        KSPSetOptionsPrefix(ksp, (prefix + "_").c_str()),
        "KSPSetOptionsPrefix"
    );
    petscCheck
    (
        KSPSetTolerances(ksp, relTol_, 1e-50, 1e10, maxIter_),
        "KSPSetTolerances"
    );
    petscCheck(KSPSetFromOptions(ksp), "KSPSetFromOptions");
    ksp_ = ksp;
}


// * * * * * * * * * * * * * * * * Destructor  * * * * * * * * * * * * * * * //

Foam::mpdLinear::petscSystem::~petscSystem()
{
    noFpeTrap guard;

    KSP ksp = ksp_;
    Mat A = base_, W = work_, L = L_;
    Vec x = x_, b = b_, y = y_;
    if (ksp) KSPDestroy(&ksp);
    if (A) MatDestroy(&A);
    if (W) MatDestroy(&W);
    if (L) MatDestroy(&L);
    if (x) VecDestroy(&x);
    if (b) VecDestroy(&b);
    if (y) VecDestroy(&y);
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

void Foam::mpdLinear::petscSystem::beginAssembly(const label which)
{
    noFpeTrap guard;

    if (which == 2 && !L_)
    {
        FatalErrorInFunction << "No L matrix" << exit(FatalError);
    }
    target_ = which;

    Mat A = which == 2 ? L_ : base_;
    PetscBool assembled = PETSC_FALSE;
    petscCheck(MatAssembled(A, &assembled), "MatAssembled");
    if (assembled)
    {
        petscCheck(MatZeroEntries(A), "MatZeroEntries");
    }
}


void Foam::mpdLinear::petscSystem::add
(
    const label nr,
    const label* rows,
    const label nc,
    const label* cols,
    const scalar* vals
)
{
    std::vector<PetscInt> r(rows, rows + nr), c(cols, cols + nc);
    petscCheck
    (
        MatSetValues
        (
            target_ == 2 ? L_ : base_,
            nr, r.data(), nc, c.data(), vals, ADD_VALUES
        ),
        "MatSetValues"
    );
}


void Foam::mpdLinear::petscSystem::endAssembly()
{
    noFpeTrap guard;

    Mat A = target_ == 2 ? L_ : base_;
    petscCheck(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY), "MatAssemblyBegin");
    petscCheck(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY), "MatAssemblyEnd");
    // Later assemblies keep the pattern of the first one
    petscCheck
    (
        MatSetOption(A, MAT_NEW_NONZERO_LOCATIONS, PETSC_FALSE),
        "MatSetOption"
    );

    if (target_ == 0)
    {
        operatorChanged_ = true;
        if (shifted_)
        {
            // The shift refers to the old base: drop it
            shifted_ = false;
        }
    }
}


void Foam::mpdLinear::petscSystem::setShift
(
    const scalarField& shift,
    const labelUList& rows,
    const labelUList& cols,
    const scalarUList& vals
)
{
    setShift(shift);

    if (!shifted_ || rows.empty())
    {
        return;
    }

    noFpeTrap guard;
    forAll(rows, i)
    {
        PetscInt r = rows[i], c = cols[i];
        PetscScalar v = vals[i];
        petscCheck(MatSetValues(work_, 1, &r, 1, &c, &v, ADD_VALUES), "MatSetValues");
    }
    petscCheck(MatAssemblyBegin(work_, MAT_FINAL_ASSEMBLY), "MatAssemblyBegin");
    petscCheck(MatAssemblyEnd(work_, MAT_FINAL_ASSEMBLY), "MatAssemblyEnd");
}


void Foam::mpdLinear::petscSystem::setShift(const scalarField& shift)
{
    noFpeTrap guard;

    if (shift.empty())
    {
        if (shifted_)
        {
            shifted_ = false;
            operatorChanged_ = true;
        }
        return;
    }

    if (!work_)
    {
        Mat W;
        petscCheck(MatDuplicate(base_, MAT_COPY_VALUES, &W), "MatDuplicate");
        work_ = W;
    }
    else
    {
        petscCheck(MatCopy(base_, work_, SAME_NONZERO_PATTERN), "MatCopy");
    }

    {
        PetscScalar* yp;
        petscCheck(VecGetArray(y_, &yp), "VecGetArray");
        for (label i = 0; i < nLocal_; i++)
        {
            yp[i] = shift[i];
        }
        petscCheck(VecRestoreArray(y_, &yp), "VecRestoreArray");
    }
    petscCheck(MatDiagonalSet(work_, y_, ADD_VALUES), "MatDiagonalSet");

    shifted_ = true;
    operatorChanged_ = true;
}


void Foam::mpdLinear::petscSystem::multL(const scalarField& x, scalarField& y)
{
    noFpeTrap guard;

    if (!L_)
    {
        FatalErrorInFunction << "No L matrix" << exit(FatalError);
    }

    {
        PetscScalar* xp;
        petscCheck(VecGetArray(x_, &xp), "VecGetArray");
        for (label i = 0; i < nLocal_; i++) xp[i] = x[i];
        petscCheck(VecRestoreArray(x_, &xp), "VecRestoreArray");
    }
    petscCheck(MatMult(L_, x_, y_), "MatMult");
    y.setSize(nLocal_);
    {
        const PetscScalar* yp;
        petscCheck(VecGetArrayRead(y_, &yp), "VecGetArrayRead");
        for (label i = 0; i < nLocal_; i++) y[i] = yp[i];
        petscCheck(VecRestoreArrayRead(y_, &yp), "VecRestoreArrayRead");
    }
}


void Foam::mpdLinear::petscSystem::mult(const scalarField& x, scalarField& y)
{
    noFpeTrap guard;

    {
        PetscScalar* xp;
        petscCheck(VecGetArray(x_, &xp), "VecGetArray");
        for (label i = 0; i < nLocal_; i++) xp[i] = x[i];
        petscCheck(VecRestoreArray(x_, &xp), "VecRestoreArray");
    }
    Vec t;
    petscCheck(VecDuplicate(y_, &t), "VecDuplicate");
    petscCheck(MatMult(shifted_ ? work_ : base_, x_, t), "MatMult");
    y.setSize(nLocal_);
    {
        const PetscScalar* tp;
        petscCheck(VecGetArrayRead(t, &tp), "VecGetArrayRead");
        for (label i = 0; i < nLocal_; i++) y[i] = tp[i];
        petscCheck(VecRestoreArrayRead(t, &tp), "VecRestoreArrayRead");
    }
    petscCheck(VecDestroy(&t), "VecDestroy");
}


bool Foam::mpdLinear::petscSystem::solve(const scalarField& b, scalarField& x)
{
    noFpeTrap guard;

    Mat A = shifted_ ? work_ : base_;

    {
        PetscScalar* bp;
        PetscScalar* xp;
        petscCheck(VecGetArray(b_, &bp), "VecGetArray");
        petscCheck(VecGetArray(x_, &xp), "VecGetArray");
        for (label i = 0; i < nLocal_; i++)
        {
            bp[i] = b[i];
            xp[i] = x[i];
        }
        petscCheck(VecRestoreArray(b_, &bp), "VecRestoreArray");
        petscCheck(VecRestoreArray(x_, &xp), "VecRestoreArray");
    }

    // Delta form: r = b - A x, A d = r from d = 0, x += d (any KSP type,
    // the tolerance relative to the residual of the current state)
    Vec r, d;
    petscCheck(VecDuplicate(b_, &r), "VecDuplicate");
    petscCheck(VecDuplicate(b_, &d), "VecDuplicate");
    petscCheck(MatMult(A, x_, r), "MatMult");
    petscCheck(VecAYPX(r, -1.0, b_), "VecAYPX");
    {
        PetscReal r0 = 0;
        petscCheck(VecNorm(r, NORM_2, &r0), "VecNorm");
        initialResidual_ = r0;
    }

    petscCheck(KSPSetOperators(ksp_, A, A), "KSPSetOperators");
    petscCheck
    (
        KSPSetReusePreconditioner
        (
            ksp_,
            operatorChanged_ ? PETSC_FALSE : PETSC_TRUE
        ),
        "KSPSetReusePreconditioner"
    );
    petscCheck(KSPSetInitialGuessNonzero(ksp_, PETSC_FALSE), "KSPSetInitialGuessNonzero");
    petscCheck(VecSet(d, 0.0), "VecSet");
    petscCheck(KSPSolve(ksp_, r, d), "KSPSolve");
    petscCheck(VecAXPY(x_, 1.0, d), "VecAXPY");
    petscCheck(VecDestroy(&r), "VecDestroy");
    petscCheck(VecDestroy(&d), "VecDestroy");
    operatorChanged_ = false;
    nSolves_++;

    PetscInt its = 0;
    KSPConvergedReason reason;
    KSPGetIterationNumber(ksp_, &its);
    KSPGetConvergedReason(ksp_, &reason);
    nIterations_ = its;
    reason_ = label(reason);

    // True residual (preonly reports none)
    {
        Vec r;
        petscCheck(VecDuplicate(b_, &r), "VecDuplicate");
        petscCheck(MatMult(A, x_, r), "MatMult");
        petscCheck(VecAYPX(r, -1.0, b_), "VecAYPX");
        PetscReal rn = 0;
        petscCheck(VecNorm(r, NORM_2, &rn), "VecNorm");
        residual_ = rn;
        petscCheck(VecDestroy(&r), "VecDestroy");
    }

    {
        const PetscScalar* xp;
        petscCheck(VecGetArrayRead(x_, &xp), "VecGetArrayRead");
        for (label i = 0; i < nLocal_; i++)
        {
            x[i] = xp[i];
        }
        petscCheck(VecRestoreArrayRead(x_, &xp), "VecRestoreArrayRead");
    }

    return std::isfinite(residual_) && reason > 0;
}


namespace
{

PetscErrorCode shellMult(Mat M, Vec x, Vec y)
{
    void* p;
    PetscErrorCode ierr = MatShellGetContext(M, &p);
    if (ierr) return ierr;
    const PetscScalar* xp;
    PetscScalar* yp;
    ierr = VecGetArrayRead(x, &xp);
    if (ierr) return ierr;
    ierr = VecGetArray(y, &yp);
    if (ierr) return ierr;
    (*static_cast<const std::function<void(const Foam::scalar*, Foam::scalar*)>*>(p))(xp, yp);
    ierr = VecRestoreArray(y, &yp);
    if (ierr) return ierr;
    return VecRestoreArrayRead(x, &xp);
}

} // End anonymous namespace


bool Foam::mpdLinear::petscSystem::solveMatrixFree
(
    const std::function<void(const scalar*, scalar*)>& product,
    const scalarField& b,
    scalarField& x,
    const scalar relTol,
    const label maxIter
)
{
    noFpeTrap guard;

    {
        PetscScalar* bp;
        petscCheck(VecGetArray(b_, &bp), "VecGetArray");
        for (label i = 0; i < nLocal_; i++) bp[i] = b[i];
        petscCheck(VecRestoreArray(b_, &bp), "VecRestoreArray");
    }

    Mat J;
    petscCheck
    (
        MatCreateShell
        (
            PETSC_COMM_WORLD, nLocal_, nLocal_, nGlobal_, nGlobal_,
            const_cast<void*>(static_cast<const void*>(&product)), &J
        ),
        "MatCreateShell"
    );
    petscCheck
    (
        MatShellSetOperation(J, MATOP_MULT, (void(*)(void))shellMult),
        "MatShellSetOperation"
    );

    petscCheck(KSPSetType(ksp_, KSPGMRES), "KSPSetType");
    petscCheck(KSPSetPCSide(ksp_, PC_RIGHT), "KSPSetPCSide");
    petscCheck(KSPGMRESSetRestart(ksp_, maxIter), "KSPGMRESSetRestart");
    petscCheck(KSPSetTolerances(ksp_, relTol, 1e-50, 1e10, maxIter), "KSPSetTolerances");
    petscCheck(KSPSetOperators(ksp_, J, base_), "KSPSetOperators");
    petscCheck(KSPSetReusePreconditioner(ksp_, PETSC_FALSE), "KSPSetReusePreconditioner");
    petscCheck(KSPSetInitialGuessNonzero(ksp_, PETSC_FALSE), "KSPSetInitialGuessNonzero");
    petscCheck(VecNorm(b_, NORM_2, &initialResidual_), "VecNorm");
    petscCheck(VecSet(x_, 0.0), "VecSet");
    petscCheck(KSPSolve(ksp_, b_, x_), "KSPSolve");
    operatorChanged_ = false;
    nSolves_++;

    PetscInt its = 0;
    KSPConvergedReason reason;
    PetscReal rn = 0;
    KSPGetIterationNumber(ksp_, &its);
    KSPGetConvergedReason(ksp_, &reason);
    KSPGetResidualNorm(ksp_, &rn);
    nIterations_ = its;
    reason_ = label(reason);
    residual_ = rn;

    {
        const PetscScalar* xp;
        petscCheck(VecGetArrayRead(x_, &xp), "VecGetArrayRead");
        for (label i = 0; i < nLocal_; i++) x[i] = xp[i];
        petscCheck(VecRestoreArrayRead(x_, &xp), "VecRestoreArrayRead");
    }
    petscCheck(MatDestroy(&J), "MatDestroy");

    return
        std::isfinite(residual_) && residual_ < initialResidual_
     && (reason > 0 || reason == KSP_DIVERGED_ITS);
}


// ************************************************************************* //
