warp.optim.linear
=================

.. automodule:: warp.optim.linear
   :no-members:

.. currentmodule:: warp.optim.linear

API
---

.. autosummary::
   :nosignatures:
   :toctree: _generated

   BiCGSTAB
   CG
   CR
   FSAI
   GMRES
   KrylovSolve
   LinearOperator
   LinearSolverState
   MultiRHSOperator
   aslinearoperator
   bicgstab
   cg
   cr
   gmres
   preconditioner

Mixed-precision preconditioning
------------------------------

:class:`KrylovSolve` can use an :class:`FSAI` built from an FP64 source matrix
while solving in FP32. Source precision controls factor construction; factor
storage and vector arithmetic are separate choices. The solve state reserves
batched FSAI application in its working precision and retains the original
factors. For example, with an assembled FP64 SPD sparse matrix ``A``::

    M = FSAI(A, factor_dtype=wp.float32)
    solve = KrylovSolve(A, nrhs=8, method="cg", M=M,
                        working_dtype=wp.float32, residual="fresh", tol=1e-5)
    solve.solve(rhs, out)

Here ``rhs`` and ``out`` remain FP64; fresh residuals use the original FP64
system. Updating the matrix through the solve state does not refit ``M``:
callers remain responsible for refreshing or rebuilding their preconditioner.
:class:`MultiRHSOperator` also accepts an explicit vector ``dtype`` for batched
FSAI application. Arbitrary single-vector operators must already use the
requested working type; no implicit operator conversion is performed.
