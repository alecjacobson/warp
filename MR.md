<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
     SPDX-License-Identifier: Apache-2.0 -->

> **Temporary file.** This branch tracks `./MR.md` so reviewers can read and edit the draft. Copy the title and description below, then delete this file and commit its removal before opening the merge request.

# Add matrix inputs and intermediates to second-order jets [GH-2185]

## Context

Computing the Hessian of an elastic energy with respect to a 3×3 deformation gradient previously required seeding nine scalar jets by hand. Even when the inputs were vectors, an energy over tetrahedron vertices had to expand the determinant of its deformation gradient into scalar arithmetic. This branch lets both energies use the same matrix expressions they use with first-order jets. [NVIDIA/warp#2185](https://github.com/NVIDIA/warp/issues/2185)

## What does this change?

`wp.JetSpace2` accepts 2×2, 2×3, 3×2, and 3×3 matrix slots, matching the shapes supported by `wp.JetSpace`. Matrix slots can be mixed with other slots. A kernel can also build a matrix intermediate from jet-valued columns using helpers such as `J.make_mat33(c0, c1, c2)`. The input slots determine the derivative width in both cases.

```python
import warp as wp

J = wp.JetSpace2(wp.mat33)


@wp.func
def determinant_hessian(F: wp.mat33):
    return wp.determinant(J.seed(F)).hess  # 9×9, one direction per entry of F
```

The matrix types support entry and row indexing and assignment, arithmetic with jet and plain operands, matrix and vector products, componentwise operations, and reductions. Square matrices also support determinant, inverse, and SVD. Symmetric 3×3 matrices support `wp.eig3`.

### Notes for code review

- **Seeding and layout.** In `warp/_src/jet.py`, a matrix slot receives consecutive derivative directions in row-major order. In `warp/_src/jet_matrix.py`, each row is a vector of scalar jets. The public column constructors transpose that arrangement when assembling a matrix. The rectangular-slot tests exercise both orientations.
- **3×3 determinant.** The implementation uses `d det(F) = Σᵢⱼ cof(F)ᵢⱼ dFᵢⱼ`. One cofactor row gives the determinant value. All three rows contribute to the gradient and Hessian, including the derivative of each cofactor. Grouping those terms by row reduces compile time for the tetrahedron kernel.
- **Spectral derivatives.** `svd2`, `svd3`, and `eig3` differentiate the analytic first-order factor derivatives to assemble the Hessian one row at a time. Both jet orders use the same gap-clamping rules. Individual singular vectors and eigenvectors have no unique derivative at repeated values. The repeated-value test checks a polar-factor quantity with a known second derivative.

## Validation

### Bug reproducer

N/A. This is a feature request. The example above exercises the new matrix-slot API.

### Related-code audit

The first- and second-order jet tests cover the shared spectral rules. The forward-mode guide and FEM documentation now distinguish matrix intermediates within an energy from matrix-valued bound field operators. The FEM evaluator constructs second-order jets for scalar, `vec2`, and `vec3` operator values. Its reverse-over-forward path handles matrix-valued bound operators.

### Other validation

- All 134 tests across the four jet test modules passed with automatic CPU/CUDA device selection, including 22 matrix tests. Coverage includes scalar-reference energies, rectangular slots, finite differences of first-order gradients, repeated singular values, and a float16 SVD case.
- All 39 doctests in the focused documentation build passed, as did the pre-commit checks for the changed files.

The focused benchmark in `warp/examples/benchmarks/benchmark_jet_hessian.py` compares the same Neo-Hookean energy written with scalar jets and matrix jets. It checks the value, gradient, and full Hessian for all 8,192 float32 inputs. Cold time includes code generation, compilation, loading, and a synchronized first launch on one element. Warm time is the median of 25 synchronized launches on the full batch.

| Device | Differentiation inputs | Scalar cold (s) | Matrix cold (s) | Scalar warm (ms) | Matrix warm (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| CUDA | 3×3 deformation gradient | 79.918 | 57.580 | 0.040 | 0.041 |
| CUDA | Four tetrahedron vertices | 531.631 | 298.687 | 0.065 | 0.065 |
| CPU | 3×3 deformation gradient | 1.499 | 1.543 | 9.525 | 5.962 |
| CPU | Four tetrahedron vertices | 1.336 | 1.458 | 67.001 | 53.021 |

CUDA measurements used an RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb slice. The scalar tetrahedron cold time comes from an earlier build of the identical kernel. Its warm time was measured again for the final comparison. The matrix form compiled faster on this GPU for both energies. CPU cold builds took an additional 0.044 s and 0.122 s, respectively. Performance measurements cover these two elasticity kernels on one GPU architecture.

## Deferred work

Extending the FEM evaluator to seed matrix-valued bound operators is a separate change. The four matrix shapes here follow the existing first-order jet API.

## Checklist

- [x] The changes address the matrix input and intermediate cases in the linked issue.
- [x] Tests cover the new operations, mixed slot layouts, and numerical edge cases.
- [ ] Cross-architecture performance validation is pending. The measurements above cover Blackwell and CPU.
- [x] Updated the forward-mode jets guide, FEM documentation, and design notes.
- [x] Added the user-facing changelog fragment `changelog/2185.added.md`.
