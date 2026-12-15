.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Choosing How to Evaluate an Exact Geometric Predicate
=====================================================

.. currentmodule:: warp.geometry

Start with the scalar call, such as :func:`orient3d` or :func:`insphere`.
It returns the exact sign for finite inputs and works inside a branch taken by only
some threads. It is a good default on CPU and for inexpensive GPU tests such as
:func:`orient2d`. On GPU, the tile calls are especially worth trying for
:func:`insphere` and :func:`insphere_weighted`, where even a few expensive
retries can dominate a kernel. In a tile call, such as :func:`tile_insphere`,
the lanes of a tiled block share the work of each retry.

The scalar call returns three values, which a kernel unpacks as
``sign, estimate, valid = orient3d(a, b, c, d)``. ``sign`` is the exact sign as
an ``int32`` and ``valid`` is ``False`` for nonfinite input. If the kernel also
needs a magnitude, pass ``estimate=True`` to get an approximate determinant from
the same evaluation. Without the flag ``estimate`` is NaN. Pass the flag as a
constant, so that a sign-only kernel compiles without the estimate code. Where
a predicate certifies its sign in the input precision, the estimate costs the
same as the sign. A query that needs the exact expansion pays for converting
the result, which is most visible for binary64 sites.

* **If the kernel needs the sign immediately**, try ``tile_*`` when all
  lanes in a tiled block can reach the call. Each lane puts its sites and
  weights into tiles with :func:`warp.tile` and reads its sign from the returned
  tile with :func:`warp.untile`. Padded lanes participate with finite dummy
  operands and ``False`` in the ``active`` tile.
  All lanes help resolve one uncertain query at a time. This favors expensive
  retries scattered across blocks. When retries cluster, each affected block
  must finish several queries before any lane can continue the caller's work.
* **If the caller can consume the signs in a later pass**, run ``*_fast_filter``,
  keep each certified sign and queue the indices with ``PredicateStatus.UNCERTAIN``.
  Start with ``*_slow_expansion`` for a one-thread-per-query retry. For expensive
  retries, try ``tile_*_slow_expansion``. Every lane in a tiled block
  supplies the **same** queued query, and one lane writes its sign back to the
  original index.

For example, on a Blackwell GPU, 8,192 FP32 :func:`insphere` calls with 82
scattered retries took 312 µs scalar, 139 µs with an embedded tile call
and 68 µs with tile retries in a second pass. At the same retry count
the cheaper :func:`orient2d` took 10, 11 and 13 µs respectively.
On an FP64 sphere trace every call needed a retry. Tile retries in a second
pass were about 2× faster than scalar for the first 1,024 queries, while scalar
was about 3× faster for all 8,656 with the same 256 retry blocks.
See the :github:`per-predicate timings <design/exact-predicate-timings.md#warp-scalar-embedded-cooperative-and-two-pass-batches>`
and :github:`Delaunay replay timings <design/exact-predicate-revisited.md#timing-the-original-call-streams>`.

When predicate time matters, compare the scalar call with the schedule your
kernel can use. Keep the device, stored precision, query order and typical
batch size the same. Count uncertain queries per block and time the complete
operation, including queueing, the retry launch and writing signs back.

.. _geometric_predicates_gpu_resources:

CUDA block size and stack memory
--------------------------------

Scalar and ``*_slow_expansion`` calls keep the expansion digits in each
thread's registers and stack. For binary64 operands this limits a launch in
two ways:

* **Block size.** A launch fails with ``CUDA error 701: too many resources
  requested for launch`` when ``register_count * block_dim`` exceeds 65,536.
  Binary64 scalar calls with ``estimate=True``, and binary64 :func:`insphere`
  and :func:`insphere_weighted` in their scalar and ``*_slow_expansion`` forms,
  compile to the 255-register maximum. Launch them with ``block_dim`` of at
  most 256, which is the default. The other calls take roughly 25 to 140
  registers in a minimal kernel, so check before using a ``block_dim`` of 512
  or more.
* **Stack memory.** When a kernel is first launched, the driver reserves its
  per-thread stack for every thread the device can run at once, even if no
  query reaches the expansion. Binary64 :func:`insphere` needs about 10 KB per
  thread, which reserved more than 600 MiB on a Blackwell GPU. The other
  binary64 scalar calls need 1.4 to 8 KB, and binary32 calls about 1 KB or less.

If either limit matters, use ``tile_*``, or ``*_fast_filter`` followed
by ``tile_*_slow_expansion``. These keep the digits in block-shared
memory and stay below 1 KB of stack per thread. Use
:func:`warp.get_cuda_kernel_properties` to read both values for your own kernel.
