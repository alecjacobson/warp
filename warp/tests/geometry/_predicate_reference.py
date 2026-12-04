# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent host reference for predicates on stored binary32 or binary64 operands."""

import itertools
import math
from fractions import Fraction


def rational_determinant(points, weights, lifted):
    coords = [[Fraction(float(x)) for x in row] for row in points]
    rows = [[x - y for x, y in zip(p, coords[-1], strict=True)] for p in coords[:-1]]
    if lifted:
        for i, row in enumerate(rows):
            row.append(sum(x * x for x in row) - Fraction(float(weights[i])) + Fraction(float(weights[-1])))
    det = Fraction(0)
    for perm in itertools.permutations(range(len(rows))):
        parity = sum(a > b for a, b in itertools.combinations(perm, 2))
        det += (-1) ** parity * math.prod(row[j] for row, j in zip(rows, perm, strict=True))
    return det
