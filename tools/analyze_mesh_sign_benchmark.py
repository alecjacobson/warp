# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize paired sign-query measurements and render the comparison figure."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_records(paths):
    """Read completed measurement records from retained JSONL files."""
    return [json.loads(line) for path in sorted(paths) for line in path.read_text().splitlines() if line.strip()]


def ratio(record):
    """Return normal time divided by one-ray parity time."""
    return record["medians_ms"]["normal_const"] / record["medians_ms"]["parity_const"]


def summarize(records):
    """Report aggregate costs and distributions without weighting each query as a replicate."""
    values = np.array([ratio(record) for record in records])
    if not len(values):
        return {"models": 0}
    normal = sum(record["medians_ms"]["normal_const"] for record in records)
    parity = sum(record["medians_ms"]["parity_const"] for record in records)
    spread = [
        (np.quantile(record["timings_ms"][method], 0.9) - np.quantile(record["timings_ms"][method], 0.1))
        / record["medians_ms"][method]
        for record in records
        for method in ("normal_const", "parity_const")
    ]
    paired_ranges = np.array(
        [
            np.quantile(
                np.array(record["timings_ms"]["normal_const"]) / record["timings_ms"]["parity_const"], [0.1, 0.9]
            )
            for record in records
        ]
    )
    result = {
        "models": len(records),
        "normal_sum_ms": normal,
        "parity_sum_ms": parity,
        "aggregate_ratio": normal / parity,
        "ratio_quantiles": dict(
            zip(
                ("p10", "p25", "median", "p75", "p90"),
                map(float, np.quantile(values, [0.1, 0.25, 0.5, 0.75, 0.9])),
                strict=True,
            )
        ),
        "parity_faster": int(np.count_nonzero(values > 1)),
        "normal_faster": int(np.count_nonzero(values < 1)),
        "parity_faster_all_middle_80pct_pairs": int(np.count_nonzero(paired_ranges[:, 0] > 1)),
        "normal_faster_all_middle_80pct_pairs": int(np.count_nonzero(paired_ranges[:, 1] < 1)),
        "relative_timing_p90_minus_p10": dict(
            zip(("median", "p95", "max"), map(float, np.quantile(spread, [0.5, 0.95, 1])), strict=True)
        ),
    }
    for method in ("normal_zero", "unsigned", "parity3"):
        if all(method in record["medians_ms"] for record in records):
            result[f"normal_over_{method}_median"] = float(
                np.median([record["medians_ms"]["normal_const"] / record["medians_ms"][method] for record in records])
            )
    return result


def ranks(values):
    """Assign average ranks including ties."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[inverse]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("/home/horde/projects/pseudonormal-tests/results/full-4963/selected_metadata.csv"),
    )
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--summary-csv", type=Path)
    parser.add_argument("--sweep-csv", type=Path)
    args = parser.parse_args()
    full = read_records((args.input / "full").glob("batch-*/results.jsonl"))
    cohorts = read_records((args.input / "cohorts").glob("batch-*/results.jsonl"))
    synthetic = read_records([args.input / "synthetic/results.jsonl"])
    if len(full) != 4963 or len({record["file_id"] for record in full}) != 4963:
        raise ValueError("The full corpus must contain exactly 4963 distinct meshes")
    if len({record["file_id"] for record in cohorts}) != 128 or len(synthetic) != 42:
        raise ValueError("Expected 128 cohort meshes and 42 synthetic cases")
    full_by_id = {record["file_id"]: record for record in full}
    valid_cohorts = [record for record in cohorts if "medians_ms" in record]
    for record in valid_cohorts:
        if (
            record["query_set"] == "uniform"
            and record["points_sha256"] != full_by_id[record["file_id"]]["points_sha256"]
        ):
            raise ValueError("Independent repeats used different input points")
    with args.metadata.open() as stream:
        metadata = {row["file_id"]: row for row in csv.DictReader(stream)}
    face_bins = ((0, 100), (100, 1000), (1000, 10000), (10000, 100000), (100000, 10000000))
    summary = {"full": summarize(full)}
    summary["face_bins"] = [
        {"minimum": lo, "maximum_exclusive": hi, **summarize([record for record in full if lo <= record["faces"] < hi])}
        for lo, hi in face_bins
    ]
    summary["cohorts"] = {
        name: summarize([record for record in valid_cohorts if record["query_set"] == name])
        for name in ("uniform", "surface", "inside", "outside")
    }
    repeats = [record for record in valid_cohorts if record["query_set"] == "uniform"]
    changes = np.array([ratio(record) / ratio(full_by_id[record["file_id"]]) - 1 for record in repeats])
    summary["independent_repeat"] = {
        "models": len(repeats),
        "median_ratio_change_percent": float(np.median(changes) * 100),
        "p95_absolute_ratio_change_percent": float(np.quantile(np.abs(changes), 0.95) * 100),
        "same_winner": sum((ratio(record) > 1) == (ratio(full_by_id[record["file_id"]]) > 1) for record in repeats),
    }
    features = {
        "triangles": [record["faces"] for record in full],
        "components": [record["components"] for record in full],
        "bbox_aspect": [record["bbox_aspect"] for record in full],
        "inside_fraction": [record["inside_fraction"] for record in full],
        "genus_sum": [
            record["components"] - float(metadata[record["file_id"]]["euler_characteristic"]) / 2 for record in full
        ],
        "surface_area_over_bbd_squared": [
            float(metadata[record["file_id"]]["total_area"]) / record["bbd"] ** 2 for record in full
        ],
        "median_triangle_aspect": [float(metadata[record["file_id"]]["median_aspect_ratio"]) for record in full],
        "mean_dihedral_angle": [float(metadata[record["file_id"]]["ave_dihedral_angle"]) for record in full],
    }
    ratios = np.array([ratio(record) for record in full])
    summary["spearman_with_normal_over_parity"] = {
        key: float(np.corrcoef(ranks(values), ranks(ratios))[0, 1]) for key, values in features.items()
    }
    summary["self_intersection_groups"] = {
        str(present): summarize(
            [record for record in full if (int(metadata[record["file_id"]]["num_self_intersections"]) > 0) == present]
        )
        for present in (False, True)
    }
    summary["component_groups"] = {
        label: summarize([record for record in full if lo <= record["components"] < hi])
        for label, lo, hi in (("1", 1, 2), ("2-9", 2, 10), ("10+", 10, 100000))
    }
    summary["sensitivity"] = {}
    sweep_records = [("cohorts", record) for record in valid_cohorts] + [("synthetic", record) for record in synthetic]
    for label in ("winding", "large_batch", "sah"):
        records = read_records((args.input / label).glob("batch-*/results.jsonl"))
        if len(records) != 32:
            raise ValueError(f"Expected 32 sensitivity records for {label}")
        sweep_records.extend((label, record) for record in records)
        baseline = [full_by_id[record["file_id"]] for record in records]
        changes = np.array(
            [ratio(record) / ratio(previous) - 1 for record, previous in zip(records, baseline, strict=True)]
        )
        summary["sensitivity"][label] = {
            "result": summarize(records),
            "matched_baseline": summarize(baseline),
            "median_ratio_change_percent": float(np.median(changes) * 100),
            "p95_absolute_ratio_change_percent": float(np.quantile(np.abs(changes), 0.95) * 100),
        }
    summary["synthetic"] = [
        {
            "file_id": record["file_id"],
            "faces": record["faces"],
            "query_set": record["query_set"],
            "ratio": ratio(record),
            "medians_ms": record["medians_ms"],
        }
        for record in synthetic
    ]
    summary["validation"] = {
        "invalid_queries": {
            method: sum(record["samples"] - record["validation"][method]["valid"] for record in full)
            for method in ("normal_const", "parity_const")
        },
        "skipped_cohorts": [record for record in cohorts if "skipped" in record],
    }
    (args.input / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    csv_path = args.summary_csv or args.input / "per_mesh.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            lineterminator="\n",
            fieldnames=(
                "file_id",
                "faces",
                "components",
                "bbox_aspect",
                "inside_fraction",
                "normal_ms",
                "parity_ms",
                "normal_over_parity",
            ),
        )
        writer.writeheader()
        for record in full:
            writer.writerow(
                {
                    **{
                        key: record[key] for key in ("file_id", "faces", "components", "bbox_aspect", "inside_fraction")
                    },
                    "normal_ms": record["medians_ms"]["normal_const"],
                    "parity_ms": record["medians_ms"]["parity_const"],
                    "normal_over_parity": ratio(record),
                }
            )

    if args.sweep_csv:
        with args.sweep_csv.open("w", newline="") as stream:
            methods = ("normal_const", "parity_const", "unsigned", "normal_zero", "parity3")
            fields = ("file_id", "family", "faces", "components", "query_set", "samples")
            writer = csv.DictWriter(
                stream,
                lineterminator="\n",
                fieldnames=("study", *fields, *(f"{method}_ms" for method in methods), "normal_over_parity"),
            )
            writer.writeheader()
            for study, record in sweep_records:
                writer.writerow(
                    {
                        "study": study,
                        **{key: record[key] for key in fields},
                        **{f"{method}_ms": record["medians_ms"].get(method, "") for method in methods},
                        "normal_over_parity": ratio(record),
                    }
                )

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axes = axes.ravel()
    axes[0].hexbin(
        [record["faces"] for record in full],
        ratios,
        xscale="log",
        yscale="log",
        gridsize=42,
        mincnt=1,
        bins="log",
        cmap="Blues",
    )
    centers, medians = [], []
    for lo, hi in face_bins:
        selected = [record for record in full if lo <= record["faces"] < hi]
        centers.append(np.exp(np.mean(np.log([record["faces"] for record in selected]))))
        medians.append(np.median([ratio(record) for record in selected]))
    axes[0].plot(centers, medians, "o-", color="#d97706", label="Median by size bin")
    axes[0].set(
        title="A  Full corpus: 4,963 meshes", xlabel="Triangle count", ylabel="Normal time / one-ray parity time"
    )
    axes[0].legend(loc="lower left", fontsize=8)
    names = ("uniform", "surface", "inside", "outside")
    cohort_values = [[ratio(record) for record in valid_cohorts if record["query_set"] == name] for name in names]
    axes[1].boxplot(
        cohort_values,
        tick_labels=("BBox uniform", "Near surface", "Inside only", "Outside only"),
        showfliers=False,
        widths=0.55,
    )
    axes[1].set(
        title="B  Query location: 128 stratified meshes", ylabel="Normal time / one-ray parity time", yscale="log"
    )
    for family, color in (("cube", "#2563eb"), ("torus", "#b45309")):
        for query_set, style in (("uniform", "-"), ("surface", "--")):
            selected = [
                record for record in synthetic if record["family"] == family and record["query_set"] == query_set
            ]
            axes[2].plot(
                [record["faces"] for record in selected],
                [ratio(record) for record in selected],
                marker="o",
                linestyle=style,
                color=color,
                label=f"{family.title()}, {'bbox' if query_set == 'uniform' else 'near surface'}",
            )
    axes[2].set(
        title="C  Controlled resolution sweeps",
        xlabel="Triangle count",
        ylabel="Normal time / one-ray parity time",
        xscale="log",
        yscale="log",
    )
    axes[2].legend(fontsize=8)
    for query_set, color in (("uniform", "#2563eb"), ("surface", "#b45309")):
        selected = [record for record in synthetic if record["family"] == "slabs" and record["query_set"] == query_set]
        axes[3].plot(
            [record["components"] for record in selected],
            [ratio(record) for record in selected],
            "o-",
            color=color,
            label="BBox uniform" if query_set == "uniform" else "Near surface",
        )
    axes[3].set(
        title="D  Separated slabs: fixed 49,152 triangles",
        xlabel="Connected components",
        ylabel="Normal time / one-ray parity time",
        xscale="log",
        yscale="log",
    )
    axes[3].legend(fontsize=8)
    for axis in axes:
        axis.axhline(1, color="#374151", linewidth=1, linestyle=":")
        axis.grid(alpha=0.15, which="major")
    figure.suptitle("Normal versus parity signing: above 1 means parity is faster", fontsize=15)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure)
    if args.figure.suffix.lower() == ".svg":
        args.figure.write_text("\n".join(line.rstrip() for line in args.figure.read_text().splitlines()) + "\n")
    figure.savefig(args.input / "comparison.png", dpi=170)
    figure.savefig(args.input / "comparison.pdf")
    print(
        json.dumps({key: value for key, value in summary.items() if key not in ("synthetic", "validation")}, indent=2)
    )


if __name__ == "__main__":
    main()
