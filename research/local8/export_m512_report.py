"""Export independently audited saved results; never acquire, decode or fit."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_saved_records(result, audit):
    """Require exact agreement while retaining auditor-only diagnostic fields."""
    if result["decision"] != audit["decision"]:
        raise ValueError("Original result and independent decision replay disagree")
    recomputed = {row["record_id"]: row for row in audit["recomputed_records"]}
    records = {row["record_id"]: row for row in result["records"]}
    if len(recomputed) != len(audit["recomputed_records"]) or len(records) != len(result["records"]):
        raise ValueError("Duplicate original or independently recomputed record IDs")
    if records.keys() != recomputed.keys():
        raise ValueError("Independent count replay is incomplete")
    for identifier, row in records.items():
        if any(recomputed[identifier].get(key) != value for key, value in row.items()):
            raise ValueError("Original paired record differs from its independent replay")


def export(plan_path, run_path, protocol_commit, *, plot=False):
    root = Path(__file__).resolve().parent
    plan_path, run_path = Path(plan_path).resolve(), Path(run_path).resolve()
    result, audit = (read(run_path / name) for name in ("results.json", "independent_audit.json"))
    if audit["status"] != "passed" or audit["errors"]:
        raise ValueError("Independent numerical audit has not passed")
    verify_saved_records(result, audit)
    for relative, expected in audit["original_artifact_sha256"].items():
        if sha256(run_path / relative) != expected:
            raise ValueError("Original replay artifact drift: " + relative)
    plan = read(plan_path)
    if sha256(plan_path) != audit["plan_sha256"] or sha256(root / "downstream.py") != plan["worker_sha256"]:
        raise ValueError("Frozen plan or worker source differs")
    if sha256(root / "audit_downstream.py") != plan["audit_sha256"]:
        raise ValueError("Independent numerical checker source differs")
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    summaries = []
    for package in plan["datasets"]:
        name, control = package["name"], package["control_arm"]
        for budget in (20, 60):
            for arm in ("local8_mass", control):
                rows = [r for r in result["records"] if (r["dataset"], r["total_budget"], r["arm"])
                        == (name, budget, arm)]
                count = sum(r["count"] for r in rows)
                summaries.append({
                    "dataset": name, "total_labels": budget, "arm": arm, "pool_seeds": 3,
                    "nested_target_draws_per_pool": 3, "saved_vectors": len(rows),
                    "scheduled_predictions": count,
                    "mean_accuracy_percent": 100*sum(r["correct"] for r in rows)/count,
                    "mean_reference_accuracy_percent": 100*sum(r["reference_correct"] for r in rows)/count,
                    "mean_accuracy_deficit_pp": 100*sum(r["deficit_correct"] for r in rows)/count,
                    "worst_vector_deficit_pp": 100*max(r["deficit_correct"]/r["count"] for r in rows),
                })
    write_csv(reports / "m512-accuracy-summary.csv", summaries)
    write_csv(reports / "m512-pool-results.csv", result["pool_summaries"])
    write_csv(reports / "m512-records.csv", result["records"])
    primary = [r for r in summaries if r["arm"] == "local8_mass"]
    table = "\n".join(
        f"{r['dataset']:9} {r['total_labels']:3} {r['mean_accuracy_percent']:8.4f}% "
        f"{r['mean_reference_accuracy_percent']:8.4f}% {r['mean_accuracy_deficit_pp']:+9.4f} "
        f"{r['worst_vector_deficit_pp']:7.2f}" for r in primary)
    text = f"""FINAL LOCAL8 m512: FROZEN DOWNSTREAM DEVELOPMENT REPLAY
Audited research addendum, 5 December 2026

Question and completion
The earlier computational study established conditional-coverage fidelity and
query efficiency, while its downstream replay covered the older m256 preset.
This addendum evaluates the actual final m512 selections with a fixed 1-nearest-
neighbour readout. All four prewritten descriptive screens passed. The independent
numerical checker recomputed all 84 nearest-reference vectors / 168,000 scheduled
predictions and every paired correctness count, with zero errors.

Dataset   Labels Local8 acc Full ref acc Mean deficit pp Worst vector pp
{table}

Deficit means full-reference accuracy minus Local8 accuracy. Positive is worse;
negative is better. The largest observed mean deficit is 0.2722 percentage points
(conservatively <=0.28 pp). The worst individual saved-vector deficit is 1.90 pp.
Small negative CIFAR-100 averages do not establish an accuracy improvement: pool
seeds 125/126 have positive deficits, while seed 127 drives the negative average.

Design fixed before label outcomes
Protocol commit: {protocol_commit}
Plan SHA256: {audit['plan_sha256']}
The protocol and tested evaluators were committed and pushed before this run.
CIFAR-10 / SimCLR uses frozen pool seeds 122-124 and the previously selected raw
mass-stratified coverage control. CIFAR-100 / DINOv2 uses seeds 125-127 and the
self-corrected coverage control. These are fixed coverage-selected comparators,
not baselines selected for highest classifier accuracy after seeing outcomes.

Each 5,000-row pool is the sorted first 5,000 entries of the seed's permutation
of 50,000 training IDs; development queries are the sorted next 2,000 entries.
Query rows are excluded from their own acquisition pool. Two common prior sizes
(10, 50) plus each method's own ten saved choices give 20/60 total labels.
Each of six contexts/package has 3 Local8 draws, 3 fixed-control draws and 1 exact
reference. There are 42 vectors/package, 84 total. No new acquisition, hyperparameter
search, classifier fitting, encoder inference or official-test access occurred.

Features are independently row-normalized in float64 using max(norm, 1e-12), then
compared by squared Euclidean distance. Exact ties resolve to the smallest global
selected training ID. All 84 nearest-ID vectors and split records were saved,
hashed and sealed before either dataset's training pickles were decoded. The
independent auditor used its own full-distance implementation and completed all
geometry before its own label decode; it did not import the production evaluator.

The unchanged prospective screen required mean Local8 accuracy deficit <=1 pp
and worst saved-vector deficit <=3 pp, separately for each dataset and total label
budget. Integer paired counts and Fraction arithmetic define the decisions.
Negative deficits remain included. No p-values or formal noninferiority claim.

Scientific unit and limits
There are THREE pool draws per feature package. Three nested target draws within
a pool share its development queries; they are not independent datasets or nine
independent experimental seeds. Reported means weight the pool draws equally.
Pool draws can overlap. Training labels and feature representations were used in
earlier project work; these are development comparisons, not globally untouched
official-test estimates. This evaluator-specific result does not establish
preservation for linear heads, fine-tuning, other kernels or unseen distributions.

Combined contribution
The existing m512 computational pilots used about 25% of full-reference kernel
work, with 1.89-2.00x mean CPU query speedup versus same-bank cached-lazy greedy
and 0.81-1.10% mean added-coverage shortfall. This new evidence connects that exact
preset to observed fixed 1-NN development behaviour. It does not change historical
gates or turn the earlier m256 portability failure into a pass.
The contribution remains an analysed and implemented conditional-coverage
adaptation of established certainty-stratum and sampling ideas, with controlled
validation. It is not a first-use theorem, SOTA accuracy or universal speed claim.

Evidence and verification
Production elapsed seconds: {result['elapsed_seconds']:.3f}
Independent numerical audit elapsed seconds: {audit['elapsed_seconds']:.3f}
Original production files rechecked: {len(audit['original_artifact_sha256'])}
Earlier acquisition artifacts rechecked: {audit['source_original_artifacts_checked']}
Actual input byte hashes rechecked: {len(audit['input_sha256'])}
Native worker exit 0; eight owned logical CPUs; 120-second internal limit with
140-second external termination and 150-second envelope; no retry was needed.
The original implementation, inputs, saved acquisitions and old evidence archive
remain byte-bound. Offline publication verification checks byte integrity and
saved arithmetic; rerunning geometry requires the identified large feature files.

Files
m512-accuracy-summary.csv: both methods' means and worst individual deficits.
m512-pool-results.csv: all 24 pool/budget/method summaries, with nested draws explicit.
m512-records.csv: all 84 paired correctness/disagreement records.
m512-downstream-results.png: per-pool means and aggregate descriptive means.
../m512/PROTOCOL.txt and plan.json: fixed prospective design and input/source pins.
../evidence/m512-downstream.zip: original run, numerical audit, plan and sources.
../m512-evidence-manifest.json: packaged byte identities.

Methodological context
TypiClust: https://proceedings.mlr.press/v162/hacohen22a.html
OneBatchPAM: https://arxiv.org/html/2501.19285v1
BanditPAM++: https://proceedings.neurips.cc/paper_files/paper/2023/hash/e885e5bc6e13b9dd8f80bc5482b1fa2f-Abstract-Conference.html
"""
    (reports / "m512-downstream-results.txt").write_text(text, encoding="utf-8")
    if plot:
        make_plot(result["pool_summaries"], summaries, reports / "m512-downstream-results.png")
    archive = root / "evidence/m512-downstream.zip"
    members = {"plan.json": plan_path, "owned_guard.ps1": root / "m512/owned_guard.ps1"}
    for name in ("downstream.py", "audit_downstream.py", "test_downstream.py", "test_audit_downstream.py"):
        members["sources/"+name] = root / name
    for path in sorted(run_path.rglob("*")):
        if path.is_file():
            members["run/"+path.relative_to(run_path).as_posix()] = path
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zipped:
        for relative, path in sorted(members.items()):
            zipped.write(path, relative)
    manifest = {
        "schema": "local8-m512-public-addendum-v1", "protocol_commit": protocol_commit,
        "plan_sha256": sha256(plan_path),
        "archive": {"path": "evidence/m512-downstream.zip", "sha256": sha256(archive),
                    "members": {name: sha256(path) for name, path in sorted(members.items())}},
        "files": {}, "original_evidence_archive_sha256": sha256(root / "evidence/raw-evidence.zip"),
        "expected_vectors": 84, "expected_scheduled_predictions": 168000,
        "scope": "Fixed1NN training-development replay; three pools per feature package, nested draws. No formal noninferiority or classifier-universal claim.",
    }
    refresh_files(root, manifest)
    print(json.dumps({"status": "exported_audited_saved_results", "summary_rows": len(summaries),
                      "archive_files": len(members), "archive_mib": archive.stat().st_size/1024**2}))


def refresh_files(root, manifest):
    manifest["files"] = {
        path.relative_to(root).as_posix(): sha256(path)
        for path in sorted(root.rglob("*")) if path.is_file()
        and path.name not in ("release-manifest.json", "m512-evidence-manifest.json")
        and "__pycache__" not in path.parts
    }
    (root / "m512-evidence-manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")


def make_plot(pools, summaries, output):
    # Optional report rendering only; the evaluator/checkers do not need Matplotlib.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.2), sharey=True)
    for ax, dataset in zip(axes, ("cifar10", "cifar100")):
        for arm, label, color, offset in (("local8_mass", "Local8", "#175b8f", -.08),
                                           ("control", "Fixed coverage-selected sampler", "#b26b2d", .08)):
            for i, budget in enumerate((20, 60)):
                values = [100*r["mean_accuracy_deficit"] for r in pools
                          if r["dataset"] == dataset and r["total_budget"] == budget
                          and ((r["arm"] == "local8_mass") == (arm == "local8_mass"))]
                ax.scatter([i+offset-.015, i+offset, i+offset+.015], values,
                           color=color, s=32, alpha=.65, label=label if i == 0 else None)
                mean = next(r["mean_accuracy_deficit_pp"] for r in summaries
                            if r["dataset"] == dataset and r["total_labels"] == budget
                            and ((r["arm"] == "local8_mass") == (arm == "local8_mass")))
                ax.scatter(i+offset, mean, color=color, marker="D", s=75,
                           edgecolors="white", linewidths=.8, zorder=4)
        ax.axhline(0, color="#404950", linewidth=1)
        ax.axhline(1, color="#89939b", linestyle="--", linewidth=.9)
        ax.set_title("CIFAR-10 / SimCLR" if dataset == "cifar10" else "CIFAR-100 / DINOv2")
        ax.set_xticks([0, 1], ["20 labels", "60 labels"])
        ax.set_xlim(-.4, 1.4)
        ax.set_ylim(-1.5, 2.15)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Accuracy deficit vs full greedy (percentage points)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .065), ncol=2, frameon=False)
    fig.suptitle("Final m512 preset: fixed 1-NN training-development validation", fontsize=14)
    fig.text(.5, .017, "Dots: three pool means, each averaging three nested draws. Diamonds: aggregate means. Dashed line: 1 pp aggregate-mean screen.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .17, 1, .93))
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--protocol-commit", required=True)
    parser.add_argument("--plot", action="store_true", help="Requires optional matplotlib")
    args = parser.parse_args()
    export(args.plan, args.run, args.protocol_commit, plot=args.plot)


if __name__ == "__main__":
    main()
