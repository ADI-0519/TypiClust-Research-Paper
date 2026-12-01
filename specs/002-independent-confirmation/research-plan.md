# Research Plan: Independent Seed Confirmation and CCFL Mechanism Controls

**Feature ID:** `002-independent-confirmation`

**Status:** Prepared, not executed

**Prepared:** 2026-11-27

**Scope:** CIFAR-10 frozen-embedding selection, fixed checkpoints, fixed twenty-seed cohort

This document defines a bounded follow-up to the historical experiments. Its
purpose is to estimate whether the existing CCFL modification improves on the
local TPCRP implementation and to distinguish global coverage from local
centroid centrality. A positive result is not a completion requirement. Null,
negative, mixed, and incomplete outcomes must remain visible.

The study is locally specified. It is **not externally preregistered**. The plan,
configurations, analysis rules, and implementation must be frozen in a recorded
Git commit before the first study outcome is inspected. Configuration digests,
checkpoint hashes, environment metadata, and run artifacts bind executions to
that local freeze. A prepared configuration is not evidence of completed runs.

The local seal additionally records the seven extracted CIFAR-10 files consumed
by torchvision, checking official MD5 values and recording SHA-256, and hashes
the representation loader's support files. The runtime fingerprint includes
Python, scientific package versions, CUDA/device and deterministic cuBLAS
configuration. New embedding caches bind their generation inputs and exact NPY
bytes in immutable manifests; loading and study verification reject mismatches.
This records local execution provenance, not independent third-party validation.

## 1. Motivation and existing evidence

The historical [pilot configuration](../../configs/protocol_v2_pilot.yaml)
uses replicate seeds 42-46. The historical
[SimCLR confirmation configuration](../../configs/protocol_v2_confirmation.yaml)
uses seeds 42-51, reusing all five pilot seeds. The original progression rule
also conditions further work on a positive pilot. Consequently, the ten-seed
pooled estimate cannot be described as ten fresh confirmation replicates.

At CIFAR-10 budget 10, the saved historical SimCLR outcomes give:

| Cohort | Seeds | Mean paired CCFL minus TPCRP accuracy |
|---|---|---:|
| Reused pilot cohort | 42-46 | +6.542 percentage points |
| Additional historical cohort | 47-51 | +0.370 percentage points |
| Historical pooled cohort | 42-51 | +3.456 percentage points |

These are descriptive arithmetic summaries of the same historical artifacts,
not three independent studies. All seeds 42-51 are now exposed. The discrepancy
motivates a genuinely disjoint seed cohort; it does not establish why the
results differ. The historical DINOv2 comparison reports +3.425 percentage
points across seeds 42-51 under a different fixed representation. It is useful
representation evidence, not another dataset.

The [historical evidence summary](../../results/bullet2_evidence.json) and
canonical run JSON remain historical records. The
[confirmation audit](../../scripts/audit_confirmation.py) reports cohort overlap
and descriptive splits without rewriting scores or treating an effect threshold
as an integrity test. Any additional previously inspected seeds must be added
to the exposure history before launch. New seeds do not erase prior knowledge
of this dataset, its test set, or the method's historical outcomes.

## 2. Research questions and contribution boundary

1. **Accuracy:** Under the fixed SimCLR checkpoint and evaluator, does CCFL
   improve test accuracy over the local TPCRP implementation at ten labels?
2. **Representation replication:** Is the direction and size of that comparison
   consistent under the separately fixed DINOv2 checkpoint?
3. **Mechanism:** Does cross-cluster facility coverage add anything beyond
   choosing the closest-to-centroid point among the same typical candidates?
4. **Weighting:** Do cluster-size weights change selections or downstream
   outcomes under this configuration?
5. **Behaviour across rounds:** How do accuracy, selection geometry, and cost
   change along the fixed nested acquisition trajectory?

The proposed contribution is a controlled investigation of density-constrained
coverage and its failure modes. Adding a facility-location objective to an
existing selector is not, by itself, a demonstrated novel research contribution.
The current study cannot establish state-of-the-art performance because it does
not yet include all relevant modern coverage baselines or a second dataset.

## 3. Relationship to primary research

- [TypiClust, ICML 2022](https://proceedings.mlr.press/v162/hacohen22a.html)
  combines self-supervised representations, clustering for diversity, and
  nearest-neighbour typicality. Its experiments include several training
  frameworks. Our fixed-head benchmark evaluates selection in one restricted
  setting; it does not reproduce the paper's full semi-supervised headline.
- [ProbCover, NeurIPS 2022](https://arxiv.org/abs/2205.11320) selects points to
  cover probability mass within fixed-radius neighbourhoods. It is a relevant
  low-budget comparator already available locally. Radius policy and its use of
  class-count metadata must be explicit.
- [MaxHerding, ECCV 2024](https://arxiv.org/abs/2407.12212) generalizes hard-ball
  coverage to smooth similarity kernels and relates coverage maximization to
  facility location and kernel k-medoids. It directly addresses the gap between
  density and centrality, and evaluates both nearest-neighbour and linear
  classifiers. It is the highest-priority unimplemented comparative baseline.
  The authors provide [code](https://github.com/BorealisAI/uherding).
- [ActiveFT, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Xie_Active_Finetuning_Exploiting_Annotation_Budget_in_the_Pretraining-Finetuning_Paradigm_CVPR_2023_paper.html)
  studies representative and diverse annotation selection in a pretrained-model
  setting. It belongs in the related-work comparison; its finetuning results
  should not be directly compared with our frozen-head scores.
- [Uncertainty Herding, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/0302fb83c62991efbccf0a003e4f5a92-Abstract-Conference.html),
  [DCoM](https://arxiv.org/abs/2407.01804), and
  [CTypiClust, VISAPP 2025](https://www.scitepress.org/Papers/2025/131394/131394.pdf)
  already investigate combining coverage or typicality with uncertainty across
  budgets. A future budget-adaptive extension needs comparison with this work.
- [Epsilon-adaptive selection, August 2026 preprint](https://arxiv.org/abs/2608.03249)
  and [entropic optimal-transport selection, October 2026 preprint](https://arxiv.org/abs/2610.01199)
  are additional contemporary related work. They are preprints, not evidence
  that the present method is competitive with their reported results.

This is a targeted primary-source review, not an exhaustive novelty assessment.
External implementations must be pinned to explicit revisions before they
become claim-producing baselines.

## 4. CCFL objective and the centroid control

The [implemented selector](../../src/selectors.py) constructs up to five
highest-typicality candidates per selected cluster, initializes one point per
cluster at its most typical candidate, and makes one coordinate-refinement
pass. Its target points are the centroids of the clusters chosen for that round.
For selected candidate set S, its objective is:

```text
F(S) = sum_j w_j max_{x in S} s(c_j, x)
s(c, x) = clip((1 + cosine(c, x)) / 2, 0, 1)
```

The full method uses cluster-size weights; `ccfl_unweighted` uses unit weights.
The candidate sets and the one-per-cluster constraint remain fixed during
refinement. This coordinate search is not the standard unrestricted greedy
submodular algorithm: the usual 1 - 1/e cardinality guarantee must not be
attributed to this implementation.

**Conditional decomposition.** Suppose that, for every feasible candidate
combination, each target centroid's best facility belongs to its own cluster.
Then the maximum separates by cluster, and maximizing F is equivalent to
independently maximizing each centroid's similarity to its own candidate. Since
all weights are positive, changing those weights cannot change those separate
argmax choices. This is a mathematical sufficient condition, not an empirical
finding that the current embeddings satisfy it.

The new `tpc_centroid` control implements the independent own-centroid choice
using **exactly the same candidates**, cluster ordering, stable typicality
ranking, and small-cluster random fallback as CCFL. Candidate count is inherited
from the full `tpcrp_ccfl` configuration. It neither uses labels nor adds a new
hyperparameter search. Synthetic tests establish both a separating case where
it agrees with CCFL and a coupled case where their selections differ; those
tests do not establish equivalence on CIFAR-10.

Interpretation requires care:

- Identical selections imply identical subsequent evaluator inputs under the
  shared training seed. Equal accuracy alone does not establish equal selection.
- Zero weighting effect does not by itself prove decomposition.
- If the centroid control matches CCFL, report the simpler mechanistic
  explanation rather than crediting a demonstrated global-coverage mechanism.
- CCFL currently targets only newly chosen cluster centroids. It does not include
  the previously labeled facilities or all covered centroids in F. Later-round
  results must not be described as optimization of residual coverage over the
  complete pool. Such a variant would require a separately specified method.

The historical `ccfl_candidate_only` ablation merely disables refinement and
retains the same first typical candidate. Under the shared policies it acts as
an implementation invariant against TPCRP, rather than an additional independent
scientific baseline. It is not included in the new experiment grid.

## 5. Bounded study definition

| Item | Frozen choice |
|---|---|
| Primary configuration | [study_fresh_simclr.yaml](../../configs/study_fresh_simclr.yaml) |
| Secondary configuration | [study_fresh_dinov2.yaml](../../configs/study_fresh_dinov2.yaml) |
| Dataset and splits | Existing CIFAR-10 training pool and test split |
| Framework | Frozen embeddings plus the existing fixed-duration linear-head evaluator |
| Acquisition schedule | Five queries of ten points: cumulative budgets 10, 20, 30, 40, 50 |
| Replicate seeds | Every integer from 52 through 71 inclusive; twenty paired replicates |
| Methods | `random`, `tpcrp`, `kcenter`, `probcover`, `tpcrp_ccfl`, `ccfl_unweighted`, `tpc_centroid` |
| Representations | Existing separately pinned SimCLR and DINOv2 checkpoints |
| Planned grid | 140 method/seed trajectories per representation; 280 total |
| Planned round outcomes | Five per trajectory; 1,400 total, not 1,400 independent replicates |

The parsed configurations define checkpoint digests, preprocessing, optimizer,
training duration, regularization, selection settings, and result destinations.
They are part of the freeze. The twenty-seed budget is a pragmatic fixed compute
allocation, **not a demonstrated power calculation** or guarantee of detecting
a particular improvement. Do not add seeds, remove seeds, stop early, or alter
settings in response to statistical significance or the observed effect.

The same replicate and round use paired clustering and training seeds across
methods. TPCRP, CCFL, its weighting ablation, and the centroid control also use
the shared TypiClust-family selector stream. Other selectors retain their
separately scoped randomness. Each method follows its own nested selected set;
paired seeds do not make those sets identical. The fixed encoder is not
retrained for each replicate.

### 5.1 Primary endpoint

The **single primary endpoint** is the SimCLR budget-10 mean paired accuracy
difference `tpcrp_ccfl - tpcrp`, expressed in percentage points. Here `tpcrp`
means the local historical implementation, not the centroid control and not a
certified bit-for-bit port of the original authors' code.

For each seed r, compute:

```text
d_r = 100 * (test_accuracy_CCFL,r - test_accuracy_TPCRP,r)
primary estimate = mean(d_r) across all twenty seeds 52-71
```

Report both method means, the full per-seed differences, mean and median
difference, wins/ties/losses, and a 95% paired percentile-bootstrap interval.
Use the existing analysis constants: 10,000 resamples of complete seed pairs,
bootstrap seed 20260201. A seed pair is the resampling unit. Test images, rounds,
and methods are not extra independent replicates. Report the interval even when
it crosses zero; no positive-effect threshold determines whether results exist.

### 5.2 Secondary and descriptive endpoints

- The same budget-10 contrast under DINOv2 is a **secondary representation
  replication**, reported separately from SimCLR.
- At budget 10 in each representation, `tpcrp_ccfl - tpc_centroid` is the
  mechanism contrast and `tpcrp_ccfl - ccfl_unweighted` is the weighting contrast.
- Report the complete five-budget learning curves for every method, including
  random, k-center, and ProbCover. Do not select the best-looking budget after
  inspection or promote it to the primary endpoint.
- Report existing label-free nearest-selected-distance diagnostics, selected
  typicality and pairwise similarity, alongside selection runtime. State the
  timing boundary and hardware; representation extraction and classifier fit
  costs are distinct from query selection cost.
- Inspect exact selected-index agreement between CCFL and the centroid control.
  A later diagnostic analysis may reconstruct centroid-to-facility assignments,
  changed picks, and post-selection class coverage from saved artifacts. These
  diagnostics must not feed labels or test performance back into acquisition.

Secondary intervals are pointwise, descriptive uncertainty summaries; they are
not simultaneous confidence bounds. The existing statistics command adjusts
its configured across-budget tests with Holm's procedure. That output does not
automatically control a larger family across representations and mechanism
contrasts. Do not make multiplicity-adjusted discovery claims for those further
contrasts without a separately specified combined analysis. Primary and
secondary status comes from this plan, not from which results are significant.

### 5.3 Estimand and limits of uncertainty

The target is variation over the configured algorithm seed procedure,
**conditional on the fixed CIFAR-10 split, representation checkpoint,
preprocessing, evaluator, and acquisition settings**. Seeds vary a bundle of
clustering, selection and classifier randomness; this study does not separately
estimate each component's variance.

The interval excludes uncertainty from new datasets, new test samples,
independent representation-training runs, annotation noise, and deployment
shift. Reusing CIFAR-10 with a different encoder is not independent-dataset
replication. Fixed-head evaluation is not full-network finetuning, FlexMatch,
or another modern semi-supervised reproduction. Neither representation's
results should be pooled into an overall sample of forty independent seeds.

## 6. Execution, completeness, and reporting rules

1. Verify that seeds 52-71 have not already informed any decisions. Record any
   newly discovered exposure; amend and re-freeze the cohort before collecting
   outcomes if the proposed cohort is no longer fresh.
2. Freeze this plan, both configurations, code and analysis rules in a recorded
   clean Git revision. Run validation and dry-run enumeration before execution;
   dry runs must not perform model inference or classifier training.
3. Verify checkpoint digests and dataset/preprocessing provenance. Record the
   environment and configuration for every trajectory. A dirty or mixed-code
   study must not be silently represented as one frozen revision.
4. Execute the complete predetermined grid. Test evaluation happens once after
   the fixed training duration at each round. Test scores must not choose
   epochs, checkpoints, hyperparameters, or future acquisition rules.
5. Preserve immutable canonical JSON. Resume an interrupted computation only
   under the same frozen conditions. Record failures and retry reasons; never
   replace a poor result with a more favourable run.
6. Require all twenty paired seeds at every planned budget for a complete
   comparison. Surface missing trajectories and failures explicitly. If a full
   cohort cannot be completed, report the study as incomplete; do not silently
   analyse only surviving seeds as the planned confirmation.
7. Publish the complete grid, per-seed outcomes, intervals, negative results,
   environment limitations and deviations. Keep historical and fresh cohorts
   separate. Integrity readiness and scientific support are separate decisions.

If a code defect or unavoidable environment change requires altered conditions,
record an amendment, keep the affected artifacts, and distinguish the amended
study from the original freeze. Fresh seeds alone do not validate an incorrect
baseline or a biased evaluator.

## 7. Baseline fidelity: known differences and planned controls

The [original paper](https://proceedings.mlr.press/v162/hacohen22a/hacohen22a.pdf)
defines typicality using Euclidean nearest-neighbour distance. The
[authors' implementation](https://github.com/avihu111/TypiClust/blob/main/deep-al/pycls/al/typiclust.py)
uses FAISS `IndexFlatL2`, whose returned distances are squared Euclidean, as
confirmed by [FAISS documentation](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances).
Monotonicity preserves individual neighbour rankings but does not generally
preserve rankings of the mean across neighbours.

| Detail | Current local TPCRP | Authors' inspected implementation |
|---|---|---|
| Density distance | Mean Euclidean distance | Mean FAISS squared-L2 distance |
| Neighbour count | Up to k non-self neighbours | `min(k, cluster_size // 2)` |
| Previously labeled examples in density | Included in cluster-density calculation | Excluded before density calculation |
| Small clusters | Random fallback when size is below five | Clusters of size at most five removed from ordered candidates |
| Large-K MiniBatchKMeans batch size | 1,024 | 5,000 |

Several differences matter mainly in later rounds or small clusters; the
distance aggregation can affect even the initial query. The current study
preserves the historical local baseline and compares CCFL against it honestly.
It must not silently change baseline behaviour while retaining historical method
names or claim exact authors-code fidelity.

An **official-code fidelity comparison is planned and unimplemented**. It must
pin a source revision, document paper-equation versus code behaviour, test
fixed fixtures and evaluate both without choosing the favourable variant using
test outcomes. K-center initialization and the finite ProbCover radius search
are also implementation choices to disclose. ProbCover uses label-free
K-Means pseudo-label purity and the known class count; it must not use true
class labels or downstream test accuracy to choose its radius.

## 8. Follow-up studies: planned and unimplemented

The following work is outside the bounded twenty-seed study and requires its
own frozen question, comparison, budget and reporting rules:

1. **Official-code TypiClust fidelity:** the comparison described above.
2. **MaxHerding:** implement or pin a faithful comparator, check numerical
   fixtures, and measure full-pool coverage quality, runtime and peak memory.
   Account for candidate pruning and centroid approximation when comparing it
   with CCFL; do not grant one method additional oracle information.
3. **CIFAR-100:** add actual second-dataset support and define annotation budgets
   relative to class count. A new dataset is needed to investigate transfer of
   the selection effect beyond the repeatedly inspected CIFAR-10 benchmark.
4. **1-NN evaluation:** add a separate deterministic evaluator to test whether
   conclusions depend on linear-head optimization and dropout. Compare under
   the same selections and clearly distinguish evaluation frameworks.
5. **Residual coverage and controlled imbalance:** investigate whether including
   previous labeled facilities and all pool targets changes behaviour. Preserve
   current CCFL under its existing definition; use separately named variants.

These follow-ups are motivated by scientific questions, not conditional on
obtaining a positive or significant result in the present study. Do not report
them as completed comparisons, implemented capabilities, or evidence of broad
competitiveness.

## 9. ClearML: passive viewing infrastructure

The authoritative record remains the canonical run JSON, configuration,
checkpoint provenance and local Git freeze. The optional
[ClearML exporter](../../scripts/export_clearml.py) consumes completed artifacts
after execution. It must not participate in acquisition, training,
checkpoint selection, stopping or statistical analysis.

ClearML's documented [offline mode](https://clear.ml/docs/latest/docs/guides/set_offline/)
stores captured task data locally and can be imported into a server later. An
offline export is a local viewing package, not proof that a hosted dashboard
exists. Any later upload is a distinct external action. Merely adding experiment
tracking does not establish scientific validity, novelty or reproduction of the
original paper.

The export should retain exact artifact bytes and their hashes, source
configuration, provenance, complete/missing-grid information, metrics,
diagnostics and timings. It must preserve the distinction between historical
descriptive evidence and the fresh planned study. A dashboard may make the
evidence easier to inspect; it must not become a second editable source of
scientific truth.
