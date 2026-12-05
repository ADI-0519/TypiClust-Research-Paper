# Local8: efficient conditional facility-location acquisition

Local8 approximates conditional facility-location gains by integrating nearby
feature clusters exactly and sampling the remaining contribution. This release
contains the numerical method, small data-free tests, measured results and a
hash-preserved experimental evidence archive.

In the final bounded evaluation, the fixed **512-target preset** used approximately
**75% fewer RBF evaluations** and achieved **1.89–2.00× faster CPU queries** than
same-bank full-target cached-lazy greedy. Mean shortfall in the coverage added by
a ten-choice batch was **0.81–1.10%**, across fresh CIFAR-100/DINOv2 and
CIFAR-10/SimCLR pools. These are computational-fidelity measurements, distinct
from classifier accuracy.

## Run the lightweight checks

From the repository root, install the verified runtime dependencies in an
appropriate Python environment, then run:

```sh
python -m pip install -r research/local8/requirements.txt
python -m pytest research/local8 --import-mode=importlib
python research/local8/verify_release.py
python research/local8/verify_m512_release.py
```

The six focused tests use small generated populations and require no dataset,
feature cache, checkpoint, GPU or network download. They check fixed-state
unbiasedness and variance, census agreement, sparse-block calculations, exact
integration of the candidate's own stratum, own-prefix coverage updates, ties
and input immutability.

The release verifier checks packaged hashes and recomputes the four engineering
decisions from saved experimental records. It does not regenerate embeddings,
rerun acquisition or repeat the original numerical audits. The archived audit
checkers and receipts document those earlier independent recomputations.
The separate m512 verifier checks the downstream addendum's packaged evidence and
recorded decisions; its scope likewise excludes a new numerical geometry replay.

## Method

Let the target pool contain unit-normalized feature rows $x_1,\ldots,x_N$, with
a supplied candidate bank and a partition into nonempty strata
$G_1,\ldots,G_J$. For a candidate $c$ and current selected set $L$, define

$$
K(i,c)=\exp(-\lVert x_i-x_c\rVert^2),\qquad
q_i(L)=\max_{s\in L}K(i,s),\qquad
f_i(c;L)=[K(i,c)-q_i(L)]_+.
$$

An empty prior has $q_i=0$. The full-population conditional marginal is
$\Delta_c=N^{-1}\sum_i f_i(c;L)$.

For each candidate, Local8 chooses **eight whole certainty strata**: its assigned
feature cluster and seven other clusters ranked by
$\exp(-2+2x_c^\top\mu_j)$, where $\mu_j$ is the actual, unnormalized member
mean. Computed ties use group ID. This affinity ranks neighborhoods; it is not a
certified support boundary or an RBF evaluated at a normalized prototype.

Write $B_c$ for those eight stratum indices. Within each stratum, draw
$m_j$ rows uniformly without replacement, independently across strata, with
$n_j=|G_j|$. The gain estimate is

$$
\widehat\Delta_c=
\frac1N\sum_{j\in B_c}\sum_{i\in G_j}f_i(c;L)
+\sum_{j\notin B_c}\frac{n_j}{Nm_j}\sum_{i\in S_j}f_i(c;L).
$$

Thus the candidate's own cluster, including self coverage, is integrated in
full. All eligible supplied-bank candidates remain available. The target remains
the original full-population marginal.

For fixed $c,L$, partition and neighborhoods independent of the probability
sample, this estimator is unbiased in real arithmetic. If $S_{cj}^2$ is the
finite-population variance of $f_i(c;L)$ in stratum $j$, then

$$
\operatorname{Var}(\widehat\Delta_c)=
\sum_{j\notin B_c}
\left(\frac{n_j}{N}\right)^2
\left(1-\frac{m_j}{n_j}\right)\frac{S_{cj}^2}{m_j}.
$$

At the **same sampling quotas**, exact integration removes nonnegative variance
terms from the ordinary stratified estimator. Singleton and census-sampled
strata contribute zero. This applies standard sampling theory. It does not prove
lower candidate-contrast variance, superiority to a control with more sampled
targets, unbiasedness conditional on an adaptively selected prefix, or exact
greedy decisions. Reusing the sample through a batch makes the sequential method
a corrected-gain heuristic; a standard submodular greedy guarantee does not
automatically transfer. See the [method derivation](./reports/method-notes.txt).

The [sparse implementation](./methods.py) batches candidate-by-cluster kernels
and stores their row indices, column indices and values. It recomputes exact
local contributions against each method's own current coverage vector and masks
the corresponding sampled contributions. For a batch of size $b$, actual
charged RBF entries are

$$
N|L|+P+|C|m+bN,\qquad
P=\sum_c\sum_{j\in B_c}n_j.
$$

Here $|C|$ is the eligible bank size and $m=\sum_jm_j$. Sample/local overlaps
are charged again when recomputed; all own-selection coverage updates are paid.
Prototype ranking adds $|C|J$ feature dot products, and constructing member
means reads $Nd$ coordinates. The reported work proxy adds $|C|J+N$ to the
kernel count; it is an accounting proxy, not a measured FLOP count. The production
method does not construct the full candidate-by-population audit matrix.

## Evaluation and results

Each final feature package used **three fresh 5,000-row pool draws**, 100 supplied
feature clusters and at most 500 typicality candidates. Two prior sizes (10 and
50), three target draws and three methods produced 54 saved ten-choice batches
per package, including 18 Local8 batches. Within a draw, the target stream was
shared across methods. Pool draws can overlap; repeated target draws are not
independent datasets. CIFAR-10 SimCLR uses existing embeddings learned from the
training inputs without labels and is a transductive setting.

Controls were ordinary and exact-self-corrected mass-stratified sampling, each
allocated at least Local8's declared feature-pair work proxy. Full-target dense
and cached-lazy greedy references used the same bank, priors, kernel engine and
tie rules. No labels, official-test arrays, encoder inference or classifier
training were used in these acquisition studies.

| Final preset, 512 sampled targets | Mean added-coverage shortfall | Maximum shortfall | Best matched-control mean shortfall | Full-reference kernel work | Speedup vs cached-lazy greedy |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIFAR-10 / SimCLR | 1.10% | 3.79% | 4.26% | 25.25% | 2.00× |
| CIFAR-100 / DINOv2 | 0.81% | 3.54% | 5.92% | 25.39% | 1.89× |

Shortfall is `(reference new-batch increment − method new-batch increment) /
reference new-batch increment`, retaining negative values. It is a comparison
with a greedy reference, not with a global optimum, and it is not a loss in the
whole objective or in classifier accuracy. Tables report descriptive means;
there is no confidence-bound or population-wide error guarantee.

Both final packages passed the same four prospectively fixed engineering rules:

1. Mean first-step gain-contrast MSE at most 80% of the best control's mean MSE.
2. Mean new-batch shortfall at most 5%, and maximum shortfall at most 10%.
3. At least 20% relative **and** 0.5 percentage-point mean deficit reduction
   against the best aggregate coverage control, whose mean deficit is positive.
4. Mean kernel work and declared work proxy at most 50% of full-reference work,
   with mean query time below both dense and cached-lazy full-target references.

These are engineering acceptance rules rather than hypothesis tests. Local8's
first-step contrast-MSE reductions were 69.07% and 91.94%, and mean coverage-deficit
reductions were 74.24% and 86.30%, for CIFAR-10 and CIFAR-100 respectively. The
cost-matched samplers were faster in wall time but had worse fidelity: Local8
offers a measured quality/resource tradeoff rather than the fastest selector.

The earlier 256-target CIFAR-10 portability check **failed** its maximum-shortfall
rule: 13.36%, above the 10% cap. Its failure is preserved. One subsequent preset
was fixed before generating new inputs: retain Local8, eight strata, controls
and gates, and increase the probability sample to 512 targets. Fresh pools in
both feature packages then passed. Because pool geometry also changed, these
studies do not isolate the causal effect of doubling the sample. The
[results CSV](./reports/research-results.csv) retains all five main acquisition
cohorts, including the failure; the [figure](./reports/research-results.png) and
[scientific report](./reports/method-and-results.txt) provide the comparison and
verification limits.

Timing starts with supplied normalized features, bank, partition and prior.
Sampling, input validation, local-neighborhood construction, kernels, copies and
own-prefix updates count. Embedding extraction and bank construction are outside
this conditional-query scope. Timings used eight CPU threads and bounded workers.
Final-preset method order was fixed, and hardware caches were not flushed;
"cold" means rebuilding query state. These small-pool measurements do not
establish end-to-end training speedup, GPU speedup or superiority to optimized
external selection libraries.

## Final-preset downstream validation — 5 December 2026

The final **512-target preset** was evaluated with a fixed 1-nearest-neighbor
classifier using its already sealed acquisition batches. The
[protocol](./m512/PROTOCOL.txt), [input plan](./m512/plan.json), worker and auditor
were committed in
[`c7fb12d`](https://github.com/ADI-0519/TypiClust-Research-Paper/commit/c7fb12df84de365ad2f0814609424ef8739bf99f)
and pushed **before the downstream outcomes were generated**. No acquisition
method, sampling budget or acceptance margin was changed in this follow-up.

For CIFAR-10/SimCLR, the pool seeds were 122–124; for CIFAR-100/DINOv2, 125–127.
Each pool had 2,000 training-development queries disjoint from its 5,000-row
acquisition pool. Common priors of 10 or 50 labels plus each method's ten choices
gave total label budgets of 20 or 60. Three target draws were nested within each
pool and prior. The comparison included Local8, full-target greedy, and the
strongest aggregate **coverage** control fixed by the earlier label-free study:
raw mass-stratified sampling for CIFAR-10 and exact-self-corrected sampling for
CIFAR-100. Controls were selected without downstream accuracy outcomes.

Float64 row-normalized squared Euclidean distance defined the classifier;
computed exact ties used the smallest global reference ID. All **84 nearest-ID
vectors (168,000 scheduled predictions)** were saved and hashed before decoding
any training-label file. An independent auditor, without importing the replay
worker, recomputed every nearest ID before its own label decoding and reproduced
the paired contingency counts, decisions and pool summaries. It also verified
the 134 original artifacts of the two source acquisition cohorts before and
after the audit.

| Feature package | Total labels | Mean accuracy deficit vs full greedy (pp) | Worst saved Local8 deficit (pp) |
| --- | ---: | ---: | ---: |
| CIFAR-10 / SimCLR | 20 | +0.272 | 1.90 |
| CIFAR-10 / SimCLR | 60 | +0.083 | 0.60 |
| CIFAR-100 / DINOv2 | 20 | −0.161 | 0.40 |
| CIFAR-100 / DINOv2 | 60 | −0.061 | 0.60 |

Deficit means `full-greedy accuracy − Local8 accuracy`; negative values are
retained. Each mean averages the nine saved Local8 batches in that feature
package and label-budget setting. **All four descriptive preservation screens
passed** the unchanged margins: mean deficit at most **1 percentage point** and
worst saved deficit at most **3 points**. The nine batches share three pool draws
and their development queries; they are not nine independent datasets.

These results support descriptive preservation of this fixed evaluator's
performance in the measured development setting. They do not establish a general
accuracy improvement, formal statistical noninferiority, or performance on an
untouched official test set. No encoder inference, classifier training or new
acquisition was performed. This addendum closes the final-preset downstream
evaluation gap while preserving the earlier m256 studies and their outcomes.

The [downstream report](./reports/m512-downstream-results.txt),
[accuracy summary](./reports/m512-accuracy-summary.csv),
[pool-level results](./reports/m512-pool-results.csv) and
[figure](./reports/m512-downstream-results.png) retain the quantitative details.
The [addendum manifest](./m512-evidence-manifest.json) binds the public files and
[downstream evidence archive](./evidence/m512-downstream.zip).

### Numerical replay with the identified inputs

The [replay worker](./downstream.py) and
[independent numerical auditor](./audit_downstream.py) accept an explicit input
plan. Full replay requires both original training-feature caches, training-label
files and sealed selection artifacts matching their declared hashes. The
published plan preserves historical input paths: make a separate rebound copy
for your local inputs and use a new output directory, leaving the recorded plan
and results unchanged. For example:

```sh
python research/local8/downstream.py --plan /path/to/rebound-plan.json --output /path/to/new-run
python research/local8/audit_downstream.py --plan /path/to/rebound-plan.json --run /path/to/new-run
```

The worker refuses to replace an existing replay; the auditor writes an exclusive
receipt and does not modify production files. Keep any redirected audit console
log outside the production run directory. The data-free tests and offline
addendum verification do not require these larger inputs:

```sh
python -m pytest research/local8 --import-mode=importlib
python research/local8/verify_m512_release.py
```

## Evidence and reproducibility

| Release item | Purpose |
| --- | --- |
| [methods.py](./methods.py) | Byte-preserved final Local8 numerical core. |
| [test_methods.py](./test_methods.py) | Six focused tests using generated populations. |
| [reference_methods.py](./reference_methods.py) | Frozen full-target kernel and reference-greedy engine. |
| [sampling_methods.py](./sampling_methods.py) | Frozen ordinary and exact-self-corrected sampling controls. |
| [requirements.txt](./requirements.txt) | Verified runtime dependency versions. |
| [verify_release.py](./verify_release.py) | Packaged hash checks and saved-record gate verification. |
| [downstream.py](./downstream.py) | Fixed m512 training-development replay with a predecode nearest-ID seal. |
| [audit_downstream.py](./audit_downstream.py) | Independent full-matrix numerical replay and count/decision checks. |
| [verify_m512_release.py](./verify_m512_release.py) | Offline integrity and saved-decision checks for the m512 addendum. |
| [reports/](./reports/) | Method derivation, scientific report, numeric results and figure. |
| [release-manifest.json](./release-manifest.json) | Release hashes and evidence bindings. |
| [raw-evidence.zip](./evidence/raw-evidence.zip) | Hash-preserved original sources, plans, prepared banks, saved records and audit receipts. |
| [m512-evidence-manifest.json](./m512-evidence-manifest.json) | m512 downstream addendum hashes and evidence bindings. |
| [m512-downstream.zip](./evidence/m512-downstream.zip) | Frozen final-preset replay, sealed vectors and independent audit receipt. |

The archive retains the historical layout for seven final evidence panels:
five acquisition cohorts, a stronger-control timing panel and a separate
nearest-neighbor replay. Frozen original numerical checkers are included.
Archived workers retain historical absolute paths and process-ownership
contracts; they are evidence of the original runs, not portable CLI entry points.
Replaying them requires explicit path rebinding and the original external inputs.

Large feature caches and encoder checkpoints are **not bundled**. Numerical
acquisition/nearest-neighbor replay requires the appropriate original feature
cache; regenerating embeddings also requires the encoder and checkpoint.
The lightweight tests and release verification run without those data. Packaged
hash verification does not itself repeat the numerical audits or establish
statistical generalization.

A separate frozen replay evaluated the **256-target CIFAR-100** selections using
1-nearest-neighbor classification on training development rows, without official
test inputs. That historical result remains specific to m256. The independently
audited **m512** development replay above supplies the corresponding evidence for
the final preset in both feature packages; these are separate studies, not a
transfer of the m256 classifier result to a different configuration.

The project also contains an earlier TypiClust reproduction and facility-location
refinement study: seven methods, 20 paired seeds and two frozen representations,
giving **280 CIFAR-10 trajectories**. At ten labels, refinement improved accuracy
over the **local TPCRP baseline** by **3.49 percentage points with SimCLR**
(paired-bootstrap 95% CI: 1.84–5.11) and **3.42 points with DINOv2**. This is a
separate classifier experiment; strong centroid controls limit claims of
superiority over strong alternatives. Its original evidence is retained under
the `original_cv/` prefix in the [evidence archive](./evidence/raw-evidence.zip).

## Prior work and contribution boundary

The project contribution is this conditional-gain adaptation, fixed-state
analysis, sparse implementation, failure analysis and controlled empirical
tradeoff. Stratification, certainty strata, control variates and near/far
integration are established techniques. No first-use claim, new general variance
theorem, SOTA label-efficiency claim or superiority to external optimized
algorithms is established here.

- [TypiClust — Hacohen et al., ICML 2022](https://proceedings.mlr.press/v162/hacohen22a.html):
  the low-budget active-learning method motivating the original reproduction.
- [OneBatchPAM — de Mathelin et al., AAAI 2025](https://arxiv.org/html/2501.19285v1):
  shared sampled reference targets, including a diagonal-debiasing variant to
  address preference toward sampled rows. The sampling artifact is prior art.
- [BanditPAM++ — Tiwari et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/e885e5bc6e13b9dd8f80bc5482b1fa2f-Abstract-Conference.html):
  sampled medoid decisions and information reuse within and across iterations.
- [MultGreed — Wei, Iyer and Bilmes, ICML 2014](https://proceedings.mlr.press/v32/wei14.html):
  inexpensive staged surrogates for submodular maximization.
- [Quiroz et al., JASA 2019](https://doi.org/10.1080/01621459.2018.1448827):
  difference/control estimators using data-cluster approximations and sampled
  residuals in a different inference task.
- [Stochastic Barnes–Hut — Madan et al., SIGGRAPH 2025](https://arxiv.org/abs/2506.02219):
  unbiased control-variate kernel summation; its GPU results do not transfer to
  the CPU measurements reported here.
- [Holmes, Gray and Isbell, CSDA 2010](https://doi.org/10.1016/j.csda.2010.01.011):
  geometric decomposition and Monte Carlo for kernel conditional density
  estimation, a related fast-summation setting.
