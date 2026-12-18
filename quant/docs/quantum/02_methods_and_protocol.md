# Phase 2-7: methods, validation and the experiment protocol

Status of each model in the spec:

| Model | Status | Module |
|---|---|---|
| A. VQC (binary, angle encoding, RX/RY/RZ + CNOT layers, sigmoid head, BCE + L2) | implemented, tested | `quantum/vqc.py`, `quantum/circuits.py` |
| B. Quantum kernel SVM (fidelity kernel, ZZ / ring / angle maps) vs RBF and polynomial | implemented, tested | `quantum/quantum_kernel.py`, `evaluation.SVMCal` |
| C. QNN (three classes from Born probabilities, parameter shift, clipping, early stop) | implemented, tested | `quantum/vqc.py` |
| D. QAOA / QUBO strategy selection | not yet (next) | |
| E. Hawkes process | least-squares + l1 version exists (`lob_hawkes.py`); maximum likelihood not yet | |
| Ensemble, Platt / isotonic for three classes | Platt for binary models done; ensemble not yet | |
| GRU / LSTM baselines | not run: PyTorch is not installed and has no wheel for the Mac's Python 3.14 yet | |
| Paper adapter, dashboard section | not yet; only after the research tests (spec phase 9) | |

## Simulator

Exact batched statevectors (`quantum/simulator.py`): a batch of B states on
n qubits is a complex array (B, 2, ..., 2). Gates are tensor contractions
on one axis (rotations, with one angle per sample for data encoding) or an
axis flip under a control (CNOT). Checked against dense Kronecker-product
unitaries to 1e-12, and the norm stays within 1e-12 after 50 random layers.
Memory is B x 2^n complex numbers: 8 qubits x 10,000 samples is 41 MB.
Finite shots are simulated separately (`sample_shots`) to study shot noise.

## Model A: VQC

- Input: the n first principal components of the standardized features
  (fitted on training rows only), squashed by arctan into (-pi/2, pi/2).
- Encoding: |psi(x)> = prod_i RY(x_i)|0>, optionally repeated before every
  layer (re-uploading).
- Layers: U_l = E . prod_i RZ RY RX(theta_l,i); E = CNOT ring, line, all
  pairs, or none.
- Output: z_i = <Z_i>; P(up) = sigmoid(w0 + sum w_i z_i).
- Loss: binary cross-entropy + lambda ||w||^2.
- Gradients: exact for w; parameter shift for theta,
  dz/dtheta_k = [z(theta_k + pi/2) - z(theta_k - pi/2)] / 2.
  The test suite checks it against finite differences.
- Optimizer: Adam, mini-batches, global-norm clipping, early stopping on the
  validation rows. Initial angles are small (N(0, 0.1)), so the circuit
  starts near the identity, away from a plateau.
- Failure modes: barren plateaus (variance of gradients falls with qubits
  and depth; measured in every report), local minima, shot noise.

## Model B: quantum kernel SVM

- K(x, x') = |<phi(x)|phi(x')>|^2, computed exactly from statevectors.
- Maps: `zz` (Havlicek et al. 2019: H, RZ(2 s x_i), CNOT-RZ(2 s^2 (pi - x_i)
  (pi - x_j))-CNOT on all pairs, repeated twice); `iqp_ring` (nearest
  neighbours only); `angle` (product state).
- The `angle` kernel equals prod_i cos^2(s (x_i - x_j) / 2): a classical
  kernel. It is reported as a **control**, never as a quantum result.
- The SVM is a soft-margin SVC on the precomputed Gram matrix. Its scores
  become probabilities through a multinomial logistic map fitted on the
  later validation rows. The classical RBF and polynomial SVMs get exactly
  the same treatment (`evaluation.SVMCal`).
- Diagnostics per fit: mean and variance of off-diagonal entries
  (concentration), smallest eigenvalue (PSD), condition number.
- Failure modes: concentration at large bandwidth (Gram matrix tends to the
  identity: memorization), O(N^2) memory and time in the number of rows.

## Model C: QNN

- p(y | x, theta) = Tr[Pi_y U(theta, x) rho0 U^dagger] with projectors on
  the first two qubits: |00> UP, |01> DOWN, |1*> NEUTRAL. No classical head.
- Loss: cross-entropy. Gradients: parameter shift on the Born probabilities
  (they are expectations of projectors).
- Re-uploading is needed for a "neutral band" (see the literature review).

## Data and labels (`quantum/features.py`)

One row per 15-minute boundary t, from Coinbase BTC-USD 1-minute candles.
- R_{t,15} = ln(P_{t+15} / P_t), with P_t the close of minute [t-1m, t).
- y = UP if R > tau, DOWN if R < -tau, else NEUTRAL, with tau = round-trip
  cost + minimum edge.
- Features use only minutes closed by t (a test changes later prices and
  checks that the row's features do not move):
  - log returns over 1, 5, 15 and 60 minutes;
  - realized volatility over 15 and 60 minutes;
  - EMA deviation (10, 30) and VWAP deviation (60);
  - a candle volume-delta proxy, volume z-score, 15-minute range;
  - time of day.
- Not available from candles, and not fabricated: order-book depth and
  imbalance, aggressor volume, funding, open interest, liquidations,
  cross-exchange basis. The bot records some of these live; a later
  dataset built from those recordings can add them.

## Validation (`quantum/evaluation.py`)

- Chronological only. The last 20 % of rows is an untouched holdout,
  scored once. The first 80 % is split into 4 expanding walk-forward folds.
  Each fold has a validation slice (the last 20 % of its training span)
  for early stopping, calibration, model choice and the trading threshold.
  Every boundary has an embargo of one row. Rows are 15 minutes apart, so
  15-minute labels do not overlap.
- Equal tuning budget: every model, quantum or classical, picks from 2-4
  candidates by validation log loss.
- Trading rule (simulated spot, 15-minute hold):
  - E[R | x] = sum_k P(k | x) m_k, with m_k the mean return of class k in
    the training rows.
  - Go long if E[R] - C > thr, short if -E[R] - C > thr, else no trade.
  - Net return = side x R - C.
  - thr is chosen on validation from {0, 1, 2, 5, 10} bps.
  - C is the round-trip cost (`--cost-bps`, default 10).
- Metrics:
  - accuracy, macro F1, MCC, multi-class Brier, log loss;
  - trades, hit rate, net bps per trade, EV per trade, profit factor;
  - Sharpe (sqrt(35,040) x mean / sd of per-row net returns);
  - maximum drawdown;
  - a circular block-bootstrap 95 % CI (blocks of 4 h);
  - results by volatility tercile and by market direction;
  - fit and predict time, and peak memory.
- Quantum vs classical, on the same rows: block-bootstrap CI of the mean
  log-loss difference and of the net-return difference. Each comparison is
  classed as:
  - A: quantum better in the CI and in most folds;
  - B: no worse and faster;
  - C: classical better;
  - D: inconclusive.

## Controls (run before trusting real-data results)

- Positive control (`--synthetic signal`): a planted 15-minute
  mean-reversion and a nonlinear volume term. The pipeline must find it.
  Result: logistic regression +11.6 bps per trade after a 10 bps cost.
- Negative control (`--synthetic random`): a random walk. Nothing should
  show a reliable edge.
- Fairness check: with untuned LightGBM and XGBoost (log loss 1.22, worse
  than chance at 1.10) the QNN "won" (class A). After equal tuning it lost
  (class C). That is the failure Bowles et al. describe, reproduced here.
- Multiple comparisons: without correction, the classical control kernel
  (`qsvm_angle`) came out "A" on the random walk, a false positive among 8
  comparisons. CIs are now Bonferroni-adjusted (99.4 % for 8), and the
  random walk gives no A.

Control results (25 synthetic days, 2,298 rows, 10 bps cost, 8 epochs):

| | positive control (signal) | negative control (random walk) |
|---|---|---|
| best walk-forward model | logistic (all features) +16.5 bps/trade | models mostly stay flat (0-40 trades) |
| VQC vs MLP / logistic | D, D | D, D |
| QSVM (ZZ) vs RBF / poly SVM | D, D | D, D |
| QNN vs XGBoost / LightGBM (PCA) / LightGBM (all) | C, D, C | C, C, D |
| holdout | every model profitable (signal is real) | a handful of trades: noise |

Synthetic data says nothing about BTC. It only shows the pipeline finds a
real signal, does not invent one, and does not reward a quantum label.

## Three-week protocol (adapted to this project)

- Days 1-2 (done): system inspection, dataset, features, labels, leakage
  tests.
- Days 3-6 (done in code): classical benchmarks, VQC, quantum kernels, QNN.
- Day 7: first real-data run on the user's Mac (120 days of candles).
  Freeze configuration 1: report fingerprint plus config.
- Days 8-9: QUBO / QAOA for strategy selection, compared with exhaustive
  search, simulated annealing and greedy; Hawkes by maximum likelihood on
  the bot's recordings.
- Days 10-11: three-class calibration (Platt, isotonic); stacked ensemble
  on out-of-fold predictions only.
- Days 12-14: feature ablation, bandwidth and depth sensitivity, shot
  noise, results by regime.
- Day 15: freeze the selected models.
- Days 16-20: forward paper evaluation. Separate append-only prediction
  ledger, never fed back into training.
- Day 21: report. With about 96 rows a day, 5 days give about 480
  predictions, too few to separate a 1-2 bps edge from zero. The forward
  phase continues until the bootstrap CI is narrow enough, without claiming
  significance before then.
