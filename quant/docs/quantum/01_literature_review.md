# Phase 1: literature review (verified sources only)

Each entry was checked against its arXiv record or publisher page (December
2026). "Peer-reviewed" means a journal version was found; otherwise it is a
preprint. Where the spec asked for a lab or university and no relevant,
verifiable paper was found, that is stated rather than filled in.

## Summary for this project

1. No verified peer-reviewed study shows a quantum model beating
   well-tuned classical models at short-horizon cryptocurrency direction
   prediction. The careful benchmarks find the opposite.
2. All the quantum models proposed here run in classical simulation at 4-8
   qubits. At that size they are classical models with a particular
   function class; any edge they show would be an edge of that function
   class, not of quantum hardware.
3. Known failure modes apply directly: barren plateaus (variational
   circuits), exponential kernel concentration (quantum kernels), and
   finite-shot noise on hardware.
4. So the experiment is designed to detect a gain if there is one, with
   classical baselines tuned as carefully as the quantum models.

## Benchmarks and critical assessments

**Bowles, Ahmed & Schuld (2024).** "Better than classical? The subtle art of
benchmarking quantum machine learning models." Xanadu. arXiv:2403.07059
(preprint). https://arxiv.org/abs/2403.07059
- Method: 12 popular QML models vs out-of-the-box classical models (SVM,
  MLP) on 6 binary tasks (160 datasets), with a PennyLane package.
- Findings: classical baselines systematically better; removing entanglement
  often made no difference or helped. About 40 % of surveyed arXiv papers
  claimed quantum outperformance.
- Use here: the reason every model gets the same tuning budget, and why the
  report includes a no-entanglement option.

**Jones et al. (2024).** "Benchmarking Quantum Models for Time-series
Forecasting." arXiv:2412.13878 (preprint). https://arxiv.org/abs/2412.13878
- Gate-based and annealing-based models vs classical on two real datasets.
  The best classical models beat the best quantum ones.

**Benchmarking Classical and Quantum Models for DeFi forecasting (2025).**
arXiv:2508.02685 (preprint).
- Curve Finance data; XGBoost, Random Forest and LSTM beat the quantum models.

**Large-Scale Benchmarking of QNN Configurations for Financial Time Series
Forecasting (2026).** arXiv:2610.12148 (preprint). https://arxiv.org/abs/2610.12148
- 1,368 QNN configurations on GBP/USD; reports wins over a constrained
  BiLSTM. The baseline is constrained, so this does not show an advantage
  over a tuned model.

## Variational circuits and QNNs

**Schuld, Sweke & Meyer (2021).** "The effect of data encoding on the
expressive power of variational quantum machine learning models." Phys.
Rev. A 103, 032430. Peer-reviewed. https://doi.org/10.1103/PhysRevA.103.032430
- A circuit model is a partial Fourier series in the data; the encoding
  gates fix the frequencies. One encoding gives one frequency per feature;
  repeating it (re-uploading) widens the spectrum.
- Confirmed here: `tests/test_quantum.py` shows a QNN that cannot learn a
  "neutral band" without re-uploading (45 %) and learns it with it (90 %+).

**Larocca, Thanasilp, Wang, Sharma, Biamonte, Coles, Cincio, McClean, Holmes
& Cerezo (2025).** "Barren plateaus in variational quantum computing."
Nature Reviews Physics 7, 174-189. Peer-reviewed. DOI 10.1038/s42254-025-00813-9;
arXiv:2405.00781. Los Alamos, EPFL and others.
- Gradients vanish exponentially with qubit count for expressive circuits,
  global costs and noise; a curse of dimensionality.
- Use here: the report measures the gradient variance against qubits and
  depth. It shrinks from 0.17 (2 qubits) to 0.002 (8 qubits, 6 layers).

## Quantum kernels

**Havlicek, Corcoles, Temme, Harrow, Kandala, Chow & Gambetta (2019).**
"Supervised learning with quantum-enhanced feature spaces." Nature 567,
209-212. Peer-reviewed. DOI 10.1038/s41586-019-0980-2. IBM T.J. Watson and MIT.
- The ZZ feature map and fidelity kernel, run on a 2-qubit hardware
  experiment (proof of principle on synthetic data).
- Implemented as `feature_map="zz"`.

**Thanasilp, Wang, Cerezo & Holmes (2024).** "Exponential concentration in
quantum kernel methods." Nature Communications 15, 5200. Peer-reviewed.
arXiv:2208.11060.
- Kernel values concentrate exponentially with qubits (expressive
  embeddings, global measurements, entanglement, noise). On hardware this
  needs exponentially many shots; the Gram matrix tends to a fixed matrix.
- Use here: a bandwidth grid and concentration diagnostics in every run.

## Reservoir computing and volatility

**Li, Mukhopadhyay, Bayat & Habibnia (2025-2026).** "Quantum Reservoir
Computing for Realized Volatility Forecasting." arXiv:2505.13933; Physical
Review Research 8, 023028 (2026). Peer-reviewed.
- Transverse-field Ising reservoir with input and memory qubits; S&P 500
  realized volatility; reported to beat econometric and ML benchmarks.
  Simulation; a proof of concept.
- Not implemented yet. A candidate for the volatility input of `p_base`,
  which is where this project uses volatility.

## Optimization (QAOA)

**Brandhofer, Braun, Dehn, Hellstern, Huls, Ji, Polian, Bhatia & Wellens
(2023).** "Benchmarking the performance of portfolio optimization with QAOA."
Quantum Information Processing 22, 25. Peer-reviewed. DOI 10.1007/s11128-022-03766-5.
Universities of Stuttgart and Tubingen.
- Portfolio selection as a cardinality-constrained QUBO; QAOA variants;
  shot noise and gate and readout errors; a criterion for easy vs hard
  instances.

**Shaydulin et al. (2024).** "Evidence of scaling advantage for the quantum
approximate optimization algorithm on a classically intractable problem."
Science Advances 10, eadm6761. Peer-reviewed. JPMorgan Chase, Argonne,
Quantinuum. arXiv:2308.02342.
- QAOA on LABS: better scaling than the best classical heuristic in
  noiseless simulation up to 40 qubits; hardware runs up to 18 qubits on
  Quantinuum with error detection. The authors do not claim QAOA is the
  best possible algorithm.
- Relevance: the problem here (choosing among about 5 strategies) is tiny;
  exhaustive search solves it exactly, so QAOA can only match it.

## Cryptocurrency-specific work

No peer-reviewed 2024-2026 paper was found that applies quantum kernels or
variational classifiers to Bitcoin direction prediction and beats tuned
classical models. Community write-ups (for example an Amazon Braket blog
post on crypto forecasting) are not peer-reviewed and were not used.

## Not covered

Relevant 2024-2026 papers from Stanford, Oxford, Cambridge, ETH Zurich,
Toronto, Caltech and Google Quantum AI on QML for trading were not
verified in this pass. They are not listed, to avoid inventing citations.
