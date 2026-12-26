# DH-TTI: Dual-Hypothesis Test-Time Inference for Time Series Foundation Models under Sensor Faults and Regime Shifts

![DH-TTI framework](assets/framework.png)

## Overview

Frozen time series foundation models (TSFMs) forecast from a recent context window, so the quality of that context directly affects the forecast. A suspicious segment near the forecast origin is ambiguous. It may be a sensor fault, in which case the context should be repaired before forecasting, or it may be a genuine regime shift, in which case repairing it removes the very change the forecast should follow. Rules that always repair erase real shifts, while rules that always trust the raw context propagate sensor faults.

**DH-TTI** resolves this dilemma at test time without training or modifying the frozen TSFM. It maintains two hypotheses about the observed context, forecasts under each of them, and combines the two predictive distributions with a weight that adapts online from causal evidence.

## Method

1. **Input and causal gate.** A causal anomaly gate inspects the tail of the target context using only observations up to the forecast origin. Gate thresholds are calibrated per channel on the clean validation split. If the gate is off, the raw context is used directly.
2. **Dual-hypothesis inference.** If the gate is on, two contexts are formed. Hypothesis H1 keeps the raw context, and hypothesis H2 replaces flagged points with a causal seasonal-median repair. The same frozen TSFM produces a forecast distribution for each hypothesis.
3. **Dual evidence.** An event prior estimates the probability that the tail is a real regime shift from tail morphology (isolated spikes, dropouts and flatlines) and from the coherence between the target channel and its correlated neighbours. An online loss tracker based on Fixed-Share updates the hypothesis weights from the realised accuracy of each hypothesis once the corresponding observations become available.
4. **Quantile mixture.** The prior and the online evidence are combined in log-odds form, and the two predictive distributions are merged by a weighted mixture of their cumulative distribution functions, which yields the final forecast quantiles.

All features, gates and priors are strictly causal.

## Repository layout

```
DH-TTI/
├── assets/
│   └── framework.png              # overview figure shown above
├── src/
│   ├── dhtti.py                   # causal gate, neighbour coherence, event prior, Fixed-Share, log-odds combination
│   ├── common.py                  # datasets, scenarios, repair baselines, causal window features, TSFM wrappers
│   ├── run_premise.py             # data loading, scenario injection, baseline contexts, Chronos-2 and TimesFM-2.5 wrappers
│   ├── gpu_eval.py                # quantile-mixture and CRPS / MAE / RMSE computation
│   ├── run_main.py                # main benchmark inference over 9 scenarios (caches branch forecasts)
│   ├── run_stress.py              # rolling online stress tests (fault then shift, shift then fault, recurring)
│   ├── run_sweep.py               # severity sweep over fault and shift magnitudes
│   ├── run_dense.py               # dense (3x) test-window validation
│   ├── run_external.py            # real unmodified external data (AirQualityUCI, SKAB)
│   ├── run_latency.py             # per-window inference latency
│   ├── eval_main_4.py             # main benchmark metrics, ablations, gate sensitivity, paired statistics
│   ├── eval_rest_4.py             # stress-test, severity-sweep and gate-sensitivity evaluation
│   ├── eval_sweep_4models.py      # severity-sweep aggregation
│   ├── eval_dense_4models.py      # dense-window evaluation with Wilcoxon and Diebold-Mariano tests
│   ├── eval_external_4.py         # external-data evaluation
│   ├── eval_aq_clean_target.py    # AirQualityUCI evaluation restricted to clean targets
│   └── summarize_latency.py       # latency summary
├── scripts/
│   ├── download_data.sh           # download all benchmark and external datasets
│   └── run_all.sh                 # run inference and evaluation for the four TSFMs
├── requirements.txt
├── LICENSE
└── README.md
```

Inference scripts write cached branch forecasts to `cache/`, and evaluation scripts write metric tables to `results/`. Both directories are created automatically.

## Setup

```bash
git clone https://github.com/Veecky29/DH-TTI.git
cd DH-TTI
pip install -r requirements.txt
```

A CUDA GPU is recommended. Install the PyTorch build that matches your CUDA version if needed. Chronos-2 and Chronos-Bolt additionally require `chronos-forecasting`, TimesFM-2.5 requires `timesfm`, and Sundial requires `transformers`. The frozen checkpoints (`amazon/chronos-2`, `google/timesfm-2.5-200m-pytorch`, `amazon/chronos-bolt-base`, `thuml/sundial-base-128m`) are downloaded from the Hugging Face Hub on first use.

## Datasets

| Dataset | Role | Source |
|---|---|---|
| ETTh1, ETTm2 | benchmark with injected scenarios | [Time Series Library](https://huggingface.co/datasets/thuml/Time-Series-Library) |
| Electricity, Weather, Traffic | benchmark with injected scenarios | [Time Series Library](https://huggingface.co/datasets/thuml/Time-Series-Library) |
| Exchange | benchmark with injected scenarios | [Time Series Library](https://huggingface.co/datasets/thuml/Time-Series-Library) |
| AirQualityUCI | real unmodified external data | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/360/air+quality) |
| SKAB | real unmodified external data | [SKAB on GitHub](https://github.com/waico/SKAB) |

```bash
bash scripts/download_data.sh
```

This places the benchmark CSV files under `data/` and the external data under `data/external/`. Other locations can be set with the `DHTTI_DATA` and `DHTTI_EXT_DATA` environment variables.

The injected scenarios cover clean windows, single spikes, bursts, dropouts, flatlines, level offsets, synchronized and partial regime shifts, and real jumps.

## Reproduction

Run all inference and evaluation steps for Chronos-2, TimesFM-2.5, Chronos-Bolt-Base and Sundial with

```bash
bash scripts/run_all.sh
```

Individual steps can also be run separately. Inference is resumable and skips cached model and dataset pairs.

```bash
cd src
# inference (use --model chronos2, timesfm25, boltbase or sundial)
python run_main.py --model chronos2
python run_stress.py --model chronos2
python run_sweep.py --model chronos2
python run_dense.py --model chronos2
python run_external.py --model chronos2
python run_latency.py --model chronos2

# evaluation over the four models
python eval_main_4.py
python eval_rest_4.py
python eval_sweep_4models.py
python eval_dense_4models.py
python eval_external_4.py
python eval_aq_clean_target.py
python summarize_latency.py chronos2,timesfm25,boltbase,sundial table5_latency_4models.csv
```

Sundial runs in its own environment with a compatible `transformers` version if the other models require a different one.

## License

This project is released under the [MIT License](LICENSE).
