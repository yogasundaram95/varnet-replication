# Classifying Variable Stars with Deep Learning: A VARnet Replication

[![tests](https://github.com/yogasundaram95/varnet-replication/actions/workflows/tests.yml/badge.svg)](https://github.com/yogasundaram95/varnet-replication/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**In one sentence:** I rebuilt a published deep learning model from the research paper alone (no code was released), trained it on 1 million examples, and checked whether it works as described.

![Summary: 4-class confusion matrix and macro F1 0.988](results/summary_card.png)

| | |
|---|---|
| **Paper** | Paz (2024), *The Astronomical Journal* 168:241 ([DOI](https://doi.org/10.3847/1538-3881/ad7fe6)) |
| **Task** | Sort a star's brightness-over-time record into 4 types: constant, one-off flare, pulsating, or eclipsing |
| **Result** | **Macro F1 0.988** (95% CI 0.984–0.991) on 4,000 held-out synthetic curves (paper: 0.914 on real telescope data, see note below) |
| **Scale** | 1,058,304 training curves, trained on a laptop GPU (Apple M-series) |
| **Skills shown** | PyTorch · CNNs · signal processing (wavelets, Fourier transforms) · synthetic data generation · model evaluation (precision, recall, F1, confusion matrix, bootstrap intervals) · debugging · testing and CI |
| **Time to run** | About 30–60 minutes to train on a recent laptop; under a minute to re-evaluate |

---

## The problem, in plain English

NASA's NEOWISE telescope recorded the brightness of millions of stars over 10 years. Most stars stay constant, but some flicker, flare up, or dim on a schedule, and finding those "variable" stars by hand is impossible at this scale. The paper proposes **VARnet**, a fast neural network that sorts each star's light curve into one of four classes. I wanted to know whether the method holds up when someone else builds it from the paper.

## What I did

1. **Wrote a data generator** that creates realistic fake light curves for all four classes, following the paper's step-by-step algorithms. New curves are made for every batch, so the model never sees the same example twice.
2. **Built the model in PyTorch**: convolution layers, a wavelet transform to separate smooth trends from noise, and a "learned Fourier" layer that turns any-length input into a fixed-size summary.
3. **Trained it at the paper's full scale**: 53 rounds of 20,000 new curves, using the paper's optimizer settings.
4. **Evaluated it carefully**: held-out test data, macro-averaged metrics with bootstrap confidence intervals, confusion matrices, and a look at every kind of mistake.
5. **Found and fixed a batching bug** that would have silently hurt real-world use (see below), and added a regression test so it can't come back.

## Results

| Metric (macro average) | My replication (95% CI) | Paper |
|---|---|---|
| F1, 4 classes | **0.988** (0.984–0.991) | 0.914 |
| Accuracy, 4 classes | **98.8%** (98.4–99.1%) | 92.2% |
| F1, variable vs. not variable | **0.991** (0.988–0.994) | 0.974 |

> **Why my score is higher, and why that's not "beating" the paper:** my test curves come from the same generator used for training, which is easier than the real telescope data the paper tested on. These results show the reimplementation is correct and learns as described. A test on real stars is the next step (see *Technical details*).

## Bug found and fixed: predictions depended on the batch

Light curves have different lengths, so they are zero-padded before going into the network. Originally each batch was padded to the length of its *longest* curve. The network is not blind to padding (after each convolution, `ReLU(bias)` turns padded zeros into non-zero values, and the Fourier layer normalises by the padded length), so **the same star could get a different answer depending on which other stars shared its batch**.

Training batches almost always contained a full-length curve, so the model only ever learned on full-length inputs and the batched test score looked fine. Classifying stars **one at a time** (the natural way to run it on real targets) dropped macro F1 from **0.98 to 0.85**, with many flares mislabelled as pulsators.

**Fix:** every curve is now padded to one fixed length (1,152 points; the generator never exceeds 1,150) in both training and inference. Because the model had effectively been trained at that length, the existing weights needed no retraining. A one-curve-at-a-time run now gives **exactly the same output as a batched run**, and this is checked by a test in CI and recorded in `metrics.json` (`batch_consistency`).

## What I found

- **It works as described.** Built from the text alone, the model separates all four classes, and none of the 979 constant stars was mistaken for a variable one.
- **The mistakes match the paper's.** The few errors are faint variable stars read as constant, and pulsating stars confused with eclipsing ones, which is the same weakness the paper reports.
- **Confident doesn't always mean correct.** Some wrong answers come with 95–100% confidence. That matters because the paper ranks candidate stars by confidence.
- **The learned frequencies stay close to their starting grid.** The Fourier layer's 700 frequency positions move by a median of about 4 grid steps (at most about 21), and the grid stays nearly evenly spaced. Most of the layer's value seems to come from its fixed structure.
- **Curve length is a partial giveaway.** As in the paper's generator, half of the flare curves keep only their bright points, so about 25% of flares have fewer than 200 points and no other class does. Part of the synthetic score may come from that, which is another reason real-data testing matters.

## Key charts

| Training progress | Where the model is right and wrong |
|---|---|
| ![Loss and F1 over 53 training rounds](results/training_curves.png) | ![4-class confusion matrix](results/confusion_4class.png) |

| Accuracy vs. signal strength | Examples it got wrong |
|---|---|
| ![Macro F1 is 0.96 on the weakest signals, 0.99 elsewhere](results/figures/4_f1_by_snr.png) | ![Misclassified light curves](results/figures/5_misclassified.png) |

<details>
<summary><b>More charts</b> (data, preprocessing, wavelets, frequencies, confidence)</summary>

**Example training curves for each class**
![Example synthetic light curves](results/synthetic_examples.png)

**Preprocessing:** raw brightness, then median/IQR scaling, then arcsinh compression (the model's actual input)
![Preprocessing steps](results/figures/1_preprocessing.png)

**Wavelet decomposition:** smooth trend vs. fast changes
![Wavelet approximation and detail](results/figures/2_wavelet.png)

**Learned Fourier frequencies:** starting vs. final positions
![FEFT frequency positions](results/figures/3_learned_frequencies.png)

**Prediction confidence** (log scale): right vs. wrong answers
![Confidence histogram](results/figures/6_confidence.png)

**Variable vs. not variable**
![Real-vs-bogus confusion matrix](results/confusion_real_bogus.png)

</details>

## Run it yourself

```bash
pip install -r requirements.txt
python train.py --paper-scale   # full run: 1.06M curves (python train.py for a quick version)
python evaluate.py              # re-score the saved model, write results/metrics.json
python visualize.py             # charts in results/figures/
python make_summary_card.py     # summary image, built from metrics.json
```

It uses an Apple-silicon or NVIDIA GPU if one is available, and otherwise the CPU.

To run the tests:

```bash
pip install -r requirements-dev.txt
pytest -q
```

## What's in this repository

| Path | Contents |
|---|---|
| `varnet/generator.py` | Synthetic light-curve generator (the paper's Algorithms 2–6) |
| `varnet/data.py` | Preprocessing, magnitude-to-flux conversion, fixed-length batching |
| `varnet/model.py` | The VARnet model in PyTorch |
| `varnet/evaluation.py` | Metrics, bootstrap intervals, batch-consistency check, timing |
| `train.py` | Training, then evaluation |
| `evaluate.py` | Re-evaluate a saved model without retraining |
| `visualize.py` | Explanatory charts |
| `make_summary_card.py` | Summary image, generated from `metrics.json` |
| `tests/` | Unit and regression tests (run in GitHub Actions) |
| `results/` | Metrics, training history, trained model, charts |

<details>
<summary><b>Technical details</b> (architecture, settings, assumptions, next steps)</summary>

### Architecture (paper Figure 8)
- **Input:** each curve becomes a 3 × T tensor (brightness, uncertainty, time), zero-padded to a fixed T = 1,152.
- **Phase 1:** Conv1d 3→16→24→4, then a single-level bior2.2 discrete wavelet transform into approximation and detail (4 × T/2 each). Both are repeated back to length T and concatenated with the input to make 11 channels, followed by Conv1d 11→32→16→4.
- **Phase 2:** the finite-embedding Fourier transform, a DFT evaluated at 700 learned frequency positions, gives a fixed-length vector. Then Conv1d 4→24→12→1 and fully connected layers 700→350→175→4.

### Preprocessing (paper Eqs. 1–5)
- magnitude → flux: `309.54 × 10^(−m/2.5)` Jy (WISE W1 zero point; the paper's Eq. 1 prints 309.25, but its Algorithm 2 uses 309.54, and one constant is now used everywhere)
- flux → `arcsinh((flux − median) / IQR)`
- uncertainty → `arcsinh(err / IQR)`
- time → `(t − t₀) / 4000`

### Training
AdamW, learning rate 8.5e-5, weight decay 10^-5.5, cross-entropy loss. The best epoch is chosen by validation macro F1 (2,000 curves), and the test set is 4,000 separately seeded held-out curves. Confidence intervals are 95% percentile bootstraps (1,000 resamples) over the test set.

### Assumptions where the paper is not specific
All of these are marked `ASSUMPTION` in the code.
- **Time sampling:** the printed pseudocode swaps the 0.115-day and 170-day branches, so the code follows the text instead.
- **Magnitude weighting:** magnitudes are drawn toward the dim end (`m = 16 − 10u²`), and the noise level is drawn log-uniformly.
- **Signal-to-noise:** a minimum signal-to-noise (3σ/flux ≤ 0.5) is applied to every class, so variable stars stay detectable and no class can be identified from noise level alone.
- **Shapes:** transient time is measured as a fraction of the event duration. Transit troughs span 2–15% of the period. Pulsator envelopes have width 20–400, with peaks of random sign.
- **Model details:** convolution kernel size 5, and the Fourier layer outputs the magnitude of the complex projection.

### Inference speed
`metrics.json` records time per curve together with the device and machine it was measured on, so the number is only compared like for like. The committed figure was measured on a CPU, after the GPU timing in the original run was found unreliable (the timer stopped before the GPU had finished).

### Next step: real NEOWISE stars
The paper's test set has 48 eclipsing binaries, 49 pulsators and 34 transients from public catalogs, plus 100 constant stars. To reproduce that test:
1. Rebuild a catalog in the same proportions.
2. Download W1 photometry from NASA/IPAC IRSA (for example with `astroquery.ipac.irsa`).
3. Convert magnitudes with `varnet.data.magnitude_to_flux` and preprocess with `varnet.data.preprocess`.
4. Evaluate the saved model. Curves longer than 1,152 points must be binned first; `collate` raises an error rather than truncating them.

</details>

## Credit

The original method and paper are by **M. Paz (2024)**, *The Astronomical Journal* 168:241, published under the CC BY 4.0 license. All code in this repository is my independent reimplementation, released under the MIT license.

**Author:** Yoga Sundaram Rama Swamy · [Portfolio](https://yogasundaram95.github.io/yoga_sundaram/) · [LinkedIn](https://linkedin.com/in/yogasundaram)
