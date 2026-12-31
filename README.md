# Learning without backpropagation: Forward-Forward and NoProp

Course project for ES 673 NeuroAI (IIT Gandhinagar, Fall 2026; instructor Prof. Vaibhav Tripathi). Individual work by Kushagreek Basu.

Backpropagation needs a global backward pass that has no clear analogue in the brain. This project implements two
alternatives from first principles in PyTorch: Forward-Forward, which trains each layer with a local "goodness" score,
and NoProp, which trains independent blocks without forward or backward passes between them. Both are run on a
four-class, two-dimensional toy problem (scikit-learn `make_blobs`), so the decision regions can be inspected directly.
The main exploration compares ten goodness functions for Forward-Forward.

**Report:** [ES673_A2_report.pdf](ES673_A2_report.pdf) (11 pages).

## Main findings
- Baseline test accuracy is 65.5% for Forward-Forward and 67.3% for NoProp (chance 25%).
- A predictive-coding goodness function gave the best Forward-Forward accuracy, 74.5%, against the 65.5% baseline.
- A sparse-L1 penalty can silently kill a layer: at a coefficient of 0.3 every unit of the second layer went inactive
  while accuracy still looked normal. A sweep placed the collapse boundary between 0.15 and 0.3.

## Files
| Path | Content |
|---|---|
| `NeuroAI_Assignment2_FF_NoProp.ipynb` | All code: data, Forward-Forward, NoProp, the goodness-function comparison and plots |
| `ES673_A2_report.pdf` | Report with derivations, results and discussion |
| `figures/` | Decision regions, training curves, boundary evolution and the final comparison |

## Running
Python 3 with `torch`, `numpy`, `scikit-learn` and `matplotlib`. Run the notebook top to bottom; it generates its own data
and runs on a CPU in a few minutes.
