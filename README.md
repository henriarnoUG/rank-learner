# Rank-Learner: Orthogonal Ranking of Treatment Effects

This repository contains the code accompanying the paper:
> **Rank-Learner: Orthogonal Ranking of Treatment Effects**  
> Henri Arno, Dennis Frauen, Emil Javurek, Thomas Demeester, Stefan Feuerriegel  
> International Conference on Machine Learning (ICML) 2026

## Structure
- `data/`: notebooks for generating synthetic and semi-synthetic datasets.
- `library/`: core implementation (models, training, evaluation, utilities).
- `experiments/`: code for running the experiments.
  - `nuisances/`, `pointwise/`, `rankers/`, `evaluation/`: main synthetic and semi-synthetic experiments.
  - `criteo/`: main real-world experiment with a separate pipeline.
  - `supplementary/`: appendix experiments, including additional benchmark datasets and baselines.

## Usage
The code requires Python 3 and standard scientific Python packages, including PyTorch, NumPy, SciPy, and scikit-learn.

## Citation

If you find this work useful, please consider citing:

```bibtex
@inproceedings{arno2026ranklearner,
  title={Rank-Learner: Orthogonal Ranking of Treatment Effects},
  author={Arno, Henri and Frauen, Dennis and Javurek, Emil and Demeester, Thomas and Feuerriegel, Stefan},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2026}}
```