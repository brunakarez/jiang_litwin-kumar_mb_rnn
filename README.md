# jiang_litwin-kumar_mb_rnn

Implements the model of Jiang & Litwin-Kumar (2021)

## Setup

Install Conda (for example, Miniforge, Miniconda, or Anaconda), then clone or
download and extract this repository. Open a Conda-enabled terminal (such as
Anaconda Prompt on Windows), change to the repository root, and run:

```shell
conda env create -f environment.yml
conda activate jiang-litwin-kumar-mb-rnn
```

The environment file selects Python 3.12 and installs the pinned packages from
[`requirements.txt`](./requirements.txt). It is intended for Linux, macOS, and
Windows.

To open the notebook:

```shell
jupyter notebook test_notebook.ipynb
```

To run the training script instead:

```shell
python train.py
```

To run the task evaluation pipeline:

```shell
python eval.py
```

Shared training and evaluation defaults are defined in
[`training_config.py`](./training_config.py). The pipeline evaluates
first-order conditioning, extinction, and second-order conditioning for
control, non-recurrent, and unoptimized networks. It writes one row per test
trial to `results/evaluation_trial_errors.csv`; the `error` column is `1` when the
readout differs from its target by more than `0.2` during the test interval.
Trained parameters for each network are saved alongside it as
`results/theta_<training_regime>_<condition>_<realization>.pt`.
First-order networks train on first-order trials only; the extinction and
second-order panels use networks trained on an equal mixture of those two
trial types. Printed means and Mann–Whitney tests use one error rate per
network realization.
