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

## Repository layout

```
src/
  scripts/   code: model, training, evaluation, plotting, notebook, paths.py
  results/   generated outputs (train_<stamp>/, eval_<stamp>/, reports); not tracked
  raw/       original reference code; not tracked
environment.yml, requirements.txt, LICENSE, README.md
```

`src/scripts/paths.py` defines absolute paths to these folders, so the scripts
can be run from any directory.

To open the notebook:

```shell
jupyter notebook src/scripts/test_notebook.ipynb
```

To run the training script instead:

```shell
python src/scripts/train.py
```

To run the task evaluation pipeline:

```shell
python src/scripts/eval.py
```

Shared training and evaluation defaults are defined in
[`training_config.py`](./src/scripts/training_config.py). The pipeline evaluates
first-order conditioning, extinction, and second-order conditioning for
control, non-recurrent, and unoptimized networks. It writes one row per test
trial to `src/results/eval_<stamp>/evaluation_trial_errors.csv` (with the settings
used in `run_info.json` next to it); the `error` column is `1` when the
readout differs from its target by more than `0.2` during the test interval.
Trained parameters for each network are saved in
`src/results/train_<stamp>/theta_<training_regime>_<condition>_<realization>.pt`.
`<stamp>` is the start time of the run as `ddmmyy_HHMMSS`
(e.g. `041226_140732` = 14:07:32 on 4 Dec 2026).
First-order networks train on first-order trials only; the extinction and
second-order panels use networks trained on an equal mixture of those two
trial types. Printed means and Mann–Whitney tests use one error rate per
network realization.
