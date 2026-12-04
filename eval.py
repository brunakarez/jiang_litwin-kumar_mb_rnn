import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from scipy.stats import mannwhitneyu

from training_config import (
    alpha_da,
    evaluation_error_threshold,
    evaluation_error_type,
    evaluation_error_types,
    evaluation_load_checkpoints,
    evaluation_realizations,
    evaluation_trials_per_realization,
    get_training_settings,
    learning_rate,
    make_trial_probabilities,
    training_batch_size,
)

network_conditions = ("control", "norecur", "init")
evaluation_plans = (
    {
        "name": "firstorder_only",
        "firstorder_only": True,
        "paradigms": ("firstorder",),
    },
    {
        "name": "associative_tasks",
        "firstorder_only": False,
        "paradigms": ("extinction", "secondorder"),
    },
)
# Each run writes into time-stamped subfolders of results_root:
#   train_<stamp>/theta_*.pt                     optimized networks (train mode)
#   eval_<stamp>/evaluation_trial_errors.csv     per-trial errors
#   eval_<stamp>/run_info.json                   settings used for that eval
# <stamp> is the run start as ddmmyy_HHMMSS,
# e.g. 041226_140732 = 14:07:32 on 4 Dec 2026.
results_root = Path(__file__).parent / "results"
output_filename = "evaluation_trial_errors.csv"
run_stamp_format = "%d%m%y_%H%M%S"
csv_fields = (
    "paradigm",
    "training_regime",
    "network_condition",
    "realization",
    "test_seed",
    "trial_index",
    "valence",
    "error_type",
    "error",
)
# Optimized parameters saved to (and loaded from) each network checkpoint.
parameter_names = (
    "Jmm",
    "Jmo",
    "Jdm",
    "Jdd",
    "Jdo",
    "Jom",
    "Jod",
    "Joo",
    "bm",
    "bd",
    "bo",
    "wou",
    "wrm",
)


def checkpoint_path(checkpoint_dir, plan_name, condition, realization):
    """Return the file holding one optimized network's parameters."""
    return Path(checkpoint_dir) / f"theta_{plan_name}_{condition}_{realization}.pt"


def compute_trial_errors(
    readout, target, trial_info, test_start, cs_length, error_type, threshold
):
    """Return one boolean error per trial.

    readout, target : tensors of shape (T, R, B)
    trial_info      : list of B dicts, each with the test-CS onset "ttest"
    test_start      : first time step of the test interval
    cs_length       : number of time steps of a CS presentation

    "all_or_none": error if the readout deviates from the target by more than
        `threshold` at any time step of the test interval (before, during or
        after the test CS).
    "average": error if the readout averaged over the test-CS window deviates
        from the target averaged over the same window by more than `threshold`.
        Time steps outside the test-CS window are ignored.
    "relative tolerance": same as "average", but the threshold is relative to the target magnitude.
    """
    if error_type == "all_or_none":
        errors = (
            torch.abs(readout - target)[test_start:]
            .gt(threshold)
            .any(dim=0)  # any time step
            .any(dim=0)  # any readout dimension
        )
        return [bool(error) for error in errors.cpu().tolist()]

    if error_type == "average": 
        errors = []
        for trial_index, info in enumerate(trial_info):
            window = slice(info["ttest"], info["ttest"] + cs_length)
            mean_readout = readout[window, :, trial_index].mean(dim=0)
            mean_target = target[window, :, trial_index].mean(dim=0)
            errors.append(
                bool(torch.abs(mean_readout - mean_target).gt(threshold).any())
            )
        return errors
    if error_type == "relative_tolerance":
        errors = []
        for trial_index, info in enumerate(trial_info):
            window = slice(info["ttest"], info["ttest"] + cs_length)
            mean_readout = readout[window, :, trial_index].mean(dim=0)
            mean_target = target[window, :, trial_index].mean(dim=0)
            errors.append(
                bool(torch.abs(mean_readout - mean_target).gt(threshold * torch.abs(mean_target)).any())
            )
        return errors
        

    raise ValueError(
        f"Unknown error_type {error_type!r}; expected one of {evaluation_error_types}."
    )


def evaluate_trials(
    paradigm,
    n_test_trials,
    error_type=evaluation_error_type,
    threshold=evaluation_error_threshold,
):
    """Run fresh trials of one paradigm with optimized parameters fixed."""
    scope = globals()
    trial_probabilities = make_trial_probabilities((paradigm,))
    scope["B"] = n_test_trials
    scope["s0"], scope["u0"], scope["rtarg0"], scope["tinfo"] = (
        scope["genrandtrials"](n_test_trials, trial_probabilities)
    )
    (
        scope["m0"],
        scope["d0"],
        scope["o0"],
        scope["w0"],
        scope["sbar0"],
        scope["dastdpbar0"],
    ) = scope["geninitialcond"](n_test_trials)

    with torch.no_grad():
        exec((Path(__file__).with_name("runmodel.py")).read_text(), scope)

    errors = compute_trial_errors(
        scope["r"],
        scope["rtarg"],
        scope["tinfo"],
        test_start=scope["resettimes"][1],
        cs_length=scope["cslen"],
        error_type=error_type,
        threshold=threshold,
    )
    return errors, scope["tinfo"]


def realization_error_rates(records, plans, n_realizations, n_test_trials):
    """Compute one error rate per paradigm, condition, and realization."""
    trial_errors = {}
    for row in records:
        key = (row["paradigm"], row["network_condition"], row["realization"])
        trial_errors.setdefault(key, []).append(row["error"])

    expected_keys = {
        (paradigm, condition, realization)
        for plan in plans
        for paradigm in plan["paradigms"]
        for condition in network_conditions
        for realization in range(n_realizations)
    }
    if set(trial_errors) != expected_keys:
        raise ValueError(
            "Evaluation records do not contain every expected network realization."
        )

    rates = {}
    for key, errors in trial_errors.items():
        if len(errors) != n_test_trials:
            raise ValueError(
                f"{key} has {len(errors)} trials; expected {n_test_trials}."
            )
        rates[key] = float(np.mean(errors))
    return rates


def write_trial_errors(records, destination):
    """Write per-trial results as a portable CSV file."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(records)


def print_panel_statistics(rates, paradigms, n_realizations):
    """Report means and network-level Mann–Whitney comparisons."""
    for paradigm in paradigms:
        condition_rates = {
            condition: [
                rates[(paradigm, condition, realization)]
                for realization in range(n_realizations)
            ]
            for condition in network_conditions
        }
        means = {
            condition: float(np.mean(values))
            for condition, values in condition_rates.items()
        }
        print(
            f"{paradigm}: "
            f"control={means['control']:.3f}, "
            f"norecur={means['norecur']:.3f}, "
            f"init={means['init']:.3f}"
        )
        for comparison in ("norecur", "init"):
            pvalue = mannwhitneyu(
                condition_rates["control"], condition_rates[comparison]
            ).pvalue
            print(f"  control vs {comparison}: p={pvalue:.6g}")


def run_evaluation_pipeline(
    results_dir=results_root,
    n_realizations=evaluation_realizations,
    n_test_trials=evaluation_trials_per_realization,
    epochs_override=None,
    error_type=evaluation_error_type,
    threshold=evaluation_error_threshold,
    load_checkpoints=evaluation_load_checkpoints,
    checkpoint_dir=None,
):
    """Train configured network groups, evaluate task paradigms, and save data.

    Train mode (load_checkpoints=False): networks are trained and saved to a
    new results_dir/train_<stamp>/ folder.
    Load mode (load_checkpoints=True): networks are loaded from checkpoint_dir
    (default: the most recent results_dir/train_<stamp>/ folder) instead of
    trained, so saved networks can be re-scored, e.g. with another error_type.
    In both modes the per-trial errors go to a new results_dir/eval_<stamp>/.
    """
    if error_type not in evaluation_error_types:
        raise ValueError(
            f"Unknown error_type {error_type!r}; "
            f"expected one of {evaluation_error_types}."
        )
    if n_realizations <= 0 or n_test_trials <= 0:
        raise ValueError("n_realizations and n_test_trials must be positive.")
    if epochs_override is not None and epochs_override <= 0:
        raise ValueError("epochs_override must be positive.")
    if checkpoint_dir is not None and not load_checkpoints:
        raise ValueError(
            "checkpoint_dir is only used with load_checkpoints=True; "
            "trained networks always go to a new train_<stamp> folder."
        )

    scope = globals()
    records = []
    results_dir = Path(results_dir)
    stamp = datetime.now().strftime(run_stamp_format)
    eval_dir = results_dir / f"eval_{stamp}"
    destination = eval_dir / output_filename
    if load_checkpoints:
        if checkpoint_dir is None:
            # Default: the most recently written train_<stamp> folder.
            train_dirs = [d for d in results_dir.glob("train_*") if d.is_dir()]
            if not train_dirs:
                raise FileNotFoundError(
                    f"No train_<stamp> folder in {results_dir}; "
                    "pass checkpoint_dir explicitly."
                )
            checkpoint_dir = max(train_dirs, key=lambda d: d.stat().st_mtime)
        checkpoint_dir = Path(checkpoint_dir)
    else:
        checkpoint_dir = results_dir / f"train_{stamp}"
    if load_checkpoints:
        # Fail before any evaluation if a saved network is missing.
        missing = [
            str(checkpoint_path(checkpoint_dir, plan["name"], condition, realization))
            for plan in evaluation_plans
            for condition in network_conditions
            if condition != "init"
            for realization in range(n_realizations)
            if not checkpoint_path(
                checkpoint_dir, plan["name"], condition, realization
            ).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} checkpoint(s) missing, e.g. {missing[0]}"
            )
    else:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    paradigms = tuple(
        paradigm for plan in evaluation_plans for paradigm in plan["paradigms"]
    )

    for plan in evaluation_plans:
        training = get_training_settings(plan["firstorder_only"])
        n_epochs = (
            training["n_epochs"] if epochs_override is None else epochs_override
        )
        # Existing exec-based model scripts consume these bindings by name.
        scope.update(
            {
                "B": training_batch_size,
                "alphada": alpha_da,
                "dostdp": True,
                "doplot": False,
                "firstorder_only": plan["firstorder_only"],
                "Nepochs": n_epochs,
                "lr": learning_rate * np.ones(n_epochs),
                "Nepochspc": max(int(n_epochs / 100), 1),
                "probs": training["probs"],
            }
        )

        for realization in range(n_realizations):
            for condition in network_conditions:
                np.random.seed(realization)
                torch.manual_seed(realization)
                scope["norecur"] = condition == "norecur"
                exec((Path(__file__).with_name("definemodel.py")).read_text(), scope)
                exec((Path(__file__).with_name("gentrials.py")).read_text(), scope)

                if condition != "init":
                    checkpoint = checkpoint_path(
                        checkpoint_dir, plan["name"], condition, realization
                    )
                    if load_checkpoints:
                        # Reuse previously optimized parameters instead of
                        # retraining. Untrained "init" networks are rebuilt
                        # from the seed above, exactly as during training.
                        for name, value in torch.load(checkpoint).items():
                            scope[name].data.copy_(value)
                    else:
                        exec((Path(__file__).with_name("train_body.py")).read_text(), scope)
                        torch.save(
                            {
                                name: scope[name].detach().clone()
                                for name in parameter_names
                            },
                            checkpoint,
                        )

                for paradigm_index, paradigm in enumerate(plan["paradigms"]):
                    test_seed = realization + 100_000 * (paradigm_index + 1)
                    np.random.seed(test_seed)
                    torch.manual_seed(test_seed)
                    errors, trial_info = evaluate_trials(
                        paradigm, n_test_trials, error_type, threshold
                    )
                    if len(errors) != n_test_trials or len(trial_info) != n_test_trials:
                        raise RuntimeError(
                            f"{paradigm} evaluation returned an unexpected number "
                            "of trials."
                        )

                    for trial_index in range(n_test_trials):
                        records.append(
                            {
                                "paradigm": paradigm,
                                "training_regime": plan["name"],
                                "network_condition": condition,
                                "realization": realization,
                                "test_seed": test_seed,
                                "trial_index": trial_index,
                                "valence": trial_info[trial_index]["valence"],
                                "error_type": error_type,
                                "error": int(errors[trial_index]),
                            }
                        )

    rates = realization_error_rates(
        records, evaluation_plans, n_realizations, n_test_trials
    )
    write_trial_errors(records, destination)
    # Record how these errors were produced, since train_ and eval_ folders
    # are separate and one train_ folder can be re-scored several times.
    run_info = {
        "mode": "load" if load_checkpoints else "train",
        "checkpoint_dir": str(checkpoint_dir),
        "error_type": error_type,
        "threshold": threshold,
        "n_realizations": n_realizations,
        "n_test_trials": n_test_trials,
        "epochs_override": epochs_override,
    }
    (eval_dir / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n")
    if not load_checkpoints:
        print(f"Saved trained networks to {checkpoint_dir}")
    print(
        f"Saved {len(records)} trial records to {destination} "
        f"(error_type={error_type}, threshold={threshold})"
    )
    print_panel_statistics(rates, paradigms, n_realizations)
    return records, rates


if __name__ == "__main__":
    run_evaluation_pipeline()
