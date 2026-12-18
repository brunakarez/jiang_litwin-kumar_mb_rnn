import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import mannwhitneyu

import paths
import plotutils
import training_config as config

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

# Output path and .csv file configurations
results_root = paths.results
output_filename = "evaluation_trial_errors.csv"
run_stamp_format = config.run_stamp_format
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
    """Return the path to the file holding one optimized network's parameters."""
    return Path(checkpoint_dir) / f"theta_{plan_name}_{condition}_{realization}.pt"


def dw_summary_path(eval_dir, paradigm, condition, realization):
    """Return the path to one network's test-trial weight-change summary.

    The file holds an array of shape (T, n_test_trials): sum_ij |W_ij(t+1) -
    W_ij(t)| for each time step and test trial of one paradigm. Column b is
    trial_index b in evaluation_trial_errors.csv.
    """
    return (
        Path(eval_dir) / "dw_summary"
        / f"dw_{paradigm}_{condition}_{realization}.npy"
    )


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
    "relative_tolerance": same as "average", but the threshold is relative to the target magnitude.
        When the target is zero, the absolute threshold is used instead.
    "author_rule": same as "average", but uses an exception for extinction so that the second A presentation is also checked: the network must 
        first recall the full association to then extinguish it. Adapted from raw code provided by the author.         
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
            # Relative tolerance for non-zero targets; absolute threshold when the target is 0.
            tolerance = torch.where(
                mean_target == 0,
                torch.full_like(mean_target, threshold),
                threshold * torch.abs(mean_target),
            )
            errors.append(
                bool(torch.abs(mean_readout - mean_target).gt(tolerance).any())
            )
        return errors
        
    if error_type == "author_rule":
        errors = []
        for trial_index, info in enumerate(trial_info):
            ttest = info["ttest"]
            window = slice(ttest, ttest + cs_length)
            mean_readout = readout[window, :, trial_index].mean(dim=0)
            mean_target = target[window, :, trial_index].mean(dim=0)
            if info["type"] == "extinction":
                tA2 = info["tA2"]
                window_A2 = slice(tA2, tA2 + cs_length)
                mean_readout_A2 = readout[window_A2, :, trial_index].mean(dim=0)
                mean_target_A2 = target[window_A2, :, trial_index].mean(dim=0)
                if (
                    torch.abs(mean_readout - mean_target).lt(threshold).all()
                    and torch.abs(mean_readout_A2 - mean_target_A2).lt(threshold).all()
                ):
                    errors.append(False)  # correct
                else:
                    errors.append(True)  # error
            else:
                errors.append(bool(torch.abs(mean_readout - mean_target).ge(threshold).any()))

        return errors
        

    raise ValueError(
        f"Unknown error_type {error_type!r}; expected one of {config.evaluation_error_types}."
    )


def evaluate_trials(
    paradigm,
    n_test_trials,
    error_type=config.evaluation_error_type,
    threshold=config.evaluation_error_threshold,
):
    """Run fresh trials of one paradigm with optimized parameters fixed."""
    scope = globals()
    trial_probabilities = config.make_trial_probabilities((paradigm,))
    trial_probabilities["valid"] = config.evaluation_valid_trial_probability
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


def plot_example_trial(trial_index, title, save_path):
    """Plot one test trial of the last evaluate_trials call, like train.py does.

    Panels: readout vs target valence, DAN activity, MBON activity and, when
    plasticity is on, the total |KC-to-MBON weight change| per step and
    cumulated, with the trial's
    CS/US events shaded. The figure is saved to save_path and shown.
    """
    scope = globals()
    # plotutils' functions read these model constants as module globals.
    for name in ("dt", "cslen", "uslen", "T"):
        setattr(plotutils, name, scope[name])
    trial = scope["tinfo"][trial_index]
    n_panels = 5 if scope["dostdp"] else 3

    fig = plt.figure(figsize=(6, 2 * n_panels))
    plt.subplot(n_panels, 1, 1)
    plotutils.plottarg(
        scope["r"].detach().numpy()[:, :, trial_index],
        scope["rtarg"].detach().numpy()[:, :, trial_index],
        trial,
    )
    plt.ylabel("valence")
    plt.title(title, fontsize=9)

    plt.subplot(n_panels, 1, 2)
    plotutils.plotunits(scope["da"][:, :, trial_index], trial)
    plt.ylabel("DAN activity")

    plt.subplot(n_panels, 1, 3)
    plotutils.plotunits(scope["ma"][:, :, trial_index], trial)
    plt.ylabel("MBON activity")

    if scope["dostdp"]:
        ax_abs = plt.subplot(n_panels, 1, 4)
        ax_cum = plt.subplot(n_panels, 1, 5)
        plotutils.plotweightchanges(
            scope["dwa"][:, :, :, trial_index], trial, ax_abs, ax_cum
        )

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)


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
    n_realizations=config.evaluation_realizations,
    n_test_trials=config.evaluation_trials_per_realization,
    epochs_override=None,
    error_type=config.evaluation_error_type,
    threshold=config.evaluation_error_threshold,
    load_checkpoints=config.evaluation_load_checkpoints,
    checkpoint_dir=None,
    plot=config.plot_eval,
    save_dw_summary=config.evaluation_save_dw_summary,
):
    """Train configured network groups, evaluate task paradigms, and save data.

    Train mode (load_checkpoints=False): networks are trained and saved to a
    new results_dir/train_<stamp>/ folder.
    Load mode (load_checkpoints=True): networks are loaded from checkpoint_dir
    (default: the most recent results_dir/train_<stamp>/ folder) instead of
    trained, so saved networks can be re-scored, e.g. with another error_type.
    In both modes the per-trial errors go to a new results_dir/eval_<stamp>/.
    With save_dw_summary=True, the test trials' weight-change summaries go to
    results_dir/eval_<stamp>/dw_summary/ 
    """
    if error_type not in config.evaluation_error_types:
        raise ValueError(
            f"Unknown error_type {error_type!r}; "
            f"expected one of {config.evaluation_error_types}."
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
        training = config.get_training_settings(plan["firstorder_only"])
        n_epochs = (
            training["n_epochs"] if epochs_override is None else epochs_override
        )
        # Existing exec-based model scripts consume these bindings by name.
        scope.update(
            {
                "alphada": config.alpha_da,
                "dostdp": True,
                "doplot": False,
                "firstorder_only": plan["firstorder_only"],
                "Nepochs": n_epochs,
                "lr": config.learning_rate * np.ones(n_epochs),
                "Nepochspc": max(int(n_epochs / 100), 1),
                "probs": training["probs"],
                "compute_loss_energy": config.compute_loss_energy,
                "store_loss_energy": config.store_loss_energy,
                "beta_energy": config.beta_energy,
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
                        scope["B"] = config.training_batch_size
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

                    if save_dw_summary:
                        summary_path = dw_summary_path(
                            eval_dir, paradigm, condition, realization
                        )
                        summary_path.parent.mkdir(parents=True, exist_ok=True)
                        np.save(summary_path, np.abs(scope["dwa"]).sum(axis=(1, 2)))

                    if plot and realization in config.plot_eval_realizations:
                        # First test trial of this network, as train.py plots
                        # batch item 0.
                        verdict = "error" if errors[0] else "correct"
                        plot_example_trial(
                            trial_index=0,
                            title=(
                                f"{paradigm} | {condition} | realization {realization} "
                                f"| trial 0: {verdict} ({error_type})"
                            ),
                            save_path=eval_dir / "trial_plots"
                            / f"{paradigm}_{condition}_{realization}.png",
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
        "valid_trial_probability": config.evaluation_valid_trial_probability,
        "n_realizations": n_realizations,
        "n_test_trials": n_test_trials,
        "epochs_override": epochs_override,
        "save_dw_summary": save_dw_summary,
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
