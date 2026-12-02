import csv
from pathlib import Path

import numpy as np
import torch
from scipy.stats import mannwhitneyu

from training_config import (
    alpha_da,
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
output_file = Path(__file__).parent / "results" / "evaluation_trial_errors.csv"
csv_fields = (
    "paradigm",
    "training_regime",
    "network_condition",
    "realization",
    "test_seed",
    "trial_index",
    "valence",
    "error",
)


def evaluate_trials(paradigm, n_test_trials):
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

    test_start = scope["resettimes"][1]
    errors = (
        torch.abs(scope["r"] - scope["rtarg"])[test_start:]
        .gt(0.2)
        .any(dim=0)
        .any(dim=0)
    )
    return [bool(error) for error in errors.cpu().tolist()], scope["tinfo"]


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
    destination=output_file,
    n_realizations=evaluation_realizations,
    n_test_trials=evaluation_trials_per_realization,
    epochs_override=None,
):
    """Train configured network groups, evaluate task paradigms, and save data."""
    if n_realizations <= 0 or n_test_trials <= 0:
        raise ValueError("n_realizations and n_test_trials must be positive.")
    if epochs_override is not None and epochs_override <= 0:
        raise ValueError("epochs_override must be positive.")

    scope = globals()
    records = []
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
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
                    exec((Path(__file__).with_name("train_body.py")).read_text(), scope)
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
                    torch.save(
                        {
                            name: scope[name].detach().clone()
                            for name in parameter_names
                        },
                        destination.with_name(
                            f"theta_{plan['name']}_{condition}_{realization}.pt"
                        ),
                    )

                for paradigm_index, paradigm in enumerate(plan["paradigms"]):
                    test_seed = realization + 100_000 * (paradigm_index + 1)
                    np.random.seed(test_seed)
                    torch.manual_seed(test_seed)
                    errors, trial_info = evaluate_trials(paradigm, n_test_trials)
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
                                "error": int(errors[trial_index]),
                            }
                        )

    rates = realization_error_rates(
        records, evaluation_plans, n_realizations, n_test_trials
    )
    write_trial_errors(records, destination)
    print(f"Saved {len(records)} trial records to {destination}")
    print_panel_statistics(rates, paradigms, n_realizations)
    return records, rates


if __name__ == "__main__":
    run_evaluation_pipeline()
