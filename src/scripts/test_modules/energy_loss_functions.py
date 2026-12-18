import numpy as np
import torch
import matplotlib.pyplot as plt
import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path

import paths
import training_config as config
from eval import compute_trial_errors
from test_modules.test_energy_cost import run_model


def evaluate_task_performance(scope, seed, paradigms=("extinction", "secondorder"),
                              n_test_trials=config.evaluation_trials_per_realization,
                              error_type=config.evaluation_error_type,
                              threshold=config.evaluation_error_threshold):
    """
    Score a trained network on fresh test trials of each paradigm, as eval.evaluate_trials does,
    but on the namespace the network was trained in.

    Parameters
    ----------
    - scope : dict
        Namespace holding the trained network (after train_body.py).
    - seed : int
        Seed of the network. Test trials of paradigm k use seed + 100_000 * (k + 1), as in eval.py.
    - paradigms : tuple[str, ...]
        Paradigms to test.
    - n_test_trials : int
        Number of test trials per paradigm.
    - error_type : str
        Error definition, one of config.evaluation_error_types.
    - threshold : float
        Error threshold.

    Returns
    -------
    - records : list[dict]
        One row per test trial: paradigm, test_seed, trial_index, valence, error_type, error.
    - error_rates : dict
        Fraction of test trials with an error, per paradigm.
    """

    records = []
    error_rates = {}
    for paradigm_index, paradigm in enumerate(paradigms):
        test_seed = seed + 100_000 * (paradigm_index + 1)
        np.random.seed(test_seed)
        torch.manual_seed(test_seed)
        trial_probabilities = config.make_trial_probabilities((paradigm,))
        trial_probabilities["valid"] = config.evaluation_valid_trial_probability
        scope["B"] = n_test_trials
        scope["s0"], scope["u0"], scope["rtarg0"], scope["tinfo"] = scope["genrandtrials"](
            n_test_trials, trial_probabilities)
        (scope["m0"], scope["d0"], scope["o0"], scope["w0"],
         scope["sbar0"], scope["dastdpbar0"]) = scope["geninitialcond"](n_test_trials)
        with torch.no_grad():
            exec(open(paths.scripts / "runmodel.py").read(), scope)

        errors = compute_trial_errors(scope["r"], scope["rtarg"], scope["tinfo"],
                                      test_start=scope["resettimes"][1], cs_length=scope["cslen"],
                                      error_type=error_type, threshold=threshold)
        error_rates[paradigm] = float(np.mean(errors))
        for trial_index, (info, error) in enumerate(zip(scope["tinfo"], errors)):
            records.append({"paradigm": paradigm, "test_seed": test_seed, "trial_index": trial_index,
                            "valence": info["valence"], "error_type": error_type, "error": int(error)})
    return records, error_rates


def compare_two_losses(batch_size=30, seed=88, n_epochs=1000, compute_loss_energy=True,
                       save_results=True, save_dir=None, plot_losses=True,
                       fig_format="svg", evaluate_performance=True,
                       eval_paradigms=("firstorder","extinction", "secondorder"),
                       n_test_trials=config.evaluation_trials_per_realization, verbose=True):
    """
    Train a network on small batches and compare, epoch by epoch, the original task loss
    (readout error + dopamine regularizer) with the energy term of the loss.

    Parameters
    ----------
    - batch_size : int
        Number of trials per training epoch.
    - seed : int
        Seed for the network parameters and the trials.
    - n_epochs : int
        Number of training epochs.
    - compute_loss_energy : bool
        If True, the energy term is added to the loss that is optimized. If False, the network
        is trained on the original loss and the energy term is only recorded.
    - save_results : bool
        If True, save the optimized parameters, the per-epoch losses, the run settings
        (run_info.json) and, with plot_losses, the plot.
    - save_dir : Path | None
        Folder for the saved results. If None, a new src/results/compare_losses_<stamp>/ folder is used.
    - plot_losses : bool
        If True, plot the original loss and the energy term over epochs (top) and their ratio (bottom).
    - evaluate_performance : bool
        If True, score the trained network on fresh test trials (see evaluate_task_performance),
        print the error rates and, with save_results, save them.
    - eval_paradigms : tuple[str, ...]
        Paradigms used to test the network. Default: the two it is trained on.
    - n_test_trials : int
        Number of test trials per paradigm.
    - verbose : bool
        If True, print a summary of the comparison.

    Returns
    -------
    - losses : dict
        Arrays of length n_epochs: "loss_total" (the optimized loss), "loss_original"
        (error + dopamine terms, loss_total - beta_energy * loss_energy), "loss_energy" (mean over trials
        of sum_t sum_ij |dW_ij(t)|, without beta_energy) and "ratio" (loss_original / loss_energy).
        "run_info": the run settings (as saved in run_info_<tag>.json).
        With evaluate_performance, also "error_rates": fraction of test trials with an error, per paradigm.
    """
    scope = run_model(batch_size, seed)
    n_epochs_report = max(n_epochs // 10, 1)
    beta_energy = config.beta_energy if compute_loss_energy else 0.0
    scope.update({
        "Nepochs": n_epochs,
        "lr": config.learning_rate * np.ones(n_epochs),
        "Nepochspc": max(int(n_epochs / 100), 1),
        "alphada": config.alpha_da,
        "probs": config.get_training_settings(firstorder_only=False)["probs"],
        "doplot": False,
        "compute_loss_energy": compute_loss_energy,
        "store_loss_energy": True,
        "beta_energy": beta_energy,
    })

    started = datetime.now()
    exec(open(paths.scripts / "train_body.py").read(), scope)
    training_seconds = (datetime.now() - started).total_seconds()
    tag = f"seed{seed}_energy{compute_loss_energy}"

    if evaluate_performance:
        eval_records, error_rates = evaluate_task_performance(scope, seed, eval_paradigms, n_test_trials)

    git_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.root,
                                capture_output=True, text=True).stdout.strip()
    git_dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=paths.root,
                                    capture_output=True, text=True).stdout.strip())
    run_info = {
        "date": started.isoformat(timespec="seconds"),
        "seed": seed,
        "batch_size": batch_size,
        "n_epochs": n_epochs,
        "compute_loss_energy": compute_loss_energy,
        "beta_energy": beta_energy,
        "alpha_da": config.alpha_da,
        "learning_rate": config.learning_rate,
        "trial_probabilities": scope["probs"],
        "dostdp": scope["dostdp"],
        "norecur": scope["norecur"],
        "training_seconds": round(training_seconds, 1),
        "git_commit": git_commit,
        "git_uncommitted_changes": git_dirty,
    }
    if evaluate_performance:
        run_info["evaluation"] = {
            "paradigms": list(eval_paradigms),
            "n_test_trials": n_test_trials,
            "error_type": config.evaluation_error_type,
            "threshold": config.evaluation_error_threshold,
            "valid_trial_probability": config.evaluation_valid_trial_probability,
            "error_rates": error_rates,
        }

    if save_results:
        if save_dir is None:
            stamp = datetime.now().strftime(config.run_stamp_format)
            save_dir = paths.results / f"compare_losses_{stamp}"
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f"optimized_parameters_{tag}.pt"
        if verbose:
            print(f"\nSaving optimized parameters to {save_path}")
        from eval import parameter_names
        torch.save({name: scope[name].detach().clone() for name in parameter_names}, save_path)

        if evaluate_performance:
            errors_path = save_dir / f"task_errors_{tag}.csv"
            with errors_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=list(eval_records[0]))
                writer.writeheader()
                writer.writerows(eval_records)
            if verbose:
                print(f"Saved per-trial task errors to {errors_path}")
        (save_dir / f"run_info_{tag}.json").write_text(json.dumps(run_info, indent=2) + "\n")


    loss_total = scope["track_loss"]
    loss_energy = scope["track_loss_energy"]
    loss_original = loss_total - beta_energy * loss_energy
    ratio = loss_original / loss_energy

    if save_results:
        np.savez(save_dir / f"losses_{tag}.npz",
                 loss_total=loss_total, loss_original=loss_original,
                 loss_energy=loss_energy, ratio=ratio)
        if verbose:
            print(f"Saved losses to {save_dir / f'losses_{tag}.npz'}")
            
    if verbose:
        print(f"\nTrained {n_epochs} epochs with batch size {batch_size} "
              f"(energy term in optimized loss: {compute_loss_energy}, beta_energy = {beta_energy})")
        print(f"Shape of ratio: {ratio.shape}")
        print(f"{'':<34}{'first epoch':>14}{'last epoch':>14}")
        for label, values in (("Loss total (optimized)", loss_total),
                              ("Loss original (error + DA)", loss_original),
                              ("Loss energy", loss_energy),
                              ("Ratio original / energy", ratio)):
            print(f"{label:<34}{values[0]:>14.4g}{values[-1]:>14.4g}")
        print(f"Ratio original / energy over all epochs: "
              f"mean {ratio.mean():.4g}, std {ratio.std():.4g}")
        print(f"Ratio original / energy over the last {n_epochs_report} epochs: "
              f"mean {ratio[-n_epochs_report:].mean():.4g}, std {ratio[-n_epochs_report:].std():.4g}")
        if evaluate_performance:
            print(f"Task error rate ({config.evaluation_error_type}, threshold "
                  f"{config.evaluation_error_threshold}, {n_test_trials} test trials): "
                  + ", ".join(f"{paradigm} {rate:.3f}" for paradigm, rate in error_rates.items()))

    if plot_losses:
        palette = {"original":"#666370", "energy": "#BA2D0B", "ratio": "#000000"}
        # Plot original loss and energy term over epochs, plus their ratio 
        epochs = np.arange(n_epochs)
        fig = plt.figure(figsize=(6, 6))
        plt.subplot(211)
        plt.semilogy(epochs, loss_original, label=r"$L_{original} = L_{error} + L_{DA}$", color=palette["original"])
        plt.semilogy(epochs, loss_energy, label=r"$L_{energy}$", color=palette["energy"])
        plt.xlim(0, n_epochs)
        plt.xlabel("epoch")
        plt.ylabel("loss")
        final_title_string = {True: "(energy term used for optimization).",
                              False: "(energy term not used for optimization)."}
        plt.title(r"Loss function during training. $L_{total} = L_{original} + \beta L_{energy}$ | $\beta$ = "
                  + f"{beta_energy} {final_title_string[compute_loss_energy]}", fontsize=9)
        plt.legend(fontsize=8)

        plt.subplot(212)
        plt.semilogy(epochs, ratio, "k", color=palette["ratio"])
        plt.axhline(1, color="0.7", linewidth=0.5)
        plt.xlim(0, n_epochs)
        plt.xlabel("epoch")
        plt.ylabel(r"loss ratio $(L_{original} / L_{energy})$")

        plt.tight_layout()
        if save_results:
            plot_path = save_dir / f"train_compare_losses_{tag}.{fig_format}"
            fig.savefig(plot_path, format=fig_format, dpi=300)
            if verbose:
                print(f"Saved loss comparison plot to {plot_path}")
        plt.show()

    results = {"loss_total": loss_total, "loss_original": loss_original,
               "loss_energy": loss_energy, "ratio": ratio, "run_info": run_info}
    if evaluate_performance:
        results["error_rates"] = error_rates
    return results


condition_labels = {False: "energy off", True: "energy on"}
condition_colors = {False: "#666370", True: "#BA2D0B"}


def plot_loss_curves(curves, ylabel, title, ax=None, geometric=False, linestyle="-", curve_label=None):
    """
    Plot, for each condition, the mean across seeds of a per-epoch quantity, with the SEM as shading.

    Parameters
    ----------
    - curves : dict
        {compute_loss_energy: array (n_seeds, n_epochs)}.
    - ylabel : str
        Label of the y axis.
    - title : str
        Title of the panel.
    - ax : matplotlib Axes | None
        Axes to draw on. If None, a new figure is created.
    - geometric : bool
        If True, plot the geometric mean across seeds, exp(mean ln values), with the band
        exp(mean ± SEM) of ln values. If False, the arithmetic mean ± SEM.
    - linestyle : str
        Line style of the mean curves.
    - curve_label : str | None
        If given, appended to the condition name in the legend.

    Returns
    -------
    - ax : matplotlib Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5))
    for compute_loss_energy, values in curves.items():
        epochs = np.arange(values.shape[1])
        averaged = np.log(values) if geometric else values
        mean = averaged.mean(axis=0)
        sem = averaged.std(axis=0, ddof=1) / np.sqrt(values.shape[0]) if values.shape[0] > 1 else np.zeros_like(mean)
        if geometric:
            center, lower, upper = np.exp(mean), np.exp(mean - sem), np.exp(mean + sem)
        else:
            center, lower, upper = mean, np.clip(mean - sem, 1e-12, None), mean + sem
        color = condition_colors[compute_loss_energy]
        label = condition_labels[compute_loss_energy]
        if curve_label is not None:
            label = f"{label}, {curve_label}"
        ax.semilogy(epochs, center, color=color, linestyle=linestyle, label=label)
        ax.fill_between(epochs, lower, upper, color=color, alpha=0.25, linewidth=0)
        ax.set_xlim(0, values.shape[1])
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)
    return ax


def plot_task_performance(error_rates, ax=None):
    """
    Plot the task error rate per paradigm and condition: mean across seeds (bar), SEM (error bar)
    and one dot per seed.

    Parameters
    ----------
    - error_rates : dict
        {compute_loss_energy: list of per-seed dicts {paradigm: error rate}}, as returned by
        evaluate_task_performance.
    - ax : matplotlib Axes | None
        Axes to draw on. If None, a new figure is created.

    Returns
    -------
    - ax : matplotlib Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5))
    paradigms = list(next(iter(error_rates.values()))[0])
    width = 0.8 / len(error_rates)
    rng = np.random.default_rng(0)
    for condition_index, (compute_loss_energy, per_seed) in enumerate(error_rates.items()):
        rates = np.array([[rates_seed[paradigm] for paradigm in paradigms] for rates_seed in per_seed])
        positions = np.arange(len(paradigms)) + (condition_index - (len(error_rates) - 1) / 2) * width
        sem = rates.std(axis=0, ddof=1) / np.sqrt(len(rates)) if len(rates) > 1 else np.zeros(len(paradigms))
        color = condition_colors[compute_loss_energy]
        ax.bar(positions, rates.mean(axis=0), width=width * 0.9, yerr=sem, color=color, alpha=0.6,
               capsize=3, label=condition_labels[compute_loss_energy])
        for paradigm_index, position in enumerate(positions):
            jitter = rng.uniform(-width * 0.2, width * 0.2, size=len(rates))
            ax.scatter(position + jitter, rates[:, paradigm_index], s=12, color=color,
                       edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_xticks(np.arange(len(paradigms)))
    ax.set_xticklabels(paradigms)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("error rate")
    ax.set_title("Task error rate on test trials (mean ± SEM across seeds, dots: seeds)", fontsize=9)
    ax.legend(fontsize=8)
    return ax


def epoch_statistics_table(curves, n_epochs_report, geometric=False):
    """
    Markdown table of the mean and std across epochs of the seed-averaged curve of each condition,
    over all epochs and over the last n_epochs_report epochs.

    Parameters
    ----------
    - curves : dict
        {compute_loss_energy: array (n_seeds, n_epochs)}.
    - n_epochs_report : int
        Number of last epochs of the late-training window.
    - geometric : bool
        If True, average across seeds and epochs in log space and report the geometric mean
        G = exp(mean ln) with the range [G/F – G·F], F = exp(std ln). If False, the arithmetic mean ± std.

    Returns
    -------
    - lines : list[str]
        Markdown lines.
    """
    statistic = "geometric mean [G/F – G·F]" if geometric else "mean ± std"
    lines = [f"| condition | all epochs ({statistic}) | last {n_epochs_report} epochs ({statistic}) |",
             "|---|---|---|"]
    for compute_loss_energy, values in curves.items():
        averaged = np.log(values).mean(axis=0) if geometric else values.mean(axis=0)
        cells = []
        for window in (averaged, averaged[-n_epochs_report:]):
            if geometric:
                cells.append(f"{np.exp(window.mean()):.4g} [{np.exp(window.mean() - window.std()):.4g} – "
                             f"{np.exp(window.mean() + window.std()):.4g}]")
            else:
                cells.append(f"{window.mean():.4g} ± {window.std():.4g}")
        lines.append(f"| {condition_labels[compute_loss_energy]} | {cells[0]} | {cells[1]} |")
    return lines


def summarize_condition(losses):
    """
    Seed-averaged version of the compare_two_losses verbose summary for one condition.

    Parameters
    ----------
    - losses : dict
        {"loss_total", "loss_original", "loss_energy", "ratio": array (n_seeds, n_epochs)}.

    Returns
    -------
    - lines : list[str]
        Markdown lines.
    """
    lines = ["| quantity | average across seeds | first epoch | last epoch |", "|---|---|---|---|"]
    for label, key in (("L_total (optimized)", "loss_total"), ("L_original (error + DA)", "loss_original"),
                       ("L_energy", "loss_energy")):
        mean = losses[key].mean(axis=0)
        lines.append(f"| {label} | arithmetic mean | {mean[0]:.4g} | {mean[-1]:.4g} |")
    ratio = np.exp(np.log(losses["ratio"]).mean(axis=0))
    lines.append(f"| ratio L_original / L_energy | geometric mean | {ratio[0]:.4g} | {ratio[-1]:.4g} |")
    lines += [""]
    return lines


def run_full_loss_comparison(n_seeds=5, first_seed=88, batch_size=30, n_epochs=1000,
                             eval_paradigms=("firstorder", "extinction", "secondorder"),
                             n_test_trials=config.evaluation_trials_per_realization,
                             fig_format="svg", make_report=True, save_dir=None):
    """
    Run compare_two_losses for n_seeds seeds with the energy term off and on, average the per-epoch
    losses across seeds and write a Markdown report (report.md) with figures.

    Parameters
    ----------
    - n_seeds : int
        Number of seeds (network realizations) per condition.
    - first_seed : int
        Seeds are first_seed, first_seed + 1, ..., first_seed + n_seeds - 1.
    - batch_size : int
        Number of trials per training epoch.
    - n_epochs : int
        Number of training epochs.
    - eval_paradigms : tuple[str, ...]
        Paradigms used to test each network.
    - n_test_trials : int
        Number of test trials per paradigm and network.
    - fig_format : str
        Format of the report figures.
    - make_report : bool
        If True, save the figures and report.md.
    - save_dir : Path | None
        Folder for all results. If None, a new src/results/compare_losses_full_<stamp>/ folder is used.

    Returns
    -------
    - comparison : dict
        "losses": {compute_loss_energy: {loss name: array (n_seeds, n_epochs)}},
        "error_rates": {compute_loss_energy: list of per-seed dicts}, "run_infos", "seeds", "save_dir",
        and "report_path" if make_report.
    """
    seeds = [int(seed) for seed in first_seed + np.arange(n_seeds)]
    if save_dir is None:
        stamp = datetime.now().strftime(config.run_stamp_format)
        save_dir = paths.results / f"compare_losses_full_{stamp}"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    loss_names = ("loss_total", "loss_original", "loss_energy", "ratio")
    losses, error_rates, run_infos = {}, {}, {}
    for compute_loss_energy in (False, True):
        runs = []
        for seed in seeds:
            print(f"\n{condition_labels[compute_loss_energy]}, seed {seed}")
            runs.append(compare_two_losses(batch_size=batch_size, seed=seed, n_epochs=n_epochs,
                                           compute_loss_energy=compute_loss_energy, save_results=True,
                                           save_dir=save_dir, plot_losses=False, evaluate_performance=True,
                                           eval_paradigms=eval_paradigms, n_test_trials=n_test_trials,
                                           verbose=False))
        losses[compute_loss_energy] = {name: np.stack([run[name] for run in runs]) for name in loss_names}
        error_rates[compute_loss_energy] = [run["error_rates"] for run in runs]
        run_infos[compute_loss_energy] = [run["run_info"] for run in runs]

    np.savez(save_dir / "losses_all_seeds.npz", seeds=np.array(seeds),
             **{f"{name}_energy{flag}": losses[flag][name] for flag in losses for name in loss_names})

    comparison = {"losses": losses, "error_rates": error_rates, "run_infos": run_infos,
                  "seeds": seeds, "save_dir": save_dir}
    if not make_report:
        return comparison

    figure_paths = {}
    for name, ylabel, title in (
            ("loss_original", r"$L_{original}$", r"Original loss $L_{original} = L_{error} + L_{DA}$"),
            ("loss_energy", r"$L_{energy}$", r"Energy $L_{energy}$ = mean over trials of $\sum_t \sum_{ij} |\Delta W_{ij}(t)|$"),
            ("ratio", r"$L_{original} / L_{energy}$", r"Ratio $L_{original} / L_{energy}$")):
        fig, ax = plt.subplots(figsize=(6, 3.5))
        plot_loss_curves({flag: losses[flag][name] for flag in losses}, ylabel, title, ax,
                         geometric=(name == "ratio"))
        if name == "ratio":
            ax.axhline(1, color="0.7", linewidth=0.5)
        fig.tight_layout()
        figure_paths[name] = f"fig_{name}.{fig_format}"
        fig.savefig(save_dir / figure_paths[name], format=fig_format, dpi=300)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    plot_loss_curves({flag: losses[flag]["loss_original"] for flag in losses}, "loss",
                     r"$L_{original}$ (solid) and $L_{energy}$ (dashed)", ax, curve_label=r"$L_{original}$")
    plot_loss_curves({flag: losses[flag]["loss_energy"] for flag in losses}, "loss",
                     r"$L_{original}$ (solid) and $L_{energy}$ (dashed)", ax, linestyle="--",
                     curve_label=r"$L_{energy}$")
    fig.tight_layout()
    figure_paths["loss_original_energy"] = f"fig_loss_original_energy.{fig_format}"
    fig.savefig(save_dir / figure_paths["loss_original_energy"], format=fig_format, dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    plot_task_performance(error_rates, ax)
    fig.tight_layout()
    figure_paths["task_performance"] = f"fig_task_performance.{fig_format}"
    fig.savefig(save_dir / figure_paths["task_performance"], format=fig_format, dpi=300)
    plt.close(fig)

    reference_info = run_infos[True][0]
    evaluation = reference_info["evaluation"]
    n_epochs_report = max(n_epochs // 10, 1)
    lines = [f"# Loss comparison: energy term off vs on ({n_seeds} seeds)", "",
             f"- Date: {datetime.now().isoformat(timespec='seconds')}",
             f"- Git commit: `{reference_info['git_commit']}`"
             f" (uncommitted changes: {reference_info['git_uncommitted_changes']})",
             f"- Folder: `{save_dir}`", "",
             "## Averaging", "",
             f"Each loss value is the mean over the B = {batch_size} trials of one epoch "
             f"(the `/B` in train_body.py), then averaged across {n_seeds} seeds ({', '.join(map(str, seeds))}), "
             f"i.e. {n_seeds} x {batch_size} = {n_seeds * batch_size} trials per epoch and condition. "
             "Shading and error bars are the SEM across seeds. "
             "The ratio L_original / L_energy is computed per seed, then averaged with a geometric mean "
             "exp(mean_s ln ratio_s); its band is exp(mean ± SEM) of ln ratio across seeds. "
             f"Task error rates use {evaluation['n_test_trials']} fresh test trials per paradigm and seed.", "",
             "## Settings", "",
             "| setting | value |", "|---|---|",
             f"| batch_size | {batch_size} |",
             f"| n_epochs | {n_epochs} |",
             f"| beta_energy (energy off / on) | {run_infos[False][0]['beta_energy']} / {reference_info['beta_energy']} |",
             f"| alpha_da | {reference_info['alpha_da']} |",
             f"| learning_rate | {reference_info['learning_rate']} |",
             f"| trial_probabilities | `{json.dumps(reference_info['trial_probabilities'])}` |",
             f"| dostdp | {reference_info['dostdp']} |",
             f"| norecur | {reference_info['norecur']} |",
             f"| test paradigms | {', '.join(evaluation['paradigms'])} |",
             f"| n_test_trials | {evaluation['n_test_trials']} |",
             f"| error_type | {evaluation['error_type']} |",
             f"| threshold | {evaluation['threshold']} |",
             f"| valid_trial_probability | {evaluation['valid_trial_probability']} |", ""]

    lines += ["## Summary per condition", ""]
    for flag in (False, True):
        training_seconds = [info["training_seconds"] for info in run_infos[flag]]
        rates = np.array([[rates_seed[paradigm] for paradigm in eval_paradigms] for rates_seed in error_rates[flag]])
        sem = rates.std(axis=0, ddof=1) / np.sqrt(n_seeds) if n_seeds > 1 else np.zeros(len(eval_paradigms))
        lines += [f"### {condition_labels[flag]} (beta_energy = {run_infos[flag][0]['beta_energy']})", ""]
        lines += summarize_condition(losses[flag])
        lines += [f"- Task error rate (mean ± SEM across seeds): "
                  + ", ".join(f"{paradigm} {mean:.3f} ± {err:.3f}"
                              for paradigm, mean, err in zip(eval_paradigms, rates.mean(axis=0), sem)),
                  f"- Training time per seed: mean {np.mean(training_seconds):.1f} s", ""]

    epoch_note = ("Table: statistics across epochs of the seed-averaged curve; the std across epochs "
                  "reflects both the training trend and the epoch-to-epoch fluctuations.")
    lines += ["## Figures", "",
              f"![Original loss]({figure_paths['loss_original']})", "",
              "Original loss over training, mean across seeds ± SEM.", "",
              *epoch_statistics_table({flag: losses[flag]["loss_original"] for flag in losses}, n_epochs_report),
              "", epoch_note, "",
              f"![Energy]({figure_paths['loss_energy']})", "",
              "Energy of the plastic KC-to-MBON weight changes (without beta_energy), mean across seeds ± SEM.", "",
              *epoch_statistics_table({flag: losses[flag]["loss_energy"] for flag in losses}, n_epochs_report),
              "", epoch_note, "",
              f"![Original loss and energy]({figure_paths['loss_original_energy']})", "",
              "Original loss (solid) and energy (dashed) on the same axis, mean across seeds ± SEM.", "",
              f"![Ratio]({figure_paths['ratio']})", "",
              "Ratio of original loss to energy, geometric mean across seeds with SEM band in log space; "
              "grey line at 1.", "",
              *epoch_statistics_table({flag: losses[flag]["ratio"] for flag in losses}, n_epochs_report,
                                      geometric=True),
              "", epoch_note + " G = exp(mean of ln ratio) and F = exp(std of ln ratio) across epochs, "
              "so [G/F – G·F] is mean ± std in log space.", "",
              f"![Task performance]({figure_paths['task_performance']})", "",
              "Task error rate per paradigm after training.", "",
              "## Per-seed results", "",
              "| condition | seed | training s | last L_original | last L_energy | "
              + " | ".join(f"error {paradigm}" for paradigm in eval_paradigms) + " |",
              "|---|---|---|---|---|" + "---|" * len(eval_paradigms)]
    for flag in (False, True):
        for seed_index, seed in enumerate(seeds):
            lines.append(f"| {condition_labels[flag]} | {seed} | {run_infos[flag][seed_index]['training_seconds']} | "
                         f"{losses[flag]['loss_original'][seed_index, -1]:.4g} | "
                         f"{losses[flag]['loss_energy'][seed_index, -1]:.4g} | "
                         + " | ".join(f"{error_rates[flag][seed_index][paradigm]:.3f}" for paradigm in eval_paradigms)
                         + " |")
    lines += ["", "Per-run files: `losses_<tag>.npz`, `run_info_<tag>.json`, `task_errors_<tag>.csv`, "
              "`optimized_parameters_<tag>.pt`, with tag = `seed<seed>_energy<True|False>`. "
              "All seeds: `losses_all_seeds.npz`."]

    report_path = save_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved report to {report_path}")
    comparison["report_path"] = report_path
    return comparison

if __name__ == "__main__":
    run_full_loss_comparison()