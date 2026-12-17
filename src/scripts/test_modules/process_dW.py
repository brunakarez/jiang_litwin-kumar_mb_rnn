from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu

import paths
import training_config as config
from plotutils import grouped_barplot, add_significance_brackets

def _get_dw_summary_dir(eval_run_dir: str | None = None) -> Path:
    """Return the dw_summary/ folder of eval_run_dir, or of the most recent
    src/results/eval_<stamp>/ folder that has one if eval_run_dir is None."""
    if eval_run_dir is None:
        eval_dirs = [d for d in paths.results.glob("eval_*") if (d / "dw_summary").is_dir()]
        if not eval_dirs:
            raise FileNotFoundError(
                f"No eval_<stamp> folder with a dw_summary/ subfolder in {paths.results}; "
                "pass eval_run_dir explicitly."
            )
        eval_run_dir = max(eval_dirs, key=lambda d: d.stat().st_mtime)
    return Path(eval_run_dir) / "dw_summary"


def load_and_process_dW_arrays(eval_run_dir: str | None = None, verbose: bool = False) -> pd.DataFrame:
    """
    Load and process dW data from several .npy files in the specified directory.

    Parameters
    ----------
    - eval_run_dir : str or None, optional
        The directory containing the files obtained with the eval.py script. If directory of a specific eval run is not provided, 
        the function will get the most recent eval_<stamp> folder in the src/results directory. 
    - verbose : bool, optional
        If True, show a progress bar with the file being loaded.

    Returns
    -------
    - dW_df : pd.DataFrame
        A long dataframe containing the dW data.
        Columns are paradigm, realization, network_condition, trial_index, time_step, and dw.
    """
    dw_summary_dir = _get_dw_summary_dir(eval_run_dir)

    npy_files = sorted(dw_summary_dir.glob("dw_*.npy"))
    if not npy_files:
        raise FileNotFoundError(f"No dw_*.npy files in {dw_summary_dir}")

    ## Load all .npy files in the dw_summary_dir as a list of dataframes to concatenate later
    dW_sub_df = []
    progress = tqdm(npy_files, desc="Loading dW", unit="file", disable=not verbose)
    for npy_file in progress:
        paradigm, condition, realization = npy_file.stem.split("_")[1:4]
        dw = np.load(npy_file)
        T, N_trials = dw.shape
        progress.set_postfix_str(f"{paradigm} | {condition} | r={realization}")
        dw_flat = dw.T.flatten() # transpose so when we flatten it's in the order of time steps first
        # i.e. [dw_t0_trial0, dw_t1_trial0, .., dw_t(T-1)_trial0, ...., dw_t0_trial(N_trials-1), .., dw_t(T-1)_trial(N_trials-1)]

        dW_sub_df.append(pd.DataFrame({
            "paradigm": paradigm,
            "realization": int(realization),
            "network_condition": condition,
            "trial_index": np.repeat(np.arange(N_trials), T),
            "time_step": np.tile(np.arange(T), N_trials),
            "dw": dw_flat
        }))

    dW_df = pd.concat(dW_sub_df, ignore_index=True).astype({"paradigm": "category", "network_condition": "category"})
    dW_df.to_pickle(dw_summary_dir / "dW_df.pkl")

    return dW_df

def load_dW_df(eval_run_dir: str | None = None) -> pd.DataFrame:
    """
    Load the dW dataframe from a pickle file in the specified directory.
    """
    dw_summary_dir = _get_dw_summary_dir(eval_run_dir)

    dW_df_path = dw_summary_dir / "dW_df.pkl"
    if not dW_df_path.exists():
        raise FileNotFoundError(f"No dW_df.pkl file in {dw_summary_dir}; run load_and_process_dW_data() first.")

    return pd.read_pickle(dW_df_path)

def dW_total_per_network(dW_df: pd.DataFrame) -> pd.DataFrame:
    """
    Total weight change of each network: dW summed over the time steps of a trial,
    then averaged over the test trials of that network.

    Parameters
    ----------
    - dW_df : pd.DataFrame
        Long dataframe from load_and_process_dW_arrays() or load_dW_df().

    Returns
    -------
    - totals_df : pd.DataFrame
        One row per (paradigm, network_condition, realization), with the column dw_total.
    """
    keys = ["paradigm", "network_condition", "realization"]
    per_trial = dW_df.groupby(keys + ["trial_index"], observed=True)["dw"].sum()
    per_network = per_trial.groupby(keys, observed=True).mean()
    return per_network.rename("dw_total").reset_index()

def plot_dW_total(dw_totals: pd.DataFrame, 
                  paradigms: tuple[str, ...] = ("firstorder", "extinction", "secondorder"),
                  conditions: tuple[str, ...] = ("control", "norecur", "init"), reference_condition: str | None = None,
                  errorbar="se", title="Total KC-to-MBON Weight Change by Paradigm and Network Condition",
                  save_path: Path | None = None, file_format: str = "svg",
                  show: bool = True, ax: plt.Axes | None = None):
    """Bar plot of the total weight change per paradigm and network condition, with significance stars.

    Parameters
    ----------
    - dw_totals : pd.DataFrame
        Long dataframe from load_and_process_dW_arrays() or load_dW_df(), has one row per network, as returned by process_dW.dW_total_per_network:
        columns are "paradigm", "network_condition", "realization" and "dw_total" (sum_t sum_ij |dW_ij(t)|,
        averaged over the test trials of the network). 
    - paradigms : tuple[str, ...]
        Names of experimental paradigms to include in the plot. Default is ("firstorder", "extinction", "secondorder").
    - conditions : tuple[str, ...]
        Names of network conditions (architectures) to include in the plot. Default is ("control", "norecur", "init").
    - reference_condition : str | None
        The reference condition to compare against. If None, the first condition is used.
    - errorbar : str
        The type of error bar to display. "se" for standard error, "ci" for confidence interval.
    - title : str
        The title of the plot.
    - save_path : Path | None
        The path to save the plot. If None, the plot is not saved.
    - file_format : str
        The format of the saved file.
    - show : bool
        Whether to display the plot. 
        Set to False to prevent several windows from popping up when running in a script with a loop.
    - ax : plt.Axes | None
        The axes object to use for the plot. If None, a new figure is created.

    Returns
    -------
    - fig : plt.Figure
        Figure with a bar plot of the total weight change per paradigm and network condition. Bars are the mean over networks.
    """
    # Plain strings, so category dtypes from dW_df do not change the order or add empty bars.
    data = dw_totals.astype({"paradigm": str, "network_condition": str})
    fig, ax, bar_center = grouped_barplot(data, "dw_total", paradigms, conditions, ax=ax,
                                           errorbar=errorbar, capsize=0.1, err_kws={"linewidth": 1})
    ax.set_title(title)
    ax.set_xlabel("Paradigm")
    ax.set_ylabel(r"$\sum_t \sum_{ij} |\Delta W^{KC \rightarrow MBON}_{ij}(t)|$")
    ax.legend(title="Network condition")

    # Brackets start just above the highest error bar; spacing scales with the data.
    # (nanmax: seaborn also draws lines with NaN coordinates.)
    bar_tops = [np.nanmax(line.get_ydata()) for line in ax.lines if np.isfinite(line.get_ydata()).any()]
    y_top = max(bar_tops) if bar_tops else data["dw_total"].max()
    step = 0.08 * y_top
    y_position = y_top + 0.03 * y_top

    def network_values(paradigm, condition):
        selected = (data["paradigm"] == paradigm) & (data["network_condition"] == condition)
        return data.loc[selected, "dw_total"]

    add_significance_brackets(
        ax, bar_center, paradigms, conditions, reference_condition,
        lambda paradigm, a, b: mannwhitneyu(network_values(paradigm, a),
                                            network_values(paradigm, b)).pvalue,
        y_position, step, bracket_height=0.02 * y_top)

    ax.set_ylim(top=y_position + len(conditions) * step)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, format=file_format, dpi=150)
    if show:
        plt.show()
    return fig

def plot_dW_by_interval(dW_df: pd.DataFrame, paradigms: tuple[str, ...] = ("firstorder", "extinction", "secondorder"), 
                        eval_run_dir: str | None = None, save_path: Path | None = None,
                        file_format: str = "svg", show: bool = True
                        ) -> plt.Figure:
    """Similar to function plot_dW_total, but plots the change in W^{KC->MBON} weights separately for the three
    intervals defining the conditioning experiment : [0, t_1], [t_1, t_2], [t_2, T]. 
    Here, t_1 = 30/dt time steps, t_2 = 60/dt time steps, and T = 100/dt time steps.
    Arguments change.
    
    Parameters
    ----------
    - dW_df : pd.DataFrame
        Long dataframe from load_and_process_dW_arrays() or load_dW_df().
    - paradigms : tuple of str
        The paradigms to include in the plot.
    - eval_run_dir : str | None
        The directory of the evaluation run.
    - save_path : Path | None
        The path to save the figure.
    - file_format : str
        The format of the saved figure.
    - show : bool
        If True, display the figure. The figure is returned in both cases.
        
    Returns
    -------
    - fig : plt.Figure
        Figure with three panels stacked vertically, one per time time interval, 
        showing a bar plot of the total weight change per paradigm and network condition."""
    # Get times defining the interval
    t_1, t_2 = config.resettimes
    dt = config.dt
    T = dW_df["time_step"].max() + 1
    bounds = [0, t_1, t_2, T]
    
    # Ensure there is a path to save the figure
    if save_path is None:
        dw_summary_path =_get_dw_summary_dir(eval_run_dir)
        save_path = dw_summary_path / f"dW_total_by_interval.{file_format}"

    # Plot
    n_panels = 3 # 3 intervals
    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 12), sharey=True)
    fig.suptitle("Total KC-to-MBON Weight Change by Paradigm and Network Condition")

    interval_totals = []
    y_tops = []
    for ax, (start, end) in zip(axes, zip(bounds[:-1], bounds[1:])):
        interval = dW_df[(dW_df["time_step"] >= start) & (dW_df["time_step"] < end)]
        dW_total_interval = dW_total_per_network(interval)
        interval_totals.append(dW_total_interval)
        plot_dW_total(dW_total_interval, paradigms=paradigms, show=False, ax=ax,
                    title=f"[{start*dt:g}, {end*dt:g}) s")
        y_tops.append(ax.get_ylim()[1])
        if ax is not axes[0]:
            ax.get_legend().remove()
    axes[0].set_ylim(top=max(y_tops))

    # Sanity check: the sum of the interval totals should equal the total over the whole trial
    keys = ["paradigm", "network_condition", "realization"]
    summed_intervals = pd.concat(interval_totals).groupby(keys, observed=True)["dw_total"].sum()
    full_trial = dW_total_per_network(dW_df).set_index(keys)["dw_total"]
    if not np.allclose(summed_intervals.reindex(full_trial.index), full_trial, rtol=1e-5):
        raise RuntimeError("The interval totals do not add up to the total over the whole trial.")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, format=file_format, dpi=150)
    if show:
        plt.show()

    return fig