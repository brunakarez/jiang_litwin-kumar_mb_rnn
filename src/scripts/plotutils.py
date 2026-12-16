from itertools import count

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu

def plotfill(tinfo,hmin,hmax):
    Acol = "b"
    Bcol = "c"
    Ccol = "m"
    if tinfo["valence"] > 0:
        UScol = "g"
    else:
        UScol = "r"

    tA = tinfo["tA"]
    tUS = tinfo["tUS"]
    ttest = tinfo["ttest"]

    if tinfo["type"] == "firstorder":
        plt.fill_between([tA,tA+cslen],[hmin,hmin],[hmax,hmax],color=Acol,alpha=0.2,linewidth=0)
        if tinfo["doC"]:
            plt.fill_between([ttest,ttest+cslen],[hmin,hmin],[hmax,hmax],color=Ccol,alpha=0.2,linewidth=0)
        else:
            plt.fill_between([ttest,ttest+cslen],[hmin,hmin],[hmax,hmax],color=Acol,alpha=0.2,linewidth=0)
        if tinfo["doUS"]:
            plt.fill_between([tUS,tUS+uslen],[hmin,hmin],[hmax,hmax],color=UScol,alpha=0.2,linewidth=0)
    elif tinfo["type"] == "secondorder":
        tA2 = tinfo["tA2"]
        tB = tinfo["tB"]
        plt.fill_between([tA,tA+cslen],[hmin,hmin],[hmax,hmax],color=Acol,alpha=0.2,linewidth=0)
        if tinfo["doA2"]:
            plt.fill_between([tA2,tA2+cslen],[hmin,hmin],[hmax,hmax],color=Acol,alpha=0.2,linewidth=0)
        if tinfo["doC"]:
            plt.fill_between([ttest,ttest+cslen],[hmin,hmin],[hmax,hmax],color=Ccol,alpha=0.2,linewidth=0)
        else:
            plt.fill_between([ttest,ttest+cslen],[hmin,hmin],[hmax,hmax],color=Bcol,alpha=0.2,linewidth=0)
        plt.fill_between([tB,tB+cslen],[hmin,hmin],[hmax,hmax],color=Bcol,alpha=0.2,linewidth=0)
        if tinfo["doUS"]:
            plt.fill_between([tUS,tUS+uslen],[hmin,hmin],[hmax,hmax],color=UScol,alpha=0.2,linewidth=0)
    elif tinfo["type"] == "extinction":
        tA2 = tinfo["tA2"]
        tUS2 = tinfo["tUS2"]
        if tinfo["doA"]:
            plt.fill_between([tA,tA+cslen],[hmin,hmin],[hmax,hmax],color=Acol,alpha=0.2,linewidth=0)
        if tinfo["doA2"]:
            plt.fill_between([tA2,tA2+cslen],[hmin,hmin],[hmax,hmax],color=Acol,alpha=0.2,linewidth=0)
        else:
            plt.fill_between([tA2,tA2+cslen],[hmin,hmin],[hmax,hmax],color=Bcol,alpha=0.2,linewidth=0)
        if tinfo["doUS2"]:
            plt.fill_between([tUS2,tUS2+uslen],[hmin,hmin],[hmax,hmax],color=UScol,alpha=0.2,linewidth=0)
        plt.fill_between([ttest,ttest+cslen],[hmin,hmin],[hmax,hmax],color=Acol,alpha=0.2,linewidth=0)
        if tinfo["doUS"]:
            plt.fill_between([tUS,tUS+uslen],[hmin,hmin],[hmax,hmax],color=UScol,alpha=0.2,linewidth=0)

def plottarg(r,rtarg,tinfo): #plot target valence
    tranges = (np.arange(5,50),np.arange(65,110),np.arange(125,180)) #time intervals to plot

    for trange in tranges:
        plt.plot(trange,r[trange],"gray")
        plt.plot(trange,rtarg[trange],"k")

    if tinfo["valence"] == 1:
        hmin = -.1
        hmax = 1.1
    else:
        hmin = -1.1
        hmax = 0.1

    plotfill(tinfo,hmin,hmax)
    plt.xlim(0,T)
    plt.xticks(())
    plt.yticks(())


def plotunits(r,tinfo):
    """Plot each neuron's activity as an offset trace over trial segments.

    Parameters
    ----------
    r : ndarray, shape (T, D)
        Activity over time for one batch item, typically the DAN activity.
    tinfo : dict
        Metadata for the trial, used by ``plotfill`` to shade stimulus and
        reinforcement periods.

    The function draws into the current Matplotlib axes and returns nothing.
    The x-axis positions remain in simulation steps so they line up with the
    event shading; tick labels are converted to seconds using the global ``dt``.
    """
    # Show the three task intervals and leave the gaps between them blank.
    tranges = (np.arange(5,50),np.arange(65,110),np.arange(125,180))

    # Vertically separate activity traces; 1.5 leaves visible space between
    # adjacent traces whose rectified activity is typically between 0 and 1.
    hdiff = 1.5
    count = 0
    trial_length, nb_neurons = np.shape(r)
    nb_neurons_plot = nb_neurons//2
    inds = np.arange(nb_neurons_plot)  # indices of neurons to plot
    for ind in inds:
        for trange in tranges:
            # Plot the same neuron across each displayed interval, with a
            # per-neuron vertical offset to avoid overlapping traces.
            plt.plot(trange,r[trange,ind]+hdiff*count,"k")
        count += 1

    # Shade the trial events behind all traces.
    hmax = len(inds)*hdiff
    hmin = 0
    plotfill(tinfo,hmin,hmax)

    # Hide the neuron-index scale, but label simulation times in seconds.
    plt.yticks(())
    settimeticks(trial_length)


def settimeticks(trial_length):
    """Label the x-axis of the current axes in seconds.

    x positions stay in simulation steps (so they line up with the event
    shading from ``plotfill``); only the tick labels are converted using the
    global ``dt``.
    """
    plt.xlim(0,trial_length)
    tick_interval_s = 20.
    tick_times_s = np.arange(0, trial_length*dt + 1e-9, tick_interval_s)
    tick_steps = tick_times_s / dt
    plt.xticks(tick_steps, [f"{time_s:g}" for time_s in tick_times_s])
    plt.xlabel("Time (s)")


def plotweightchanges(dw,tinfo,ax_abs,ax_cum):
    """Plot the total amount of KC-to-MBON plasticity over one trial.

    Parameters
    ----------
    dw : ndarray, shape (T, M, S)
        Weight change W(t+1) - W(t) for one batch item (``dwa[:,:,:,b]``).
    tinfo : dict
        Trial metadata used to shade stimulus and reinforcement periods.
    ax_abs, ax_cum : matplotlib Axes
        Axes for the per-step change and for its cumulative sum.

    ax_abs shows  A(t) = sum_ij |dW_ij(t)|, the total absolute change over all
    synapses (all MBONs i and KCs j) made at step t. Taking the absolute value
    before summing means depression and potentiation both count and cannot
    cancel. ax_cum shows its running sum over time, sum_{t' <= t} A(t'), the
    total amount of change so far in the trial. W is not reset at the activity
    resets (30 s, 60 s), so the full trial is plotted without gaps.

    Weights are dimensionless (they scale normalized KC rates into MBON input),
    so values are in arbitrary units (a.u.); one step is dt seconds.
    """
    abs_change = np.abs(dw).sum(axis=(1,2))  # (T,): sum over MBONs and KCs
    cum_change = np.cumsum(abs_change)       # (T,): running total over time
    trial_length = len(abs_change)
    steps = np.arange(trial_length)

    panels = (
        (ax_abs, abs_change, "Σ|ΔW| per step\n(a.u. / %g s)" % dt),
        (ax_cum, cum_change, "cumulative Σ|ΔW|\n(a.u.)"),
    )
    for ax, values, label in panels:
        plt.sca(ax)  # plotfill and settimeticks draw on the current axes
        top = 1.05*values.max() if values.max() > 0 else 1.
        plotfill(tinfo,0,top)
        ax.plot(steps,values,"k")
        ax.set_ylim(0,top)
        # Use scientific notation for the small per-step values.
        ax.ticklabel_format(axis="y",style="sci",scilimits=(-2,3))
        ax.set_ylabel(label,fontsize=8)
        settimeticks(trial_length)

# Below, added by Bruna
def realization_error_rates(trial_errors, paradigm, condition):
    """Error rate of each network realization (mean of its 0/1 trial errors) for one
    paradigm and network condition."""
    selected = trial_errors[(trial_errors["paradigm"] == paradigm) &
                            (trial_errors["network_condition"] == condition)]
    return selected.groupby("realization")["error"].mean()

def calculate_significance(trial_errors, paradigm, condition_a, condition_b):
    """Mann-Whitney U p-value comparing two network conditions within one paradigm.

    Trials from the same network are not independent, so errors are first averaged
    within each realization and the test is run on one error rate per network
    (the same statistics as eval.print_panel_statistics).
    """
    rates_a = realization_error_rates(trial_errors, paradigm, condition_a)
    rates_b = realization_error_rates(trial_errors, paradigm, condition_b)
    _, p_value = mannwhitneyu(rates_a, rates_b)
    return p_value

def p_value_to_stars(p_value):
    """Convert a p-value into the usual significance-star label."""
    if p_value < 0.001:
        return '***'
    if p_value < 0.01:
        return '**'
    if p_value < 0.05:
        return '*'
    return 'ns'

def add_significance_stars(ax, x1, x2, y, stars, bracket_height=0.02):
    """Draw a bracket between bar centres x1 and x2 at height y, labelled with stars."""
    ax.plot([x1, x1, x2, x2], [y, y + bracket_height, y + bracket_height, y], color="k", lw=1)
    ax.text((x1 + x2) / 2, y + bracket_height, stars, ha='center', va='bottom', fontsize=12)

def grouped_barplot(data, y, paradigms, conditions, ax=None, **barplot_kws):
    """Bar plot of column ``y`` with paradigms as the outer x level and network conditions
    as the inner level (hue). Extra keyword arguments go to sns.barplot.

    Returns (fig, ax, bar_center), where bar_center(paradigm_idx, condition) is the x
    position of one bar, used to place the significance brackets.
    """
    paradigms = list(paradigms)
    conditions = list(conditions)
    colors = ["#000000", "#FF0000", "#808080"]
    color_palette = {condition: color for condition, color in zip(conditions, colors)}

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.figure
    bar_width = 0.8  # seaborn's default total width of a group of hue bars
    sns.barplot(x="paradigm", y=y, hue="network_condition", data=data,
                order=paradigms, hue_order=conditions, width=bar_width, palette=color_palette,
                ax=ax, **barplot_kws)

    # With x=paradigm and hue=condition, paradigm i is centred at x=i and its hue bars are
    # spread evenly across bar_width.
    def bar_center(paradigm_idx, condition):
        hue_idx = conditions.index(condition)
        return paradigm_idx - bar_width / 2 + bar_width * (hue_idx + 0.5) / len(conditions)

    return fig, ax, bar_center

def add_significance_brackets(ax, bar_center, paradigms, conditions, reference_condition,
                               p_value, y_position, step, bracket_height=0.02):
    """In every paradigm, compare each non-reference condition to ``reference_condition``
    (default: the first entry of ``conditions``) and draw one bracket with stars per
    comparison, the lowest at ``y_position`` and the others stacked ``step`` apart.
    ``p_value(paradigm, condition_a, condition_b)`` returns the p-value of one comparison.
    """
    conditions = list(conditions)
    if reference_condition is None:
        reference_condition = conditions[0]
    others = [c for c in conditions if c != reference_condition]

    for paradigm_idx, paradigm in enumerate(paradigms):
        for level, other in enumerate(others):
            add_significance_stars(ax,
                                   bar_center(paradigm_idx, reference_condition),
                                   bar_center(paradigm_idx, other),
                                   y_position + level * step,
                                   p_value_to_stars(p_value(paradigm, reference_condition, other)),
                                   bracket_height=bracket_height)

def plot_test_error(trial_errors, paradigms, conditions, y_position=None, reference_condition=None,
                    title="Mean Test Errors by Paradigm and Network Condition", show=True, ax=None):
    """Bar plot of test error per paradigm and network condition, with significance stars.

    Each non-reference condition is compared to ``reference_condition`` (default: the first
    entry of ``conditions``) within every paradigm using a Mann-Whitney U test.
    ``y_position`` sets the height of the lowest bracket; by default it is placed just above
    the tallest bar. With ``show=False`` the figure is not displayed (e.g. to save it to a
    file); the figure is returned in both cases. If ``ax`` is given, the plot is drawn into
    that existing axes (e.g. one panel of a multi-panel figure) instead of a new figure.
    """
    fig, ax, bar_center = grouped_barplot(trial_errors, "error", paradigms, conditions, ax=ax)
    ax.set_title(title)

    if y_position is None:
        means = trial_errors.groupby(["paradigm", "network_condition"])["error"].mean()
        y_position = means.max() + 0.05
    step = 0.08  # vertical spacing between stacked brackets

    add_significance_brackets(
        ax, bar_center, paradigms, conditions, reference_condition,
        lambda paradigm, a, b: calculate_significance(trial_errors, paradigm, a, b),
        y_position, step)

    ax.set_ylim(top=y_position + len(conditions) * step + 0.05)
    if show:
        plt.show()
    return fig


