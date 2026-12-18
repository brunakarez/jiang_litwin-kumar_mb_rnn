import numpy as np
import torch

import paths
import training_config as config

batch_size = 4
seed = 3
rtol = 1e-4


def run_model(batch_size=batch_size, seed=seed):
    """Simulate one batch of trials with runmodel.py and return its namespace.

    Parameters
    ----------
    - batch_size : int
        Number of trials simulated in parallel.
    - seed : int
        Seed for the network parameters and the trials.

    Returns
    -------
    - scope : dict
        Variables created by definemodel.py, gentrials.py and runmodel.py,
        including energy_cost, dwa, wa and w.
    """
    scope = {"dostdp": True, "norecur": False, "firstorder_only": False}
    np.random.seed(seed)
    torch.manual_seed(seed)
    exec(open(paths.scripts / "definemodel.py").read(), scope)
    exec(open(paths.scripts / "gentrials.py").read(), scope)
    probs = config.make_trial_probabilities(("secondorder", "extinction"))
    scope["B"] = batch_size
    scope["s0"], scope["u0"], scope["rtarg0"], scope["tinfo"] = scope["genrandtrials"](batch_size, probs)
    (scope["m0"], scope["d0"], scope["o0"], scope["w0"],
     scope["sbar0"], scope["dastdpbar0"]) = scope["geninitialcond"](batch_size)
    exec(open(paths.scripts / "runmodel.py").read(), scope)
    return scope


def check_energy_cost_is_positive(scope):
    """The batch contains plasticity, so the energy cost is not trivially zero."""
    energy_cost = scope["energy_cost"].item()
    assert energy_cost > 0, energy_cost


def check_energy_cost_matches_dwa(scope):
    """energy_cost equals sum_t sum_ij sum_b |dwa[t, i, j, b]|."""
    energy_cost = scope["energy_cost"].item()
    expected = np.abs(scope["dwa"]).astype(np.float64).sum()
    assert np.isclose(energy_cost, expected, rtol=rtol), (energy_cost, expected)


def check_energy_cost_matches_weight_history(scope):
    """energy_cost equals sum_t sum_ij sum_b |W_ij(t+1) - W_ij(t)|, from the recorded weights."""
    energy_cost = scope["energy_cost"].item()
    w_final = scope["w"].detach().numpy().astype(np.float64)
    weights = np.concatenate([scope["wa"], w_final[np.newaxis]], axis=0)
    dw = np.diff(weights, axis=0)
    assert dw.shape == scope["dwa"].shape, (dw.shape, scope["dwa"].shape)
    expected = np.abs(dw).sum()
    assert np.isclose(energy_cost, expected, rtol=rtol), (energy_cost, expected)


def check_energy_cost_is_triple_sum(scope):
    """energy_cost equals the sum over t, then over trials b, then over synapses (i, j)."""
    energy_cost = scope["energy_cost"].item()
    dwa = scope["dwa"].astype(np.float64)
    T, M, S, B = dwa.shape
    expected = 0.0
    for t in range(T):
        for b in range(B):
            for i in range(M):
                for j in range(S):
                    expected += abs(dwa[t, i, j, b])
    assert np.isclose(energy_cost, expected, rtol=rtol), (energy_cost, expected)


def check_loss_energy_is_mean_per_trial(scope):
    """beta_energy * energy_cost / B equals beta_energy times the mean over trials of sum_t sum_ij |dW_ij(t)|."""
    B = scope["B"]
    loss_energy = config.beta_energy * scope["energy_cost"].item() / B
    per_trial = np.abs(scope["dwa"]).astype(np.float64).sum(axis=(0, 1, 2))
    assert per_trial.shape == (B,), per_trial.shape
    expected = config.beta_energy * per_trial.mean()
    assert np.isclose(loss_energy, expected, rtol=rtol), (loss_energy, expected)


def check_energy_cost_is_differentiable(scope):
    """energy_cost is part of the autograd graph and has a gradient with respect to the trained parameters."""
    assert scope["energy_cost"].requires_grad
    gradients = torch.autograd.grad(scope["energy_cost"].sum(), scope["train_vars"],
                                    retain_graph=True, allow_unused=True)
    assert any(g is not None and g.abs().sum() > 0 for g in gradients)


def run_energy_cost_checks(batch_size=batch_size, seed=seed):
    """Run every check on one simulated batch and print the result of each.

    Returns
    -------
    - passed : bool
        True if every check passed.
    """
    scope = run_model(batch_size, seed)
    checks = (
        check_energy_cost_is_positive,
        check_energy_cost_matches_dwa,
        check_energy_cost_matches_weight_history,
        check_energy_cost_is_triple_sum,
        check_loss_energy_is_mean_per_trial,
        check_energy_cost_is_differentiable,
    )
    n_failed = 0
    for check in checks:
        try:
            check(scope)
            print(f"PASS  {check.__name__}")
        except AssertionError as error:
            n_failed += 1
            print(f"FAIL  {check.__name__}: {error}")
    print(f"{len(checks) - n_failed}/{len(checks)} checks passed")
    return n_failed == 0


if __name__ == "__main__":
    raise SystemExit(0 if run_energy_cost_checks() else 1)
