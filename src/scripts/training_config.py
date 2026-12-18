"""Shared training and evaluation settings for conditioning tasks."""
## Save configuration
run_stamp_format = "%y%m%d_%H%M%S"

## Trial settings
trial_types = ("firstorder", "secondorder", "extinction")
valid_trial_probability = 0.5
dt = .5 #timestep
T = int(100/dt) #trial length
resettimes = [int(30/dt),int(60/dt)]

## Training settings
training_batch_size = 30
alpha_da = 0.01
learning_rate = 0.001
firstorder_training_epochs = 2000
associative_training_epochs = 5000

# If True, saves sum_i,j | W_{ij}(t+1) - W_{ij}(t)|, shape (T, n_test_trials) = (200, 50)
evaluation_save_dw_summary = True
beta_energy = 1 # scaling factor for energy cost in loss function
compute_loss_energy = True
store_loss_energy = True

## Evaluation settings
evaluation_realizations = 20
evaluation_trials_per_realization = 50
evaluation_error_types = ("all_or_none", "average", "relative_tolerance", "author_rule")
evaluation_error_type = "author_rule"
evaluation_error_threshold = 0.2
evaluation_valid_trial_probability = 1.0 # Fraction of valid trials among the TEST trials (=1.0 in paper)
# If True, eval.py loads the optimized networks saved in the most recent
# src/results/train_<stamp>/ folder instead of retraining them 
evaluation_load_checkpoints = True
# Plot configuration of evaluation trials
plot_eval = True
plot_eval_realizations = (0,)

def make_trial_probabilities(selected_trial_types):
    """Return a trial-sampling distribution for the selected task types."""
    selected = tuple(selected_trial_types)
    if not selected:
        raise ValueError("At least one trial type must be selected.")
    if len(set(selected)) != len(selected):
        raise ValueError("Trial types must not be repeated.")

    unknown_types = set(selected) - set(trial_types)
    if unknown_types:
        raise ValueError(f"Unknown trial types: {sorted(unknown_types)}")

    probability_per_type = 1.0 / len(selected)
    return {
        "valid": valid_trial_probability,
        **{
            trial_type: probability_per_type if trial_type in selected else 0.0
            for trial_type in trial_types
        },
    }


def get_training_settings(firstorder_only):
    """Return the default epoch count and trial distribution for training."""
    if firstorder_only:
        return {
            "n_epochs": firstorder_training_epochs,
            "probs": make_trial_probabilities(("firstorder",)),
        }

    return {
        "n_epochs": associative_training_epochs,
        "probs": make_trial_probabilities(("secondorder", "extinction")),
    }
