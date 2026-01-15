import os
from typing import Dict

import jax.numpy as jnp
import matplotlib
from absl import app, flags, logging
from ml_collections import config_flags
from tqdm import trange

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from agents import agents as agent_registry
from envs.env_utils import make_env_and_datasets
from utils.flax_utils import restore_agent
from utils.visualization import (
    build_state_combined_figure,
    get_action_visualization_spec,
)

FLAGS = flags.FLAGS

flags.DEFINE_string("dataset_path", None, "Path to the saved (s,a) dataset (.npz).")
flags.DEFINE_string(
    "output_dir", None, "Directory where per-state Q plots will be written."
)
flags.DEFINE_string(
    "env_name",
    None,
    "Environment name (must match the dataset) to instantiate the critic.",
)
flags.DEFINE_integer(
    "max_states", 128, "Maximum number of states to plot (starting from index 0)."
)
flags.DEFINE_integer(
    "inference_batch_size", 512, "Batch size when evaluating the critic."
)
flags.DEFINE_enum(
    "critic_value_reduce",
    "mean",
    ["mean", "min"],
    "How to aggregate ensemble Q outputs into a scalar.",
)
flags.DEFINE_enum(
    "color_mode",
    "q_value",
    ["q_value", "agent"],
    "How to color actions: 'q_value' colors by Q-value, 'agent' colors by agent/source.",
)
flags.DEFINE_bool(
    "group_markers_by_type",
    False,
    "If True, assign same marker shape to agents of same type.",
)
flags.DEFINE_bool(
    "show_selected_action",
    True,
    "If True, plot the selected action (from rejection sampling) as a larger marker.",
)
flags.DEFINE_integer("seed", 0, "Random seed used when instantiating the critic.")

config_flags.DEFINE_config_file(
    "critic_config",
    None,
    "Config file for the critic used to compute Q(s,a).",
    lock_config=False,
)
flags.DEFINE_string(
    "critic_ckpt", None, "Path (glob-friendly) to the critic checkpoint directory."
)
flags.DEFINE_integer("critic_epoch", None, "Checkpoint epoch/step for the critic.")


def _load_agent_entries(npz_handle) -> Dict[str, Dict[str, np.ndarray]]:
    """Group saved arrays by agent prefix (e.g., 'optimal_v2/...')."""
    entries: Dict[str, Dict[str, np.ndarray]] = {}
    for key in npz_handle.files:
        if key in ("observations", "state_indices", "dataset_actions"):
            continue
        if "/" not in key:
            entries[key] = {"actions": np.asarray(npz_handle[key])}
            continue
        agent, field = key.split("/", 1)
        entries.setdefault(agent, {})[field] = np.asarray(npz_handle[key])
    return entries


def _gather_sources_for_state(agent_entries, q_actions, candidate_q_actions, state_idx):
    """Collect per-agent candidate data for a single state."""
    sources = []
    for agent_name, entry in agent_entries.items():
        actions = np.asarray(entry["actions"])
        q_entry = q_actions[agent_name]

        # If agent has explicit candidates and selected_idx, use those
        if "candidates" in entry:
            candidates = np.asarray(entry["candidates"][state_idx], dtype=float)
            q_candidate_entry = candidate_q_actions.get(agent_name)
            if q_candidate_entry is None:
                raise ValueError(
                    f"Missing candidate Q-values for agent '{agent_name}'. "
                    "Ensure q_actions are computed for entry['candidates']."
                )
            q_values = np.asarray(q_candidate_entry[state_idx], dtype=float)
            selected_idx = int(entry["selected_idx"][state_idx])
        # If actions are 3D (N, K, action_dim), treat as candidates and select best
        elif actions.ndim == 3:
            candidates = np.asarray(actions[state_idx], dtype=float)
            q_values = np.asarray(q_entry[state_idx], dtype=float)
            selected_idx = int(np.argmax(q_values))
        # Single action - no candidates
        else:
            candidates = np.asarray(actions[state_idx], dtype=float)[None, ...]
            q_values = np.asarray([q_entry[state_idx]], dtype=float)
            selected_idx = None

        sources.append(
            dict(
                name=agent_name.replace("_", " "),
                candidates=candidates,
                q_values=q_values,
                selected_idx=selected_idx,
            )
        )
    return sources


def _aggregate_q_values(q_batch: np.ndarray) -> np.ndarray:
    """Aggregate ensemble Q outputs to scalars per sample."""

    if q_batch.ndim == 1:
        return q_batch

    if FLAGS.critic_value_reduce == "min":
        return q_batch.min(axis=0)
    return q_batch.mean(axis=0)


def _batched_critic_eval(critic_fn, observations, actions) -> np.ndarray:
    """Evaluate Q values in batches, returning a 1D array."""

    outputs = []
    total = observations.shape[0]
    start = 0
    while start < total:
        end = min(start + FLAGS.inference_batch_size, total)
        obs_batch = jnp.asarray(observations[start:end])
        act_batch = jnp.asarray(actions[start:end])
        q_values = critic_fn(obs_batch, actions=act_batch)
        q_values = np.asarray(q_values)
        outputs.append(_aggregate_q_values(q_values))
        start = end
    return np.concatenate(outputs, axis=0)


def _plot_state(index: int, values_by_source: Dict[str, np.ndarray], output_dir: str):
    """Create a scatter plot of Q(s,a) values for a single state."""

    if not values_by_source:
        logging.warning("No action targets provided for plotting.")
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    xticks = []
    for i, (name, values) in enumerate(values_by_source.items()):
        values = np.asarray(values).reshape(-1)
        xs = np.full(values.shape[0], i, dtype=float)
        ax.scatter(xs, values, label=name, alpha=0.7)
        xticks.append(name)

    ax.set_xticks(np.arange(len(values_by_source)))
    ax.set_xticklabels(xticks, rotation=25, ha="right")
    ax.set_ylabel("Q(s, a)")
    ax.set_title(f"State {index}")
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"state_{index:05d}.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main(_):
    if FLAGS.dataset_path is None:
        raise ValueError("--dataset_path must be provided.")
    if FLAGS.output_dir is None:
        raise ValueError("--output_dir must be provided.")
    if FLAGS.env_name is None:
        raise ValueError("--env_name must be provided.")
    if (
        FLAGS.critic_config is None
        or FLAGS.critic_ckpt is None
        or FLAGS.critic_epoch is None
    ):
        raise ValueError("critic_config, critic_ckpt, and critic_epoch are required.")

    logging.info("Loading dataset from %s", FLAGS.dataset_path)
    data = np.load(FLAGS.dataset_path, allow_pickle=True)
    observations = np.asarray(data["observations"])
    dataset_actions = (
        np.asarray(data["dataset_actions"]) if "dataset_actions" in data.files else None
    )
    agent_entries = _load_agent_entries(data)

    num_states = observations.shape[0]
    max_states = min(num_states, FLAGS.max_states)
    if max_states < num_states:
        logging.info(
            "Plotting first %d of %d states present in dataset.", max_states, num_states
        )

    _, _, train_dataset, _ = make_env_and_datasets(FLAGS.env_name)

    # load critic
    example_batch = train_dataset.sample(1)
    critic_name = FLAGS.critic_config["agent_name"]
    critic_agent = agent_registry[critic_name].create(
        FLAGS.seed,
        example_batch["observations"],
        example_batch["actions"],
        FLAGS.critic_config,
    )
    critic_agent = restore_agent(critic_agent, FLAGS.critic_ckpt, FLAGS.critic_epoch)

    if hasattr(critic_agent, "network"):
        critic_fn = critic_agent.network.select("critic")
    elif hasattr(critic_agent, "critic"):
        critic_fn = critic_agent.critic
    else:
        raise AttributeError(
            "Unable to locate a critic callable. Expected `network.select('critic')` "
            "or `.critic` attribute on the loaded agent."
        )
    print("loaded critic from", FLAGS.critic_ckpt, "at epoch", FLAGS.critic_epoch)

    # evaluate critic on all actions
    print("evaluating critic on all actions")
    q_actions = {}
    candidate_q_actions = {}
    for key, entry in agent_entries.items():
        actions = np.asarray(entry["actions"])
        if actions.ndim == 3:
            n, k, dim = actions.shape
            obs_rep = np.repeat(observations, k, axis=0)
            flat_actions = actions.reshape(n * k, dim)
            q_flat = _batched_critic_eval(critic_fn, obs_rep, flat_actions)
            q_actions[key] = q_flat.reshape(n, k)
        elif actions.ndim == 2:
            q_actions[key] = _batched_critic_eval(critic_fn, observations, actions)
        else:
            raise ValueError(
                f"Unsupported action array shape for {key}: {actions.shape}"
            )
        if "candidates" in entry:
            candidates = np.asarray(entry["candidates"])
            n, k, dim = candidates.shape
            obs_rep = np.repeat(observations, k, axis=0)
            flat_candidates = candidates.reshape(n * k, dim)
            q_candidate_flat = _batched_critic_eval(critic_fn, obs_rep, flat_candidates)
            candidate_q_actions[key] = q_candidate_flat.reshape(n, k)
    q_dataset_actions = None
    if dataset_actions is not None:
        q_dataset_actions = _batched_critic_eval(
            critic_fn, observations, dataset_actions
        )
    if not agent_entries:
        raise ValueError("No agent entries found in dataset for visualization.")

    sample_key = next(iter(agent_entries))
    sample_dim = agent_entries[sample_key]["actions"].shape[-1]
    spec = get_action_visualization_spec(FLAGS.env_name, sample_dim)
    multi_fig_dir = os.path.join(FLAGS.output_dir, "figs_combined")
    os.makedirs(multi_fig_dir, exist_ok=True)

    for idx in trange(max_states, desc="States", dynamic_ncols=True):
        # 1) Save the legacy scatter plot (Q vs source) as PNG.
        values_by_source = {k: q[idx] for k, q in q_actions.items()}
        if q_dataset_actions is not None:
            values_by_source["dataset action"] = q_dataset_actions[idx]
        _plot_state(idx, values_by_source, FLAGS.output_dir)
        # 2) Gather per-source candidate info for the combined HTML figure.
        sources = _gather_sources_for_state(
            agent_entries, q_actions, candidate_q_actions, idx
        )
        if dataset_actions is not None and q_dataset_actions is not None:
            sources.append(
                dict(
                    name="dataset action",
                    candidates=np.asarray(dataset_actions[idx], dtype=float)[None, ...],
                    q_values=np.asarray([q_dataset_actions[idx]], dtype=float),
                    selected_idx=None,
                )
            )
        if sources:
            # Build one HTML figure that includes all 3D triplets + per-dim plots.
            logging.info(
                "Building figure with color_mode=%s, show_selected_action=%s, group_markers_by_type=%s",
                FLAGS.color_mode,
                FLAGS.show_selected_action,
                FLAGS.group_markers_by_type,
            )
            combined_fig = build_state_combined_figure(
                sources,
                dim_labels=spec["dim_labels"],
                dim_triplets=spec["dim_triplets"],
            )
            if combined_fig is not None:
                fig_path = os.path.join(
                    multi_fig_dir,
                    f"state_{idx:05d}.html",
                )
                combined_fig.write_html(fig_path, include_plotlyjs="cdn")

    logging.info(
        "Saved %d plots with action sources: %s",
        max_states,
        ", ".join(sorted(q_actions.keys())),
    )


if __name__ == "__main__":
    flags.mark_flag_as_required("dataset_path")
    flags.mark_flag_as_required("output_dir")
    flags.mark_flag_as_required("env_name")
    app.run(main)
