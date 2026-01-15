import json
import os
from typing import Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from absl import app, flags, logging
from agents import agents as agent_registry
from envs.env_utils import make_env_and_datasets
from ml_collections import config_flags
from utils.evaluation import _prepare_actor
from utils.flax_utils import restore_agent

FLAGS = flags.FLAGS

flags.DEFINE_string("env_name", None, "Environment name used to load datasets.")
flags.DEFINE_integer(
    "num_states",
    1024,
    "Number of states to sample from the offline dataset. Use <= dataset size.",
)
flags.DEFINE_integer(
    "inference_batch_size", 512, "Batch size used when running policy inference."
)
flags.DEFINE_integer("seed", 0, "Random seed for sampling and inference.")
flags.DEFINE_string(
    "output_path", None, "Output path (.npz) for the serialized (s, a) dataset."
)

# Agent flags (required)
config_flags.DEFINE_config_file(
    "agent_config", None, "Config file for the agent.", lock_config=False
)
flags.DEFINE_string(
    "agent_ckpt", None, "Path (glob-friendly) to the agent checkpoint directory."
)
flags.DEFINE_integer("agent_epoch", None, "Checkpoint epoch/step for the agent.")
flags.DEFINE_string("agent_name", None, "Display name for the agent in output.")

# Optional critic flags (for rejection sampling)
config_flags.DEFINE_config_file(
    "critic_config",
    None,
    "Config file for the critic used during rejection sampling.",
    lock_config=False,
)
flags.DEFINE_string(
    "critic_ckpt", None, "Path (glob-friendly) to the critic checkpoint directory."
)
flags.DEFINE_integer("critic_epoch", None, "Checkpoint epoch/step for the critic.")

# Optional agent hyperparameters
flags.DEFINE_float("temperature", None, "Sampling temperature for agent.")
flags.DEFINE_integer(
    "rejection_sampling",
    1,
    "Best-of-K candidates for rejection sampling. If > 1, requires critic.",
)


def _load_agent(
    *,
    config,
    ckpt_path: str,
    ckpt_epoch: int,
    ex_batch: Dict[str, np.ndarray],
    seed: int,
) -> object:
    """Instantiate and restore an agent."""
    agent_name = config["agent_name"]
    agent_cls = agent_registry[agent_name]
    agent = agent_cls.create(
        seed,
        ex_batch["observations"],
        ex_batch["actions"],
        config,
    )
    agent = restore_agent(agent, ckpt_path, ckpt_epoch)
    logging.info(
        "Restored agent '%s' from %s @ epoch %s",
        agent_name,
        ckpt_path,
        ckpt_epoch,
    )
    return agent


def _batched_policy_eval(
    policy_fn: Callable[[jnp.ndarray, jax.random.PRNGKey], jnp.ndarray],
    observations: np.ndarray,
    batch_size: int,
    rng: jax.Array,
    return_diagnostics: bool = False,
) -> Tuple[np.ndarray, jax.Array]:
    """Run a policy function over all observations in batches."""

    outputs = []
    diagnostics = [] if return_diagnostics else None
    num = observations.shape[0]
    start = 0
    while start < num:
        end = min(start + batch_size, num)
        rng, subkey = jax.random.split(rng)
        obs_batch = jnp.asarray(observations[start:end])
        result = policy_fn(obs_batch, subkey)
        if return_diagnostics:
            actions_batch, diag_batch = result
            outputs.append(np.asarray(actions_batch))
            diagnostics.append({k: np.asarray(v) for k, v in diag_batch.items()})
        else:
            outputs.append(np.asarray(result))
        start = end

    outputs = np.concatenate(outputs, axis=0)
    if return_diagnostics:
        merged = {
            k: np.concatenate([d[k] for d in diagnostics], axis=0)
            for k in diagnostics[0]
        }
        return outputs, merged, rng
    return outputs, rng


def _collect_actions(
    observations: np.ndarray,
    batch_size: int,
    rng: jax.Array,
    *,
    agent,
    agent_name: str,
    critic_fn: Optional[Callable] = None,
    temperature: Optional[float] = None,
    rejection_sampling: int = 1,
) -> Tuple[Dict, jax.Array]:
    """Collect actions from a single agent."""

    if rejection_sampling > 1:
        if critic_fn is None and FLAGS.agent_name == "bc":
            raise ValueError(
                "bc rejection_sampling > 1 requires critic_fn to be provided."
            )
        logging.info(
            "Sampling actions with rejection sampling (k=%d).", rejection_sampling
        )

        def sampler_with_rs(obs, key):
            if FLAGS.agent_config.agent_name == "bc":
                actions, diagnostics = agent.sample_actions(
                    obs,
                    seed=key,
                    rejection_sampling=rejection_sampling,
                    critic_fn=critic_fn,
                    return_candidates=True,
                )
                return actions, diagnostics
            else:
                # Pass temperature parameter for agents that support it
                sample_kwargs = {
                    "seed": key,
                    "rejection_sampling": rejection_sampling,
                    "return_candidates": True,
                }
                if temperature is not None:
                    sample_kwargs["temperature"] = temperature
                actions, diagnostics = agent.sample_actions(obs, **sample_kwargs)
                return actions, diagnostics

        actions, diagnostics, rng = _batched_policy_eval(
            sampler_with_rs,
            observations,
            batch_size,
            rng,
            return_diagnostics=True,
        )
        entry = {"actions": actions}
        if diagnostics is not None:
            entry.update(
                dict(
                    candidates=diagnostics["candidates"],
                    q_values=diagnostics["q_values"],
                    selected_idx=diagnostics["selected_idx"],
                )
            )
        return {agent_name: entry}, rng
    else:
        # Single action sampling
        actor = _prepare_actor(
            agent,
            temperature=temperature if temperature is not None else 0.0,
            rejection_sampling=1,
        )

        def sampler(obs, key):
            return actor(observations=obs)

        actions, rng = _batched_policy_eval(sampler, observations, batch_size, rng)
        return {agent_name: {"actions": actions}}, rng


def main(_):
    if FLAGS.env_name is None:
        raise ValueError("--env_name must be provided.")
    if FLAGS.output_path is None:
        raise ValueError("--output_path must be provided.")
    if FLAGS.agent_config is None:
        raise ValueError("--agent_config must be provided.")
    if FLAGS.agent_ckpt is None:
        raise ValueError("--agent_ckpt must be provided.")
    if FLAGS.agent_epoch is None:
        raise ValueError("--agent_epoch must be provided.")
    if FLAGS.agent_name is None:
        raise ValueError("--agent_name must be provided.")

    os.makedirs(os.path.dirname(os.path.abspath(FLAGS.output_path)), exist_ok=True)

    logging.info("Loading environment %s", FLAGS.env_name)
    _, _, train_dataset, _ = make_env_and_datasets(FLAGS.env_name)

    num_available = train_dataset.size
    num_states = min(FLAGS.num_states, num_available)
    if num_states < FLAGS.num_states:
        logging.warning(
            "Requested %d states but dataset only has %d. Using %d.",
            FLAGS.num_states,
            num_available,
            num_states,
        )

    rng = jax.random.PRNGKey(FLAGS.seed)
    np.random.seed(FLAGS.seed)
    # Use JAX RNG for deterministic state sampling across all runs
    rng, state_rng = jax.random.split(rng)
    state_indices = jax.random.randint(state_rng, (num_states,), 0, train_dataset.size)
    state_indices = np.asarray(state_indices)
    observations = np.asarray(train_dataset["observations"][state_indices])
    dataset_actions = np.asarray(train_dataset["actions"][state_indices])
    example_batch = train_dataset.sample(1)

    # Load agent
    agent = _load_agent(
        config=FLAGS.agent_config,
        ckpt_path=FLAGS.agent_ckpt,
        ckpt_epoch=FLAGS.agent_epoch,
        ex_batch=example_batch,
        seed=FLAGS.seed,
    )

    # Load critic if provided
    critic_fn = None
    if (
        FLAGS.critic_config is not None
        and FLAGS.critic_ckpt is not None
        and FLAGS.critic_epoch is not None
    ):
        critic_agent = _load_agent(
            config=FLAGS.critic_config,
            ckpt_path=FLAGS.critic_ckpt,
            ckpt_epoch=FLAGS.critic_epoch,
            ex_batch=example_batch,
            seed=FLAGS.seed + 1,
        )
        if hasattr(critic_agent, "network"):
            critic_fn = critic_agent.network.select("critic")
        elif hasattr(critic_agent, "critic"):
            critic_fn = critic_agent.critic
        else:
            raise AttributeError(
                "Unable to locate a critic callable. Expected `network.select('critic')` "
                "or `.critic` attribute on the loaded critic agent."
            )

    # Collect actions
    action_dict, rng = _collect_actions(
        observations,
        FLAGS.inference_batch_size,
        rng,
        agent=agent,
        agent_name=FLAGS.agent_name,
        critic_fn=critic_fn,
        temperature=FLAGS.temperature,
        rejection_sampling=FLAGS.rejection_sampling,
    )

    # Save results
    save_dict = {
        "observations": observations,
        "state_indices": state_indices,
        "dataset_actions": dataset_actions,
    }
    for name, payload in action_dict.items():
        base_key = name.replace(" ", "_")
        save_dict[f"{base_key}/actions"] = payload["actions"]
        if "candidates" in payload:
            save_dict[f"{base_key}/candidates"] = payload["candidates"]
        if "q_values" in payload:
            save_dict[f"{base_key}/q_values"] = payload["q_values"]
        if "selected_idx" in payload:
            save_dict[f"{base_key}/selected_idx"] = payload["selected_idx"]

    output_path = FLAGS.output_path
    if not output_path.endswith(".npz"):
        output_path = f"{output_path}.npz"

    logging.info("Saving (s,a) dataset to %s", output_path)
    np.savez_compressed(output_path, **save_dict)

    metadata = {
        "env_name": FLAGS.env_name,
        "num_states": int(num_states),
        "state_indices": state_indices.tolist(),
        "available_actions": sorted(action_dict.keys()),
        "agent_name": FLAGS.agent_name,
    }
    meta_path = output_path.replace(".npz", "_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logging.info("Metadata written to %s", meta_path)


if __name__ == "__main__":
    flags.mark_flag_as_required("env_name")
    flags.mark_flag_as_required("output_path")
    flags.mark_flag_as_required("agent_config")
    flags.mark_flag_as_required("agent_ckpt")
    flags.mark_flag_as_required("agent_epoch")
    flags.mark_flag_as_required("agent_name")
    app.run(main)
