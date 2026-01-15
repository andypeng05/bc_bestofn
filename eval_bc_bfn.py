import json
import os
import time
from functools import partial

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import wandb
from absl import app, flags
from agents import agents
from envs.env_utils import make_env_and_datasets
from ml_collections import config_flags
from utils.evaluation import rollout
from utils.flax_utils import restore_agent
from utils.log_utils import get_wandb_video, log_candidate_visualizations, setup_wandb

FLAGS = flags.FLAGS


@partial(jax.jit, static_argnames=["action_dim", "k", "critic_fn"])
def _sample_random_actions_jit(observations, seed, action_dim, k, critic_fn):
    """JIT-compiled core logic for sampling random actions with rejection sampling."""
    batch_size = observations.shape[0]

    key, _ = jax.random.split(seed)
    candidates = jax.random.uniform(
        key,
        shape=(batch_size, k, action_dim),
        minval=-1.0,
        maxval=1.0,
    )

    if k > 1 and critic_fn is not None:
        expanded_obs = jnp.repeat(observations, k, axis=0)
        flat_candidates = candidates.reshape((-1, action_dim))
        q_values = critic_fn(expanded_obs, flat_candidates)
        if q_values.ndim > 1:
            q_values = jnp.min(q_values, axis=0)
        q_values = q_values.reshape((batch_size, k))
        best_idx = jnp.argmax(q_values, axis=1)
        best_actions = candidates[jnp.arange(batch_size), best_idx]
        return best_actions, candidates, q_values, best_idx
    else:
        best_actions = candidates[:, 0]
        # Return dummy values for q_values and best_idx when not using critic
        return best_actions, candidates, None, None


class RandomUniformAgent:
    """Agent that samples uniform random actions and optionally picks the best via critic scores."""

    is_random_uniform_agent = True

    def __init__(self, action_dim):
        self.action_dim = action_dim

    def sample_actions(
        self,
        observations,
        *,
        seed,
        rejection_sampling=1,
        critic_fn=None,
        return_candidates=False,
        **unused_kwargs,
    ):
        if seed is None:
            seed = jax.random.PRNGKey(np.random.randint(0, 2**32))
        has_batch_dim = observations.ndim >= 2
        obs_jnp = (
            jnp.asarray(observations)
            if has_batch_dim
            else jnp.expand_dims(jnp.asarray(observations), axis=0)
        )
        k = max(1, int(rejection_sampling))

        best_actions, candidates, q_values, best_idx = _sample_random_actions_jit(
            obs_jnp, seed, self.action_dim, k, critic_fn
        )

        best_actions = np.asarray(best_actions)
        if return_candidates:
            diag = dict(
                candidates=np.asarray(candidates),
                q_values=np.asarray(q_values) if q_values is not None else None,
                selected_idx=np.asarray(best_idx)
                if best_idx is not None
                else np.zeros(best_actions.shape[0], dtype=np.int32),
            )
            return (
                best_actions if has_batch_dim else best_actions[0],
                diag,
            )
        return best_actions if has_batch_dim else best_actions[0]


# General
flags.DEFINE_boolean("debug", False, "Whether to run in debug mode.")
flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_string("env_name", "cube-double-play-singletask-v0", "Environment name.")
flags.DEFINE_integer("eval_episodes", 10, "Number of evaluation episodes.")
flags.DEFINE_integer("eval_batch_size", 1, "Evaluation batch size (vectorized).")
flags.DEFINE_integer(
    "video_episodes", 0, "Number of video episodes to save (0 to disable)."
)
flags.DEFINE_integer("video_frame_skip", 3, "Frame skip for saved videos.")
flags.DEFINE_integer("frame_stack", None, "Number of frames to stack.")
flags.DEFINE_float("p_aug", None, "Probability of applying image augmentation.")

# BC to evaluate
config_flags.DEFINE_config_file("bc_config", "agents/bc.py", lock_config=False)
flags.DEFINE_string("bc_path", None, "Path to BC checkpoint directory (root of run).")
flags.DEFINE_integer("bc_epoch", None, "Epoch/step to restore the BC policy.")
flags.DEFINE_boolean(
    "use_random_uniform_policy",
    False,
    "If true, ignore BC checkpoints and act with uniform random actions (best-of-K via rejection sampling).",
)

# Expert critic for rejection sampling
config_flags.DEFINE_config_file("critic_config", "agents/fql.py", lock_config=False)
flags.DEFINE_string(
    "critic_path", None, "Path to expert critic checkpoint directory (root of run)."
)
flags.DEFINE_integer("critic_epoch", None, "Epoch/step to restore the expert critic.")
flags.DEFINE_list(
    "rejection_sampling",
    [32],
    "Number of candidates for best-of-k (set to 1 to disable).",
)

# Output
flags.DEFINE_string(
    "out_json", None, "Optional path to write JSON with evaluation results."
)
flags.DEFINE_string("wandb_project", "bfn_experiments", "Wandb project name.")
flags.DEFINE_string("wandb_run_group", "BC_BFN_Eval", "Wandb run group.")
flags.DEFINE_boolean("wandb_offline", False, "Whether to run wandb in offline mode.")
flags.DEFINE_boolean("wandb_log_code", True, "Whether to log code to wandb.")


def main(_):
    np.random.seed(FLAGS.seed)
    timestamp = time.strftime("%m%d_%H%M")
    run_name = f"EVAL_BC_BFN_{FLAGS.env_name}_seed{FLAGS.seed:02d}_{timestamp}"

    # Init W&B
    setup_wandb(
        project=FLAGS.wandb_project,
        group=FLAGS.wandb_run_group,
        name=run_name,
        mode="disabled"
        if FLAGS.debug
        else ("offline" if FLAGS.wandb_offline else "online"),
        log_code=FLAGS.wandb_log_code,
    )

    # Build envs/datasets (dataset only needed for shapes)
    env, eval_env, train_dataset, _ = make_env_and_datasets(
        FLAGS.env_name, frame_stack=FLAGS.frame_stack
    )
    if FLAGS.eval_batch_size > 1:
        assert (
            FLAGS.eval_episodes % FLAGS.eval_batch_size == 0
        ), "eval_episodes must be divisible by eval_batch_size"
        env_fns = [
            lambda: make_env_and_datasets(
                FLAGS.env_name, frame_stack=FLAGS.frame_stack
            )[1]
            for _ in range(FLAGS.eval_batch_size)
        ]
        venv = gym.vector.AsyncVectorEnv(env_fns)
    else:
        venv = None

    # Set dataset augmentation parameters for completeness (not used in eval)
    for dataset in [train_dataset]:
        if dataset is not None:
            dataset.p_aug = FLAGS.p_aug
            dataset.frame_stack = FLAGS.frame_stack

    # Create policy to evaluate (either BC checkpoint or random uniform agent)
    ex = train_dataset.sample(1)
    action_dim = ex["actions"].shape[-1]
    if FLAGS.use_random_uniform_policy:
        bc_agent = RandomUniformAgent(action_dim)
        print(f"Using uniform random policy with action_dim={action_dim}")
    else:
        bc_agent = agents[FLAGS.bc_config["agent_name"]].create(
            FLAGS.seed,
            ex["observations"],
            ex["actions"],
            FLAGS.bc_config,
        )
        assert (
            FLAGS.bc_path is not None and FLAGS.bc_epoch is not None
        ), "bc_path and bc_epoch are required"
        bc_agent = restore_agent(bc_agent, FLAGS.bc_path, FLAGS.bc_epoch)
        print(f"Restored BC policy from {FLAGS.bc_path} at epoch {FLAGS.bc_epoch}")

    # Create and restore expert critic (callable)
    critic_fn = None
    if FLAGS.critic_path is not None and FLAGS.critic_epoch is not None:
        critic_agent = agents[FLAGS.critic_config["agent_name"]].create(
            FLAGS.seed + 1,
            ex["observations"],
            ex["actions"],
            FLAGS.critic_config,
        )
        critic_agent = restore_agent(
            critic_agent, FLAGS.critic_path, FLAGS.critic_epoch
        )
        critic_fn = critic_agent.network.select("critic")
        print(
            f"Restored expert critic from {FLAGS.critic_path} at epoch {FLAGS.critic_epoch}"
        )

    # Define custom step metric for evaluation results (allows step 0)
    wandb.define_metric("eval_step")

    # Evaluate: RS=1 (baseline) and RS=K (if critic present and K>1)
    results = {}
    for rs in FLAGS.rejection_sampling:
        rs = int(rs)
        print(f"Evaluating BC with rejection sampling={rs}...")
        if rs > 1:
            assert (
                critic_fn is not None
            ), "Critic function must be provided for BC agent with rejection sampling"
        stats, trajs, render_list = rollout(
            agent=bc_agent,
            env=eval_env,
            venv=venv,
            num_eval_episodes=FLAGS.eval_episodes,
            num_video_episodes=FLAGS.video_episodes,
            video_frame_skip=FLAGS.video_frame_skip,
            rejection_sampling=rs,
            critic_fn=critic_fn if rs > 1 else None,
            log_action_candidates=True if rs > 1 else False,
        )
        candidate_logs = stats.pop("candidate_logs", None)
        if candidate_logs:
            log_candidate_visualizations(candidate_logs)
        results[f"evaluation/RS={rs}"] = {k: float(v) for k, v in stats.items()}

        # Log evaluation metrics to both summary and metrics table at step 0
        eval_metrics = {}
        for key, value in stats.items():
            metric_key = f"evaluation/RS={rs}/{key}"
            # Define metric with custom step metric if not already defined
            wandb.define_metric(metric_key, step_metric="eval_step")
            wandb.summary[metric_key] = float(value)
            eval_metrics[metric_key] = float(value)

        # Log to metrics table at step 0 using custom step metric
        wandb.log({**eval_metrics, "eval_step": 0})

        # Add video if available and log separately
        print(
            f"Video episodes requested: {FLAGS.video_episodes}, Renders captured: {len(render_list)}"
        )
        if FLAGS.video_episodes > 0 and render_list:
            flattened = [
                np.array(frames, copy=False)
                for frames in render_list
                if len(frames) > 0
            ]
            if flattened:
                first_shape = flattened[0].shape
                print(
                    f"Creating video from {len(flattened)} renders, first render shape: {first_shape}"
                )
                video = get_wandb_video(renders=flattened)
                wandb.log({f"video/RS={rs}": video})
                print("Video added to wandb logs")
            else:
                print("No non-empty renders available; skipping video upload.")

    wandb.finish()


if __name__ == "__main__":
    app.run(main)
