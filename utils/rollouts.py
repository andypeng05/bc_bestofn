import os
import pickle

import jax
import numpy as np
import tqdm
from utils.evaluation import _prepare_actor


def copy_tree(tree):
    return jax.tree_util.tree_map(lambda x: np.array(x, copy=True), tree)


def stack_trees(tree_list):
    return jax.tree_util.tree_map(lambda *xs: np.stack(xs, axis=0), *tree_list)


def collect_teacher_rollouts(
    env, teacher_actor_fn, num_transitions, action_clip_eps=1e-5
):
    """Collect on-policy transitions from a teacher actor."""
    if num_transitions <= 0:
        return None

    observations = []
    next_observations = []
    actions = []
    rewards = []
    terminals = []

    obs, _ = env.reset()
    episodes_collected = 0
    transitions_collected = 0

    pbar = tqdm.tqdm(
        total=num_transitions,
        desc="Collecting transitions",
        unit="trans",
        dynamic_ncols=True,
    )

    while transitions_collected < num_transitions:
        batched_obs = jax.tree_util.tree_map(lambda x: x[None], obs)
        teacher_output = teacher_actor_fn(observations=batched_obs)
        teacher_action = (
            teacher_output[0] if isinstance(teacher_output, tuple) else teacher_output
        )
        action = np.asarray(teacher_action)[0]
        action = np.clip(action, -1 + action_clip_eps, 1 - action_clip_eps)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)

        observations.append(copy_tree(obs))
        next_observations.append(copy_tree(next_obs))
        actions.append(np.array(action, copy=True))
        rewards.append(np.array(reward, dtype=np.float32))
        terminals.append(np.array(1.0 if done else 0.0, dtype=np.float32))

        transitions_collected += 1
        if done:
            episodes_collected += 1
            obs, _ = env.reset()

        pbar.update(1)
        pbar.set_postfix({"episodes": episodes_collected})

        if not done:
            obs = next_obs

    pbar.close()

    rollout_data = dict(
        observations=stack_trees(observations),
        next_observations=stack_trees(next_observations),
        actions=np.stack(actions, axis=0),
        rewards=np.stack(rewards, axis=0),
        terminals=np.stack(terminals, axis=0),
    )
    return rollout_data


def concat_transition_dicts(existing, new):
    """Concatenate two transition dictionaries along the batch dimension."""
    if existing is None:
        return {k: np.array(v, copy=True) for k, v in new.items()}
    merged = {}
    for key in existing.keys():
        if key not in new:
            raise ValueError(f"Missing key {key} in new transition data.")
        merged[key] = np.concatenate([existing[key], new[key]], axis=0)
    return merged


def collect_and_save_teacher_rollouts(
    env,
    teacher,
    num_transitions,
    rejection_sampling,
    critic_fn=None,
    existing_rollouts=None,
    save_path=None,
    default_dir=None,
):
    """Collect teacher transitions, merge with existing, and optionally save to disk."""
    if num_transitions <= 0:
        return existing_rollouts, None
    if teacher is None:
        raise ValueError(
            "teacher_rollout_transitions set but no teacher policy was provided."
        )

    teacher_actor_fn = _prepare_actor(
        teacher,
        temperature=1.0 if rejection_sampling > 1 else 0.0,
        rejection_sampling=rejection_sampling,
        critic_fn=critic_fn,
    )

    new_rollouts = collect_teacher_rollouts(env, teacher_actor_fn, num_transitions)
    merged_rollouts = concat_transition_dicts(existing_rollouts, new_rollouts)

    rollout_save_path = save_path
    if rollout_save_path is None and default_dir is not None:
        rollout_save_path = os.path.join(default_dir, "teacher_rollouts.pkl")

    if rollout_save_path is not None:
        with open(rollout_save_path, "wb") as f:
            pickle.dump(merged_rollouts, f)
        print(
            f"Collected {len(merged_rollouts['actions'])} teacher transitions and saved them to {rollout_save_path}"
        )

    return merged_rollouts, rollout_save_path
