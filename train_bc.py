import json
import os
import pickle
import time

import gymnasium as gym
import numpy as np
from absl import app, flags
from agents import agents
from agents.bc import BCAgent
from agents.bc import get_config as get_bc_config
from agents.bc_gaussian import BCGaussianAgent
from agents.bc_gaussian import get_config as get_bc_gaussian_config
from envs.env_utils import make_env_and_datasets
from ml_collections import config_flags
from utils.datasets import Dataset
from utils.flax_utils import restore_agent
from utils.log_utils import get_flag_dict
from utils.rollouts import collect_and_save_teacher_rollouts
from utils.train import train_bc_agent

FLAGS = flags.FLAGS


# General/run flags
flags.DEFINE_boolean("debug", False, "Whether to run in debug mode.")
flags.DEFINE_string("wandb_run_group", "BC_policy", "Run group.")
flags.DEFINE_string("wandb_project", "bfn_experiments", "Wandb project name.")
flags.DEFINE_boolean("wandb_offline", False, "Whether to run wandb in offline mode.")
flags.DEFINE_boolean("wandb_log_code", True, "Whether to log code to wandb.")
flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_string("env_name", "cube-double-play-singletask-v0", "Environment name.")
flags.DEFINE_string("save_dir", "exp/", "Save directory.")

# Restore BC flags
flags.DEFINE_string("restore_bc_path", None, "Restore BC path.")
flags.DEFINE_integer("restore_bc_epoch", None, "Restore BC epoch.")

# BC train/eval flags
flags.DEFINE_integer("bc_steps", 500000, "Number of BC steps.")
flags.DEFINE_integer("bc_eval_interval", 100000, "BC evaluation interval.")
flags.DEFINE_integer("eval_episodes", 10, "Number of episodes for BC evaluation.")
flags.DEFINE_integer("video_episodes", 0, "Number of video episodes for each task.")
flags.DEFINE_integer("video_frame_skip", 3, "Frame skip for videos.")
flags.DEFINE_integer("eval_batch_size", 10, "Evaluation batch size.")

# Dataset flags
flags.DEFINE_float("p_aug", None, "Probability of applying image augmentation.")
flags.DEFINE_integer("frame_stack", None, "Number of frames to stack.")
flags.DEFINE_boolean(
    "relabel_entire_dataset",
    False,
    "Whether to relabel the entire dataset with the teacher actor function.",
)

# Policy selection
config_flags.DEFINE_config_file("bc_config", "agents/bc.py", lock_config=False)

# Distillation flags
flags.DEFINE_string("teacher_path", None, "Teacher path.")
flags.DEFINE_integer("teacher_epoch", None, "Teacher epoch.")
flags.DEFINE_integer("teacher_rejection_sampling", 32, "Teacher rejection sampling.")
config_flags.DEFINE_config_file("teacher_config", "agents/bc.py", lock_config=False)
flags.DEFINE_integer(
    "teacher_rollout_transitions",
    0,
    "Number of online transitions to collect from the teacher policy before BC training.",
)
flags.DEFINE_string(
    "teacher_rollout_save_path",
    None,
    "Optional path to store the collected teacher rollouts (pickle).",
)
flags.DEFINE_string(
    "teacher_rollout_load_path",
    None,
    "Optional path to load precomputed teacher rollouts (pickle).",
)

# Expert critic flags
flags.DEFINE_string("pretrained_critic_path", None, "Pretrained critic path.")
flags.DEFINE_integer("pretrained_critic_epoch", None, "Pretrained critic epoch.")
config_flags.DEFINE_config_file(
    "pretrained_critic_config", "agents/fql.py", lock_config=False
)


def main(_):
    # Timestamped run name
    timestamp = time.strftime("%m%d_%H%M")
    run_name = f"BC_{FLAGS.bc_config['agent_name']}_{FLAGS.wandb_run_group}_{FLAGS.env_name}_seed{FLAGS.seed:02d}_{timestamp}"
    bc_save_dir = os.path.join(
        FLAGS.save_dir, FLAGS.wandb_project, "bc_agent", run_name
    )
    os.makedirs(bc_save_dir, exist_ok=True)

    # Build envs and datasets
    env, eval_env, train_dataset, val_dataset = make_env_and_datasets(
        FLAGS.env_name, frame_stack=FLAGS.frame_stack
    )

    # Optional vectorized evaluation env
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

    if FLAGS.video_episodes > 0:
        assert (
            "singletask" in FLAGS.env_name
        ), "Rendering is currently only supported for OGBench environments."

    # RNG seeds
    np.random.seed(FLAGS.seed)

    # Dataset settings
    for dataset in [train_dataset, val_dataset]:
        if dataset is not None:
            dataset.p_aug = FLAGS.p_aug
            dataset.frame_stack = FLAGS.frame_stack

    # Create BC agent
    example_batch = train_dataset.sample(1)
    agent_config = FLAGS.bc_config
    bc_agent = agents[agent_config["agent_name"]].create(
        FLAGS.seed + 1,
        example_batch["observations"],
        example_batch["actions"],
        agent_config,
    )

    # Create teacher agent
    teacher = None
    if FLAGS.teacher_path is not None:
        teacher_config = FLAGS.teacher_config
        teacher = agents[teacher_config["agent_name"]].create(
            FLAGS.seed + 2,
            example_batch["observations"],
            example_batch["actions"],
            teacher_config,
        )
        teacher = restore_agent(teacher, FLAGS.teacher_path, FLAGS.teacher_epoch)
        print(
            f"Restored teacher policy from {FLAGS.teacher_path} at epoch {FLAGS.teacher_epoch}"
        )

    # Load pretrained critic
    critic_fn = None
    if FLAGS.pretrained_critic_path is not None:
        pretrained_critic_config = FLAGS.pretrained_critic_config
        pretrained_critic = agents[pretrained_critic_config["agent_name"]].create(
            FLAGS.seed + 3,
            example_batch["observations"],
            example_batch["actions"],
            pretrained_critic_config,
        )
        pretrained_critic = restore_agent(
            pretrained_critic,
            FLAGS.pretrained_critic_path,
            FLAGS.pretrained_critic_epoch,
        )
        print(
            f"Restored pretrained critic from {FLAGS.pretrained_critic_path} at epoch {FLAGS.pretrained_critic_epoch}"
        )
        critic_fn = pretrained_critic.network.select("critic")

    teacher_rollout_data = None
    if FLAGS.teacher_rollout_load_path is not None:
        with open(FLAGS.teacher_rollout_load_path, "rb") as f:
            teacher_rollout_data = pickle.load(f)
        print(
            f"Loaded {len(teacher_rollout_data['actions'])} teacher transitions from {FLAGS.teacher_rollout_load_path}"
        )
    if FLAGS.teacher_rollout_transitions > 0:
        teacher_rollout_data, rollout_save_path = collect_and_save_teacher_rollouts(
            env=env,
            teacher=teacher,
            num_transitions=FLAGS.teacher_rollout_transitions,
            rejection_sampling=FLAGS.teacher_rejection_sampling,
            critic_fn=critic_fn,
            existing_rollouts=teacher_rollout_data,
            save_path=FLAGS.teacher_rollout_save_path,
            default_dir=bc_save_dir,
        )

    # Save run flags alongside BC artifacts
    flag_dict = get_flag_dict()
    with open(os.path.join(bc_save_dir, "flags.json"), "w") as f:
        json.dump(flag_dict, f)

    # Train BC
    bc_agent = train_bc_agent(
        bc_agent=bc_agent,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        eval_env=eval_env,
        venv=venv,
        bc_steps=FLAGS.bc_steps,
        eval_interval=FLAGS.bc_eval_interval,
        eval_episodes=FLAGS.eval_episodes,
        video_episodes=FLAGS.video_episodes,
        video_frame_skip=FLAGS.video_frame_skip,
        wandb_project=FLAGS.wandb_project,
        wandb_run_group=FLAGS.wandb_run_group,
        debug=FLAGS.debug,
        wandb_offline=FLAGS.wandb_offline,
        wandb_log_code=FLAGS.wandb_log_code,
        save_dir=FLAGS.save_dir,
        run_name=run_name,
        teacher_agent=teacher,
        teacher_rejection_sampling=FLAGS.teacher_rejection_sampling,
        critic_fn=critic_fn,
        relabel_entire_dataset=FLAGS.relabel_entire_dataset,
        extra_transitions=teacher_rollout_data,
    )


if __name__ == "__main__":
    app.run(main)
