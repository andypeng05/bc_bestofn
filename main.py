import glob
import hashlib
import json
import os
import random
import re
import signal
import sys
import time

import gymnasium as gym
import jax
import numpy as np
import tqdm
import wandb
from absl import app, flags
from agents import agents
from envs.env_utils import make_env_and_datasets
from ml_collections import config_flags
from utils.datasets import Dataset, ReplayBuffer
from utils.evaluation import flatten, rollout
from utils.flax_utils import restore_agent, restore_params, save_agent
from utils.log_utils import (
    CsvLogger,
    get_flag_dict,
    get_wandb_video,
    log_candidate_visualizations,
    setup_wandb,
)

FLAGS = flags.FLAGS

# wandb options
flags.DEFINE_string("wandb_run_group", "Debug", "Run group.")
flags.DEFINE_string("wandb_project", "bfn_experiments", "Wandb project name.")
flags.DEFINE_boolean("wandb_offline", False, "Whether to run wandb in offline mode.")
flags.DEFINE_boolean("wandb_log_code", True, "Whether to log code to wandb.")
flags.DEFINE_multi_string("wandb_tags", None, "Wandb tags.")

# experiment
flags.DEFINE_boolean("debug", False, "Whether to run in debug mode.")
flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_string(
    "env_name", "cube-double-play-singletask-v0", "Environment (dataset) name."
)
flags.DEFINE_float("p_aug", None, "Probability of applying image augmentation.")
flags.DEFINE_integer("frame_stack", None, "Number of frames to stack.")

# save and restore
flags.DEFINE_string("save_dir", "exp/", "Save directory.")
flags.DEFINE_string("restore_path", None, "Restore path.")
flags.DEFINE_integer("restore_epoch", 0, "Restore epoch.")
flags.DEFINE_string("restore_critic_path", None, "Replace critic path.")
flags.DEFINE_integer("restore_critic_epoch", None, "Replace critic epoch.")
flags.DEFINE_string("restore_bc_path", None, "Restore BC path.")
flags.DEFINE_integer("restore_bc_epoch", None, "Restore BC epoch.")
flags.DEFINE_string(
    "override_dataset_path",
    None,
    "Path to saved replay buffer to use as train_dataset.",
)

# training
flags.DEFINE_integer("bc_steps", 500000, "Number of BC steps.")
flags.DEFINE_integer("buffer_size", 2000000, "Replay buffer size.")
flags.DEFINE_integer("offline_steps", 1000000, "Number of offline steps.")
flags.DEFINE_integer("log_interval", 5000, "Logging interval.")
flags.DEFINE_integer("eval_interval", 100000, "Evaluation interval.")
flags.DEFINE_integer("save_interval", 500000, "Saving interval.")
flags.DEFINE_integer(
    "critic_pretrain_steps",
    None,
    "Number of critic pretrain steps before actor training starts.",
)
flags.DEFINE_integer(
    "balanced_sampling", 0, "Whether to use balanced sampling for online fine-tuning."
)
flags.DEFINE_boolean(
    "save_online_buffer", False, "Whether to save the online replay buffer."
)
flags.DEFINE_integer(
    "online_buffer_save_interval",
    500000,
    "Interval (in steps) to save the online replay buffer.",
)

# evaluation
flags.DEFINE_integer("bc_eval_interval", 50000, "BC evaluation interval.")
flags.DEFINE_integer("bc_eval_episodes", 10, "Number of episodes for BC evaluation.")
flags.DEFINE_integer("eval_episodes", 10, "Number of evaluation episodes.")
flags.DEFINE_integer("eval_batch_size", 10, "Evaluation batch size.")
flags.DEFINE_integer("video_episodes", 0, "Number of video episodes for each task.")
flags.DEFINE_integer("video_frame_skip", 3, "Frame skip for videos.")

# online RL
flags.DEFINE_integer("online_steps", 0, "Number of online steps.")
flags.DEFINE_integer("online_eval_interval", 10000, "Online evaluation interval.")
flags.DEFINE_integer("online_save_interval", 100000, "Online saving interval.")
flags.DEFINE_integer("online_log_interval", 5000, "Online logging interval.")
flags.DEFINE_integer(
    "online_update_frequency", 1, "Number of online env steps per update."
)

# agent
config_flags.DEFINE_config_file("agent", "agents/fql.py", lock_config=False)
config_flags.DEFINE_config_file("optimal_agent", None, lock_config=False)

# resume behavior
flags.DEFINE_boolean(
    "auto_resume",
    False,
    "Automatically resume from latest checkpoint and W&B run in save dir.",
)


def main(_):
    # Handle SIGTERM for preemption: defer checkpoint to a safe point
    terminate_requested = False

    def _handle_sigterm(signum, frame):
        nonlocal terminate_requested
        terminate_requested = True
        print("Received SIGTERM: will save checkpoint and exit safely...", flush=True)

    signal.signal(signal.SIGTERM, _handle_sigterm)
    # Make environment and datasets first to get config
    config = FLAGS.agent

    if FLAGS.critic_pretrain_steps is not None:
        config["critic_train_steps"] = FLAGS.critic_pretrain_steps

    # Create a descriptive base experiment name and support auto-resume
    agent_name = config["agent_name"]
    env_short = re.sub(r"-(singletask|v0|v1|v2)", "", FLAGS.env_name)
    # has all config info so that each experiment is uniquely identified
    exp_hash = hashlib.sha256(json.dumps(config.to_dict()).encode()).hexdigest()[:8]
    exp_name = f"{FLAGS.wandb_run_group}_{agent_name}_{env_short}_seed{FLAGS.seed:02d}_{exp_hash}"

    # Save dir
    top_level_save_dir = FLAGS.save_dir
    FLAGS.save_dir = os.path.join(
        FLAGS.save_dir, FLAGS.wandb_project, FLAGS.wandb_run_group, exp_name
    )
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    resume_id = None
    if FLAGS.auto_resume:
        pkl_files = glob.glob(os.path.join(FLAGS.save_dir, "params_*.pkl"))
        if pkl_files:
            # saved as params_<step>.pkl, use regex to extract steps
            saved_steps = [
                int(re.search(r"params_(\d+)\.pkl", f).group(1)) for f in pkl_files
            ]
            latest_step = max(saved_steps)
            if latest_step > FLAGS.offline_steps:
                raise RuntimeError(
                    "Currently we don't support resuming from online RL runs because we don't save the replay buffer."
                )
            FLAGS.restore_path = FLAGS.save_dir
            FLAGS.restore_epoch = latest_step
            resume_id_file = os.path.join(FLAGS.save_dir, "wandb_run_id.txt")
            with open(resume_id_file, "r") as f:
                resume_id = f.read().strip() or None
            print("*" * 100)
            print(f"Found checkpoint step {latest_step} at {FLAGS.restore_path}")
            print(f"Resume ID: {resume_id}")
            print("*" * 100)

    dataset_action_clip_eps = config.get("dataset_action_clip_eps", 1e-5)
    env, eval_env, train_dataset, val_dataset = make_env_and_datasets(
        FLAGS.env_name,
        frame_stack=FLAGS.frame_stack,
        action_clip_eps=dataset_action_clip_eps,
    )
    if FLAGS.eval_batch_size > 1:
        assert (
            FLAGS.eval_episodes % FLAGS.eval_batch_size == 0
        ), "eval_episodes must be divisible by eval_batch_size"
        env_fns = [
            lambda: make_env_and_datasets(
                FLAGS.env_name,
                frame_stack=FLAGS.frame_stack,
                action_clip_eps=dataset_action_clip_eps,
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
    if FLAGS.online_steps > 0:
        assert (
            "visual" not in FLAGS.env_name
        ), "Online fine-tuning is currently not supported for visual environments."

    # Initialize agent.
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    # Override train_dataset with saved replay buffer if specified
    if FLAGS.override_dataset_path:
        print(
            f"Loading train_dataset from saved replay buffer: {FLAGS.override_dataset_path}"
        )
        # Load the dataset from the specified path
        train_dataset = Dataset.load(FLAGS.override_dataset_path)
        print(f"Loaded train_dataset with size: {train_dataset.size}")
    else:
        train_dataset = Dataset.create(**train_dataset)
    if FLAGS.balanced_sampling:
        # Create a separate replay buffer so that we can sample from both the training dataset and the replay buffer.
        example_transition = {k: v[0] for k, v in train_dataset.items()}
        replay_buffer = ReplayBuffer.create(example_transition, size=FLAGS.buffer_size)
    else:
        # Use the training dataset as the replay buffer.
        train_dataset = ReplayBuffer.create_from_initial_dataset(
            dict(train_dataset), size=max(FLAGS.buffer_size, train_dataset.size + 1)
        )
        replay_buffer = train_dataset
    # Set p_aug and frame_stack.
    for dataset in [train_dataset, val_dataset, replay_buffer]:
        if dataset is not None:
            dataset.p_aug = FLAGS.p_aug
            dataset.frame_stack = FLAGS.frame_stack
            if agent_name == "rebrac":
                dataset.return_next_actions = True

    # Create agent.
    example_batch = train_dataset.sample(1)

    # RL agent
    agent = agents[agent_name].create(
        FLAGS.seed,
        example_batch["observations"],
        example_batch["actions"],
        config,
    )

    optimal_agent = None

    # Restore agent.
    if FLAGS.restore_path:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)
        print(
            f"Restored agent from {FLAGS.restore_path} at epoch {FLAGS.restore_epoch}"
        )
    # Restore critic.
    if FLAGS.restore_critic_path:
        module_strs = ["critic", "target_critic", "value"]
        if "fql" in FLAGS.restore_critic_path or "rebrac" in FLAGS.restore_critic_path:
            module_strs = ["critic", "target_critic"]
            if agent_name == "iql" and config["actor_loss"] == "awr":
                assert (
                    FLAGS.optimal_agent is not None
                ), "You better pass in the optimal agent from which we sample actions from to compute V and advantage from Q"
        agent = restore_params(
            agent, FLAGS.restore_critic_path, FLAGS.restore_critic_epoch, module_strs
        )
        print(
            f"Restored {module_strs} modules from {FLAGS.restore_critic_path} at epoch {FLAGS.restore_critic_epoch}"
        )

        if FLAGS.optimal_agent is not None:
            optimal_agent = agents[FLAGS.optimal_agent["agent_name"]].create(
                FLAGS.seed,
                example_batch["observations"],
                example_batch["actions"],
                FLAGS.optimal_agent,
            )
            optimal_agent = restore_agent(
                optimal_agent, FLAGS.restore_critic_path, FLAGS.restore_critic_epoch
            )
            print(
                f"Restored optimal agent from {FLAGS.restore_critic_path} at epoch {FLAGS.restore_critic_epoch}"
            )

    if agent_name == "iql" and optimal_agent is not None:
        additional_agents = {"optimal_agent": optimal_agent}
    else:
        additional_agents = {}

    # Set up wandb with both flags and agent config
    run = setup_wandb(
        project=FLAGS.wandb_project,
        group=FLAGS.wandb_run_group,
        tags=FLAGS.wandb_tags,
        name=exp_name,
        hyperparam_dict=config.to_dict(),
        mode="disabled"
        if FLAGS.debug
        else ("offline" if FLAGS.wandb_offline else "online"),
        log_code=FLAGS.wandb_log_code,
        resume_id=resume_id,
        resume_mode="allow" if resume_id is not None else None,
    )
    # Persist the run id for future resuming
    with open(os.path.join(FLAGS.save_dir, "wandb_run_id.txt"), "w") as f:
        f.write(run.id)
    with open(os.path.join(FLAGS.save_dir, "flags.json"), "w") as f:
        json.dump(get_flag_dict(), f)

    # Train agent.
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, "train.csv"))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, "eval.csv"))
    first_time = time.time()
    last_time = time.time()

    step = 0
    done = True
    expl_metrics = dict()
    online_rng = jax.random.PRNGKey(FLAGS.seed)
    i = (
        FLAGS.restore_epoch
    )  # Initialize in case loop doesn't run or SIGTERM happens early

    # Check if SIGTERM was received during setup
    if terminate_requested:
        print("SIGTERM received during setup. Exiting without training.", flush=True)
        train_logger.close()
        eval_logger.close()
        sys.exit(0)

    for i in tqdm.tqdm(
        range(FLAGS.restore_epoch + 1, FLAGS.offline_steps + FLAGS.online_steps + 1),
        smoothing=0.1,
        dynamic_ncols=True,
    ):
        if FLAGS.critic_pretrain_steps is not None:
            # first train the critic, then train the actor
            should_update_actor = i >= FLAGS.critic_pretrain_steps
            should_update_critic = i < FLAGS.critic_pretrain_steps
        else:
            # update actor and critic jointly
            should_update_actor = True
            should_update_critic = True

        if i <= FLAGS.offline_steps:
            # Offline RL.
            batch = train_dataset.sample(config["batch_size"])

            if agent_name == "rebrac":
                agent, update_info = agent.update(
                    batch, full_update=(i % config["actor_freq"] == 0)
                )
            elif agent_name == "iql":
                # Train main agent with BC agent for adv_beta computation
                agent, update_info = agent.update(
                    batch,
                    update_critic=should_update_critic,
                    update_actor=should_update_actor,
                    additional_agents=additional_agents,
                )
            else:
                agent, update_info = agent.update(batch)
        else:
            # Online fine-tuning.
            online_rng, key = jax.random.split(online_rng)

            if done:
                step = 0
                ob, _ = env.reset()

            action = agent.sample_actions(observations=ob, temperature=1, seed=key)
            action = np.array(action)

            next_ob, reward, terminated, truncated, info = env.step(action.copy())
            done = terminated or truncated

            if "antmaze" in FLAGS.env_name and (
                "diverse" in FLAGS.env_name
                or "play" in FLAGS.env_name
                or "umaze" in FLAGS.env_name
            ):
                # Adjust reward for D4RL antmaze.
                reward = reward - 1.0

            replay_buffer.add_transition(
                dict(
                    observations=ob,
                    actions=action,
                    rewards=reward,
                    terminals=float(done),
                    masks=1.0 - terminated,
                    next_observations=next_ob,
                )
            )
            ob = next_ob

            if done:
                expl_metrics = {
                    f"exploration/{k}": np.mean(v) for k, v in flatten(info).items()
                }

            step += 1

            if i % FLAGS.online_update_frequency == 0:
                # Update agent.
                if FLAGS.balanced_sampling:
                    # Half-and-half sampling from the training dataset and the replay buffer.
                    dataset_batch = train_dataset.sample(config["batch_size"] // 2)
                    replay_batch = replay_buffer.sample(config["batch_size"] // 2)
                    batch = {
                        k: np.concatenate([dataset_batch[k], replay_batch[k]], axis=0)
                        for k in dataset_batch
                    }
                else:
                    batch = replay_buffer.sample(config["batch_size"])

                if agent_name == "rebrac":
                    agent, update_info = agent.update(
                        batch, full_update=(i % config["actor_freq"] == 0)
                    )
                elif agent_name == "iql":
                    # Train main agent with BC agent for adv_beta computation
                    agent, update_info = agent.update(
                        batch,
                        update_critic=should_update_critic,
                        update_actor=should_update_actor,
                        additional_agents=additional_agents,
                    )
                else:
                    agent, update_info = agent.update(batch)

        # Log metrics.
        if (i <= FLAGS.offline_steps and i % FLAGS.log_interval == 0) or (
            i > FLAGS.offline_steps and i % FLAGS.online_log_interval == 0
        ):
            train_metrics = {f"training/{k}": v for k, v in update_info.items()}
            if val_dataset is not None:
                val_batch = val_dataset.sample(config["batch_size"])
                if agent_name == "iql":
                    _, val_info = agent.total_loss(
                        val_batch, grad_params=None, additional_agents=additional_agents
                    )
                else:
                    _, val_info = agent.total_loss(val_batch, grad_params=None)
                train_metrics.update(
                    {f"validation/{k}": v for k, v in val_info.items()}
                )
            train_metrics["time/epoch_time"] = (
                time.time() - last_time
            ) / FLAGS.log_interval
            train_metrics["time/total_time"] = time.time() - first_time
            train_metrics.update(expl_metrics)
            last_time = time.time()
            wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)

        # Evaluate agent.
        if (
            i <= FLAGS.offline_steps
            and FLAGS.eval_interval != 0
            and i % FLAGS.eval_interval == 0
            and should_update_actor
        ) or (i > FLAGS.offline_steps and i % FLAGS.online_eval_interval == 0):
            rejection_sampling_values = [1]
            num_eval_episodes = FLAGS.eval_episodes
            if (
                i == FLAGS.offline_steps
                or i == FLAGS.offline_steps + FLAGS.online_steps
            ):
                num_eval_episodes = FLAGS.eval_episodes * 5
                if agent_name == "iql":
                    rejection_sampling_values = [1, 32]
            for rejection_sampling in rejection_sampling_values:
                renders = []
                eval_metrics = {}

                eval_info, trajs, cur_renders = rollout(
                    agent=agent,
                    env=eval_env,
                    venv=venv,
                    num_eval_episodes=num_eval_episodes,
                    num_video_episodes=FLAGS.video_episodes,
                    video_frame_skip=FLAGS.video_frame_skip,
                    eval_temperature=(1.0 if rejection_sampling > 1 else 0.0),
                    rejection_sampling=rejection_sampling,
                )
                renders.extend(cur_renders)
                candidate_logs = eval_info.pop("candidate_logs", None)
                if candidate_logs:
                    log_candidate_visualizations(candidate_logs)
                for k, v in eval_info.items():
                    eval_metrics[f"evaluation/{k}"] = v

                if FLAGS.video_episodes > 0:
                    video = get_wandb_video(renders=renders)
                    eval_metrics["video"] = video

                if rejection_sampling > 1:
                    eval_metrics = {
                        f"best_of_{rejection_sampling}_{k}": v
                        for k, v in eval_metrics.items()
                    }

                wandb.log(eval_metrics, step=i)
                eval_logger.log(eval_metrics, step=i)

        # Save agent.
        if (i <= FLAGS.offline_steps and i % FLAGS.save_interval == 0) or (
            i > FLAGS.offline_steps and i % FLAGS.online_save_interval == 0
        ):
            save_agent(agent, FLAGS.save_dir, i)

        # Save online replay buffer.
        if (
            FLAGS.save_online_buffer
            and i > FLAGS.offline_steps
            and (i - FLAGS.offline_steps) % FLAGS.online_buffer_save_interval == 0
        ):
            replay_buffer.save(FLAGS.save_dir, i)

        # If preemption requested, save immediately and exit gracefully
        if terminate_requested:
            try:
                save_agent(agent, FLAGS.save_dir, i)
                # NOTE: we don't save the replay buffer here for resuming.
                wandb.log({"system/sigterm": 1}, step=i)
                train_logger.close()
                eval_logger.close()
                wandb.finish()
            except Exception as e:
                print(f"Error saving checkpoint after SIGTERM: {e}", flush=True)
            print("Checkpoint saved after SIGTERM. Exiting now.", flush=True)
            sys.exit(0)

    # save_agent(agent, FLAGS.save_dir, i)
    train_logger.close()
    eval_logger.close()

    # save a done file to indicate the experiment is done
    # we have this to easily grep which experiments are not done yet
    with open(os.path.join(FLAGS.save_dir, "done.txt"), "w") as f:
        f.write(str(run.id))


if __name__ == "__main__":
    app.run(main)
