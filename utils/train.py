import json
import os

import gymnasium as gym
import numpy as np
import tqdm
import wandb
from agents.bc import BCAgent
from agents.bc import get_config as get_bc_config
from agents.bc_gaussian import BCGaussianAgent
from agents.bc_gaussian import get_config as get_bc_gaussian_config
from utils.datasets import Dataset
from utils.evaluation import _prepare_actor, rollout
from utils.flax_utils import save_agent
from utils.log_utils import (
    CsvLogger,
    get_wandb_video,
    log_candidate_visualizations,
    setup_wandb,
)


def train_bc_agent(
    bc_agent: BCAgent | BCGaussianAgent,
    train_dataset: Dataset,
    val_dataset: Dataset,
    eval_env: gym.Env,
    venv: gym.vector.AsyncVectorEnv,
    bc_steps: int = 500_000,
    log_interval: int = 5000,
    eval_interval: int = 50000,
    run_name: str = None,
    eval_episodes: int = 10,
    video_episodes: int = 0,
    video_frame_skip: int = 3,
    wandb_project: str = None,
    wandb_run_group: str = None,
    debug: bool = False,
    wandb_offline: bool = False,
    wandb_log_code: bool = False,
    save_dir: str = None,
    teacher_agent=None,
    teacher_rejection_sampling: int = 32,
    critic_fn=None,
    relabel_entire_dataset: bool = False,
    extra_transitions=None,
):
    """Train BC agent separately with its own wandb run."""

    # Set up separate wandb run for BC training
    bc_config = (
        get_bc_config() if isinstance(bc_agent, BCAgent) else get_bc_gaussian_config()
    )

    setup_wandb(
        project=wandb_project,
        group=wandb_run_group,  # Separate group for BC training
        tags=["bc"],
        name=run_name,
        hyperparam_dict=bc_config.to_dict(),
        mode="disabled" if debug else ("offline" if wandb_offline else "online"),
        log_code=wandb_log_code,
    )

    # Create separate save directory for BC agent
    bc_save_dir = os.path.join(save_dir, wandb_project, "bc_agent", run_name)
    os.makedirs(bc_save_dir, exist_ok=True)

    # Save BC config
    with open(os.path.join(bc_save_dir, "bc_config.json"), "w") as f:
        json.dump(bc_config.to_dict(), f)

    # Train BC agent
    bc_logger = CsvLogger(os.path.join(bc_save_dir, "bc_train.csv"))
    bc_eval_logger = CsvLogger(os.path.join(bc_save_dir, "bc_eval.csv"))

    # Prepare teacher actor function
    if teacher_agent is not None:
        teacher_actor_fn = _prepare_actor(
            teacher_agent,
            temperature=1.0 if teacher_rejection_sampling > 1 else 0.0,
            rejection_sampling=teacher_rejection_sampling,
            critic_fn=critic_fn,
        )

    if relabel_entire_dataset:
        print(f"Relabeling entire dataset with teacher actor function...")
        train_dataset = train_dataset.relabel_actions(teacher_actor_fn)
    if extra_transitions is not None:
        print(
            f"Appending {len(extra_transitions['actions'])} transitions collected from teacher rollouts."
        )
        train_dataset = train_dataset.append(extra_transitions)
    print(f"Training BC agent for {bc_steps} steps...")
    for i in tqdm.tqdm(
        range(1, bc_steps + 1), desc="BC Training", smoothing=0.1, dynamic_ncols=True
    ):
        batch = train_dataset.sample(bc_config["batch_size"])
        # Optional DAgger-style distillation: relabel actions using a teacher policy
        if teacher_agent is not None and not relabel_entire_dataset:
            teacher_actions = teacher_actor_fn(observations=batch["observations"])
            batch = {**batch, "actions": np.asarray(teacher_actions)}
        bc_agent, bc_info = bc_agent.update(batch)

        # Log training metrics
        if i % log_interval == 0:
            bc_metrics = {f"training/{k}": v for k, v in bc_info.items()}
            wandb.log(bc_metrics, step=i)
            bc_logger.log(bc_metrics, step=i)

        # Evaluate BC agent
        if i % eval_interval == 0:
            rejection_sampling_values = (
                [1, teacher_rejection_sampling]
                if i == bc_steps and critic_fn is not None
                else [1]
            )
            for rejection_sampling in rejection_sampling_values:
                eval_metrics = {}
                renders = []

                # Validation loss evaluation
                if val_dataset is not None:
                    val_batch = val_dataset.sample(bc_config["batch_size"])
                    bc_val_loss, bc_val_info = bc_agent.policy_loss(val_batch)

                    # Log validation metrics
                    val_metrics = {f"validation/{k}": v for k, v in bc_val_info.items()}
                    eval_metrics.update(val_metrics)
                    print(f"BC Val Loss at step {i}: {bc_val_loss:.4f}")

                # Standard evaluation for other agents
                eval_info, trajs, cur_renders = rollout(
                    agent=bc_agent,
                    env=eval_env,
                    venv=venv,
                    num_eval_episodes=eval_episodes,
                    num_video_episodes=video_episodes,
                    video_frame_skip=video_frame_skip,
                    rejection_sampling=rejection_sampling,
                    critic_fn=critic_fn,
                )
                renders.extend(cur_renders)
                candidate_logs = eval_info.pop("candidate_logs", None)
                if candidate_logs:
                    log_candidate_visualizations(candidate_logs)
                for k, v in eval_info.items():
                    eval_metrics[f"evaluation/{k}"] = v

                if video_episodes > 0:
                    video = get_wandb_video(renders=renders)
                    eval_metrics["video"] = video

                if rejection_sampling > 1:
                    eval_metrics = {
                        f"best_of_{rejection_sampling}_{k}": v
                        for k, v in eval_metrics.items()
                    }

                wandb.log(eval_metrics, step=i)
                bc_eval_logger.log(eval_metrics, step=i)

        if i == bc_steps and teacher_agent is not None:
            teacher_eval_metrics = {}
            teacher_renders = []
            teacher_eval_info, teacher_trajs, cur_teacher_renders = rollout(
                agent=teacher_agent,
                env=eval_env,
                venv=venv,
                num_eval_episodes=eval_episodes,
                num_video_episodes=video_episodes,
                video_frame_skip=video_frame_skip,
                rejection_sampling=teacher_rejection_sampling,
                critic_fn=critic_fn,
            )
            teacher_renders.extend(cur_teacher_renders)
            teacher_candidate_logs = teacher_eval_info.pop("candidate_logs", None)
            if teacher_candidate_logs:
                log_candidate_visualizations(teacher_candidate_logs)
            for k, v in teacher_eval_info.items():
                teacher_eval_metrics[f"teacher_evaluation/{k}"] = v
            if video_episodes > 0:
                teacher_video = get_wandb_video(renders=teacher_renders)
                teacher_eval_metrics["teacher_video"] = teacher_video
            wandb.log(teacher_eval_metrics, step=i)
            bc_eval_logger.log(teacher_eval_metrics, step=i)

    save_agent(bc_agent, bc_save_dir, i)

    bc_logger.close()
    bc_eval_logger.close()
    wandb.finish()

    print(f"BC training completed. Agent saved to {bc_save_dir}")
    return bc_agent
