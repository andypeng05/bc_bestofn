# based on https://github.com/kvfrans/cfgrl/blob/main/rlbase/envs/exorl/exorl_utils.py

import glob
import logging
import os
import pickle
import subprocess
from collections import defaultdict

import numpy as np
import tqdm
from utils.datasets import Dataset

logger = logging.getLogger(__name__)

# Use environment variable if set, otherwise default to a persistent location
if "EXORL_DATA_PATH" in os.environ:
    data_path = os.environ["EXORL_DATA_PATH"]
else:
    # Use home directory to persist data across runs
    data_path = os.expanduser("~/.cache/exorl_data/")
logger.info("Path to exorl data is %s", data_path)


def get_dataset(env, env_name, method="rnd", use_task_reward=True, **kwargs):
    """Load or download ExORL dataset.

    Args:
        env: Environment instance.
        env_name: Environment name (domain_task format).
        method: Dataset method (default: "rnd").
        use_task_reward: Whether to compute task rewards (default: True).
        **kwargs: Additional keyword arguments.

    Returns:
        Dataset object containing observations, actions, rewards, etc.
    """
    if kwargs:
        logger.debug("Extra kwargs: %s", kwargs)

    domain_name, task_name = env_name.split("_", 1)

    path = os.path.join(data_path, domain_name, method)
    if not os.path.exists(path):
        logger.info("Downloading exorl data.")
        os.makedirs(path)
        url = (
            "https://dl.fbaipublicfiles.com/exorl/"
            + domain_name
            + "/"
            + method
            + ".zip"
        )
        logger.info("Downloading from %s", url)
        try:
            subprocess.run(["wget", url, "-P", path], check=True)
            zip_path = os.path.join(path, f"{method}.zip")
            subprocess.run(["unzip", zip_path, "-d", path], check=True)
        except subprocess.CalledProcessError as e:
            logger.error("Failed to download or extract ExORL data: %s", e)
            raise
        except FileNotFoundError:
            logger.error(
                "wget or unzip not found. Please install them or download data manually."
            )
            raise

    # process data into Dataset object.
    path = os.path.join(data_path, domain_name, method, "buffer")
    npzs = sorted(glob.glob(f"{path}/*.npz"))
    dataset_npy = os.path.join(data_path, domain_name, method, task_name + ".npy")
    if os.path.exists(dataset_npy):
        with open(dataset_npy, "rb") as f:
            dataset = pickle.load(f)
    else:
        logger.info("No path at %s. Creating dataset.", dataset_npy)
        logger.info("Calculating exorl rewards. There are %d npz files.", len(npzs))
        dataset = defaultdict(list)
        num_steps = 0
        for i, npz in tqdm.tqdm(enumerate(npzs)):
            traj_data = dict(np.load(npz))
            dataset["observations"].append(traj_data["observation"][:-1, :])
            dataset["next_observations"].append(traj_data["observation"][1:, :])
            dataset["actions"].append(traj_data["action"][1:, :])
            dataset["physics"].append(
                traj_data["physics"][1:, :]
            )  # Note that this corresponds to next_observations (i.e., r(s, a, s') = r(s') -- following the original DMC rewards)

            if use_task_reward:
                rewards = []
                pixels = []
                reward_spec = env.reward_spec()
                states = traj_data["physics"]
                for j in range(states.shape[0]):
                    with env.physics.reset_context():
                        env.physics.set_state(states[j])
                    reward = env.task.get_reward(env.physics)
                    reward = np.full(reward_spec.shape, reward, reward_spec.dtype)
                    rewards.append(reward)
                traj_data["reward"] = np.array(rewards, dtype=reward_spec.dtype)
                dataset["rewards"].append(traj_data["reward"][1:])
            else:
                dataset["rewards"].append(traj_data["reward"][1:, 0])

            terminals = np.full((len(traj_data["observation"]) - 1,), False)
            dataset["terminals"].append(terminals)
            num_steps += len(traj_data["observation"]) - 1
        logger.info("Loaded %d steps", num_steps)
        for k, v in dataset.items():
            dataset[k] = np.concatenate(v, axis=0)
        # Use pickle protocol 4 to support datasets larger than 4GB
        logger.info("Saving dataset to %s", dataset_npy)
        with open(dataset_npy, "wb") as f:
            pickle.dump(dataset, f, protocol=4)

    # Processing - cast to float32
    terminals = dataset["terminals"].astype(np.float32)
    masks = (1.0 - terminals).astype(np.float32)

    return Dataset.create(
        observations=dataset["observations"].astype(np.float32),
        actions=dataset["actions"].astype(np.float32),
        next_observations=dataset["next_observations"].astype(np.float32),
        rewards=dataset["rewards"].astype(np.float32),
        masks=masks,
        terminals=terminals,
    )
