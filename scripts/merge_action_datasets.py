"""Script to merge multiple agent action datasets into a single dataset."""
import json
import os
import re
from typing import Optional

import numpy as np
from absl import app, flags, logging

FLAGS = flags.FLAGS

flags.DEFINE_string("output_path", None, "Output path (.npz) for the merged dataset.")
flags.DEFINE_multi_string(
    "input_paths", None, "Paths to individual agent datasets (.npz) to merge."
)
flags.DEFINE_integer(
    "random_action_count", 16, "Number of random actions to add per state."
)


def extract_agent_name_from_filename(filename: str) -> Optional[str]:
    """Extract agent name from filename.

    Looks for patterns like:
    - seed01_agent_name_temp.npz -> returns "agent_name"
    - seed01_agent_variant_temp.npz -> returns "agent_variant"
    - agent_name_temp.npz -> returns "agent_name"

    Returns None if pattern doesn't match.
    """
    # Remove .npz extension
    name = filename.replace(".npz", "")

    # Remove seed{XX}_ prefix if present
    name = re.sub(r"^seed\d+_", "", name)

    # Remove _temp suffix if present
    name = name.replace("_temp", "")

    # Return the remaining agent name
    return name if name else None


def main(_):
    if FLAGS.output_path is None:
        raise ValueError("--output_path must be provided.")
    if not FLAGS.input_paths:
        raise ValueError(
            "--input_paths must be provided (use --input_paths=path1 --input_paths=path2)."
        )

    # Load all input datasets
    all_agent_entries = {}
    observations = None
    state_indices = None
    dataset_actions = None
    env_name = None
    num_states = None

    for input_path in FLAGS.input_paths:
        logging.info("Loading dataset from %s", input_path)
        data = np.load(input_path, allow_pickle=True)

        # Extract agent name from filename
        filename = os.path.basename(input_path)
        filename_agent_name = extract_agent_name_from_filename(filename)

        # Verify consistency across datasets
        if observations is None:
            observations = np.asarray(data["observations"])
            state_indices = np.asarray(data["state_indices"])
            dataset_actions = (
                np.asarray(data["dataset_actions"])
                if "dataset_actions" in data.files
                else None
            )
            # Load metadata
            meta_path = input_path.replace(".npz", "_meta.json")
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    metadata = json.load(f)
                    env_name = metadata.get("env_name")
                    num_states = metadata.get("num_states")
        else:
            # Verify consistency
            assert np.array_equal(
                observations, data["observations"]
            ), f"Mismatched observations in {input_path}"
            assert np.array_equal(
                state_indices, data["state_indices"]
            ), f"Mismatched state_indices in {input_path}"

        # Extract agent entries from this dataset
        # If filename contains agent name, use it for all agent entries
        for key in data.files:
            if key in ("observations", "state_indices", "dataset_actions"):
                continue
            if "/" not in key:
                # Single key (e.g., "random_actions")
                # Use filename agent name if available, otherwise use key as-is
                agent_name = (
                    filename_agent_name if filename_agent_name is not None else key
                )
                if agent_name not in all_agent_entries:
                    all_agent_entries[agent_name] = {}
                all_agent_entries[agent_name]["actions"] = np.asarray(data[key])
            else:
                # Namespaced key (e.g., "agent_name/actions")
                _, field = key.split("/", 1)
                # Use filename agent name if available,
                # otherwise use agent name from key
                if filename_agent_name is not None:
                    agent_name = filename_agent_name
                else:
                    agent_name, _ = key.split("/", 1)
                if agent_name not in all_agent_entries:
                    all_agent_entries[agent_name] = {}
                all_agent_entries[agent_name][field] = np.asarray(data[key])

    # Add random actions if not already present
    if "random_actions_(Uniform)" not in all_agent_entries:
        action_dim = (
            observations.shape[-1]
            if dataset_actions is None
            else dataset_actions.shape[-1]
        )
        logging.info(
            "Sampling %d random actions per state for action dim %d.",
            FLAGS.random_action_count,
            action_dim,
        )
        random_actions = np.random.uniform(
            low=-1.0,
            high=1.0,
            size=(len(observations), FLAGS.random_action_count, action_dim),
        )
        all_agent_entries["random_actions_(Uniform)"] = {"actions": random_actions}

    # Build save dict
    save_dict = {
        "observations": observations,
        "state_indices": state_indices,
    }
    if dataset_actions is not None:
        save_dict["dataset_actions"] = dataset_actions

    for agent_name, entry in all_agent_entries.items():
        base_key = agent_name.replace(" ", "_")
        save_dict[f"{base_key}/actions"] = entry["actions"]
        if "candidates" in entry:
            save_dict[f"{base_key}/candidates"] = entry["candidates"]
        if "q_values" in entry:
            save_dict[f"{base_key}/q_values"] = entry["q_values"]
        if "selected_idx" in entry:
            save_dict[f"{base_key}/selected_idx"] = entry["selected_idx"]

    output_path = FLAGS.output_path
    if not output_path.endswith(".npz"):
        output_path = f"{output_path}.npz"

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    logging.info("Saving merged dataset to %s", output_path)
    np.savez_compressed(output_path, **save_dict)

    # Save metadata
    metadata = {
        "env_name": env_name,
        "num_states": int(num_states) if num_states is not None else len(observations),
        "random_action_count": int(FLAGS.random_action_count),
        "state_indices": state_indices.tolist(),
        "available_actions": sorted(all_agent_entries.keys()),
    }
    meta_path = output_path.replace(".npz", "_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logging.info("Metadata written to %s", meta_path)
    logging.info(
        "Merged %d agents: %s",
        len(all_agent_entries),
        ", ".join(sorted(all_agent_entries.keys())),
    )


if __name__ == "__main__":
    flags.mark_flag_as_required("output_path")
    flags.mark_flag_as_required("input_paths")
    app.run(main)
