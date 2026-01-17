# Offline RL Best-of-N

This repository contains code for offline RL best-of-n training distillation, including implementations of Flow Q-Learning (FQL), Flow-matching and Gaussian versions of Behavior Cloning (BC), and related scripts for training and visualization.

## Installation

### UV Setup

Install uv environment:
```
uv venv --python 3.9
source .venv/bin/activate
uv pip sync requirements.txt
```

To refresh the environment after changes are made to requirements.txt:
```
uv pip sync requirements.txt
```

### Pre-commit hooks
```bash
pre-commit install
```

## Usage

### Training FQL
```bash
# FQL on OGBench scene (offline-to-online RL)
python main.py --env_name=scene-play-singletask-v0 --online_steps=1000000 --agent.alpha=300
```

### Training BC
```bash
# Flow BC on OGBench scene
python train_bc.py --env_name=scene-play-singletask-v0 --bc_steps=500000
```

### Evaluating BFN
```bash
python eval_bc_bfn.py --env_name=scene-play-singletask-v0 --bc_path=path_to_bc_agent --bc_epoch=500000 --critic_config=agents/fql --critic_path=path_to_fql_checkpoint --critic_epoch=2000000
```

### Distilling BFN into fresh BC policy
```bash
# note for best performance on some harder envs like cube-double, will need online rollout data. See --teacher_rollout_transitions flag. We find 20K works for cube-double.
python train_bc.py --env_name=scene-play-singletask-v0 --bc_steps=1000000 --teacher_path=path_to_teacher_bc --teacher_epoch=500000 --pretrained_critic_path=path_to_fql_checkpoint --pretrained_critic_epoch=2000000 --pretrained_critic_config=agents/fql.py --teacher_rollout_load_path=path_to_online_teacher_transitions
```

### Visualizing Q-values for Actions

To visualize Q-values for actions from multiple agents, follow these steps:

**Step 1: Create action datasets for each agent**

Run `create_action_dataset.py` for each agent you want to compare:

```bash
# For agent 1 (e.g., BC agent)
python scripts/create_action_dataset.py \
  --env_name=scene-play-singletask-v0 \
  --num_states=1024 \
  --output_path=agent1_actions.npz \
  --agent_config=agents/bc.py \
  --agent_ckpt=path_to_bc_checkpoint \
  --agent_epoch=500000 \
  --agent_name="BC" \
  --rejection_sampling=32 \
  --critic_config=agents/fql.py \
  --critic_ckpt=path_to_critic_checkpoint \
  --critic_epoch=2000000

# For agent 2 (e.g., IQL agent)
python scripts/create_action_dataset.py \
  --env_name=scene-play-singletask-v0 \
  --num_states=1024 \
  --output_path=agent2_actions.npz \
  --agent_config=agents/iql.py \
  --agent_ckpt=path_to_iql_checkpoint \
  --agent_epoch=500000 \
  --agent_name="IQL" \
  --rejection_sampling=32 \
  --critic_config=agents/fql.py \
  --critic_ckpt=path_to_critic_checkpoint \
  --critic_epoch=2000000
```

**Step 2: Merge all action datasets**

Combine all individual agent datasets into a single file:

```bash
python scripts/merge_action_datasets.py \
  --output_path=merged_actions.npz \
  --input_paths=agent1_actions.npz \
  --input_paths=agent2_actions.npz \
  --random_action_count=16
```

**Step 3: Visualize Q-values**

Generate visualizations comparing Q-values across agents:

```bash
python scripts/plot_action_q_values.py \
  --dataset_path=merged_actions.npz \
  --output_dir=./q_value_plots \
  --env_name=scene-play-singletask-v0 \
  --max_states=128 \
  --critic_config=agents/fql.py \
  --critic_ckpt=path_to_critic_checkpoint \
  --critic_epoch=2000000 \
  --color_mode=q_value \
  --show_selected_action=True
```

This will generate:
- Individual PNG plots for each state in `output_dir/`
- Interactive HTML visualizations in `output_dir/figs_combined/`

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

This codebase is built on top of [FQL](https://github.com/seohongpark/fql)'s implementations. Please see their repo for guidance on tuning FQL hyperparameters.
