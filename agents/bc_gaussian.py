from functools import partial
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import optax
from utils.flax_utils import TrainState
from utils.networks import Actor


class BCGaussianAgent(flax.struct.PyTreeNode):
    rng: Any
    actor: TrainState
    lr_schedule: Any = flax.struct.field(pytree_node=False)
    config: dict = flax.struct.field(pytree_node=False)

    def policy_loss(self, batch, actor_params=None):
        if actor_params is None:
            actor_params = self.actor.params
        dist = self.actor(batch["observations"], temperature=1.0, params=actor_params)
        pi_actions = dist.mode()
        log_probs = dist.log_prob(batch["actions"])
        mse = ((pi_actions - batch["actions"]) ** 2).sum(-1)
        actor_loss = -(log_probs).mean()
        actor_std = dist.stddev().mean(axis=1)

        return actor_loss, {
            "actor_loss": actor_loss,
            "mse": mse.mean(),
            "entropy": -dist.log_prob(pi_actions).mean(),
            "log_probs": log_probs,
            "pi_actions": pi_actions,
            "mean_std": actor_std.mean(),
            "max_std": actor_std.max(),
        }

    @jax.jit
    def update(self, batch):
        new_rng, _ = jax.random.split(self.rng)

        def loss_fn(actor_params):
            return self.policy_loss(batch, actor_params)

        new_actor, info = self.actor.apply_loss_fn(loss_fn=loss_fn)
        # Log current learning rate
        info["lr"] = self.lr_schedule(new_actor.step)
        return self.replace(rng=new_rng, actor=new_actor), info

    @partial(
        jax.jit,
        static_argnames=[
            "argmax",
            "rejection_sampling",
            "critic_fn",
            "return_candidates",
        ],
    )
    def sample_actions(
        self,
        observations: jnp.ndarray,
        seed: Any,
        temperature: float = 1.0,
        argmax: bool = False,
        rejection_sampling: int = 1,
        critic_fn=None,
        return_candidates: bool = False,
    ) -> jnp.ndarray:
        has_batch_dim = observations.ndim == 2
        observations = observations if has_batch_dim else observations[None]
        batch_size = observations.shape[0]
        if rejection_sampling > 1:
            assert (
                critic_fn is not None
            ), "Critic function must be provided for BC agent with rejection sampling"
            observations = jnp.repeat(observations, rejection_sampling, axis=0)

        dist = self.actor(observations, temperature=temperature)
        if argmax:
            assert seed is None, "Cannot specify seed when sampling deterministically"
            actions = dist.mode()
        else:
            actions = dist.sample(seed=seed)
            if rejection_sampling > 1:
                assert (
                    critic_fn is not None
                ), "Critic function must be provided for BC agent with rejection sampling"
                q = critic_fn(observations, actions).min(axis=0)
                q = q.reshape((batch_size, rejection_sampling))
                actions_candidates = actions.reshape(
                    (batch_size, rejection_sampling, *actions.shape[1:])
                )
                best_idx = jnp.argmax(q, axis=1)
                actions = actions_candidates[jnp.arange(batch_size), best_idx]
                if return_candidates:
                    return actions, {
                        "candidates": actions_candidates,
                        "q_values": q,
                        "selected_idx": best_idx,
                    }
        return actions

    @jax.jit
    def get_debug_metrics(self, batch, **kwargs):
        dist = self.actor(batch["observations"], temperature=1.0)
        pi_actions = dist.mode()
        log_probs = dist.log_prob(batch["actions"])
        mse = ((pi_actions - batch["actions"]) ** 2).sum(-1)
        return {"mse": mse, "log_probs": log_probs, "pi_actions": pi_actions}

    @classmethod
    def create(
        cls,
        seed: int,
        ex_observations: jnp.ndarray,
        ex_actions: jnp.ndarray,
        config: dict,
    ):
        rng = jax.random.PRNGKey(seed)
        rng, actor_key = jax.random.split(rng)

        action_dim = ex_actions.shape[-1]

        hidden_dims = tuple(config.get("hidden_dims", (256, 256)))
        layer_norm = bool(config.get("use_layer_norm", False))
        tanh_squash = bool(config.get("tanh_squash_distribution", False))

        std_param = config.get("std_parameterization", "uniform")
        state_dependent_std = std_param in ("exp", "softplus")
        const_std = std_param == "fixed"

        actor_kwargs = dict(
            hidden_dims=hidden_dims,
            action_dim=action_dim,
            layer_norm=layer_norm,
            encoder=None,
            tanh_squash=tanh_squash,
            state_dependent_std=state_dependent_std,
            const_std=const_std,
        )
        if "std_min" in config and config["std_min"] is not None:
            actor_kwargs["log_std_min"] = float(np.log(config["std_min"]))
        if "std_max" in config and config["std_max"] is not None:
            actor_kwargs["log_std_max"] = float(np.log(config["std_max"]))

        # Build actor
        actor_def = Actor(**actor_kwargs)
        actor_params = actor_def.init(actor_key, ex_observations, 1.0)["params"]

        # Learning rate schedule (warmup + cosine decay)
        learning_rate = float(config.get("bc_lr", 3e-4))
        warmup_steps = int(config.get("warmup_steps", 1000))
        decay_steps = int(config.get("decay_steps", 1_000_000))
        lr_schedule = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=learning_rate,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            end_value=0.0,
        )
        tx = optax.adam(lr_schedule)
        actor = TrainState.create(actor_def, actor_params, tx=tx)

        config_dict = flax.core.FrozenDict(**config)
        return cls(rng=rng, actor=actor, lr_schedule=lr_schedule, config=config_dict)


def get_config():
    """Get default configuration for Gaussian BC agent."""
    config = ml_collections.ConfigDict(
        dict(
            agent_name="bc_gaussian",
            batch_size=256,
            hidden_dims=(512, 512, 512, 512),
            bc_lr=3e-4,
            use_layer_norm=0,
            tanh_squash_distribution=False,
            std_parameterization="uniform",  # 'uniform', 'exp', 'softplus', or 'fixed'
            std_min=1e-5,
            std_max=10.0,
            warmup_steps=1000,
            decay_steps=1_000_000,
        )
    )
    return config
