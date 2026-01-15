import numpy as np
import plotly.graph_objects as go
import wandb
from plotly.subplots import make_subplots

# TODO: clean up
OGBENCH_LABELS = ("Δx", "Δy", "Δz", "Δyaw", "Δgripper")

ENV_ACTION_LAYOUTS = {
    "cube-single-play-singletask-v0": dict(
        action_dim=5,
        dim_labels=OGBENCH_LABELS,
        dim_triplets=((0, 1, 2),),
    ),
    "cube-double-play-singletask-v0": dict(
        action_dim=5,
        dim_labels=OGBENCH_LABELS,
        dim_triplets=((0, 1, 2),),
    ),
    "scene-play-singletask-v0": dict(
        action_dim=5,
        dim_labels=OGBENCH_LABELS,
        dim_triplets=((0, 1, 2),),
    ),
    "exorl_walker_run": dict(
        action_dim=6,
        dim_labels=(
            "right_hip",
            "right_knee",
            "right_ankle",
            "left_hip",
            "left_knee",
            "left_ankle",
        ),
        dim_triplets=((0, 1, 2), (3, 4, 5)),
    ),
    "exorl_quadruped_walk": dict(
        action_dim=12,
        dim_labels=(
            "yaw_front_left",
            "lift_front_left",
            "extend_front_left",
            "yaw_front_right",
            "lift_front_right",
            "extend_front_right",
            "yaw_back_right",
            "lift_back_right",
            "extend_back_right",
            "yaw_back_left",
            "lift_back_left",
            "extend_back_left",
        ),
        dim_triplets=((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11)),
    ),
}


SCATTER_MARKER_SYMBOLS = [
    "circle",
    "square",
    "diamond",
    "cross",
    "x",
    "triangle-up",
    "triangle-down",
    "triangle-left",
    "triangle-right",
    "star",
]


LEGEND_STYLE = dict(
    orientation="h",
    yanchor="bottom",
    y=1.15,
    xanchor="left",
    x=0,
    bgcolor="rgba(255,255,255,0.6)",
    bordercolor="rgba(0,0,0,0.2)",
    borderwidth=1,
)


def _assign_marker_symbols(sources):
    """Deterministically assign marker shape + size per agent/source."""
    mapping = {}
    for idx, source in enumerate(sources):
        mapping[source["name"]] = dict(
            symbol=SCATTER_MARKER_SYMBOLS[idx % len(SCATTER_MARKER_SYMBOLS)],
            size=5,
        )
    return mapping


def get_action_visualization_spec(env_name, action_dim=None):
    """Return (dim_labels, dim_triplets) for known envs, enforcing action dim."""
    if env_name not in ENV_ACTION_LAYOUTS:
        supported = ", ".join(sorted(ENV_ACTION_LAYOUTS))
        raise ValueError(
            f"Unsupported environment '{env_name}' for action visualization. "
            f"Supported envs: {supported}"
        )
    layout = ENV_ACTION_LAYOUTS[env_name]
    expected_dim = layout["action_dim"]
    if action_dim is not None and expected_dim != action_dim:
        raise ValueError(
            f"Environment '{env_name}' expects action_dim={expected_dim}, "
            f"but received arrays with action_dim={action_dim}."
        )
    return dict(
        dim_labels=list(layout["dim_labels"]),
        dim_triplets=list(layout["dim_triplets"]),
    )


def _ensure_dim_labels(dim_labels, action_dim):
    """Return a label list of length `action_dim`, applying sensible defaults."""
    default_names = ["delta_x", "delta_y", "delta_z", "delta_yaw", "delta_gripper"]
    if dim_labels is None:
        dim_labels = []
    labels = list(dim_labels)
    if len(labels) < action_dim:
        for idx in range(len(labels), action_dim):
            labels.append(
                default_names[idx] if idx < len(default_names) else f"dim_{idx}"
            )
    else:
        labels = labels[:action_dim]
    return labels


def _add_3d_traces(
    fig,
    *,
    triplet,
    points,
    q_vals,
    labels,
    source_name,
    marker_style,
    is_random,
    selected_idx,
    show_colorbar,
    q_min,
    q_max,
    show_legend_entry=True,
    show_selected_legend=False,
    row,
    col,
):
    """Add candidate + (optional) selected traces for a 3D projection."""
    base_size = marker_style["size"]
    if is_random:
        candidate_size = max(base_size, 5)
    elif points.shape[0] > 1:
        candidate_size = 4
    else:
        candidate_size = base_size
    fig.add_trace(
        go.Scatter3d(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            mode="markers",
            marker=dict(
                size=candidate_size,
                symbol=marker_style["symbol"],
                color=q_vals,
                colorscale="Turbo",
                cmin=q_min,
                cmax=q_max,
                showscale=show_colorbar,
                colorbar=dict(title="Q-value") if show_colorbar else None,
                line=dict(width=0.25, color="black"),
            ),
            name=f"{source_name} ({'candidates' if points.shape[0] > 1 else 'action'})",
            legendgroup=source_name,
            text=[f"{source_name}: Q={q:.3f}" for q in q_vals],
            hovertemplate=(
                f"<b>{source_name}</b><br>"
                f"{labels[triplet[0]]}: %{{x:.3f}}<br>"
                f"{labels[triplet[1]]}: %{{y:.3f}}<br>"
                f"{labels[triplet[2]]}: %{{z:.3f}}<br>"
                "%{text}<extra></extra>"
            ),
            showlegend=show_legend_entry,
        ),
        row=row,
        col=col,
    )

    if points.shape[0] > 1 and selected_idx is not None:
        fig.add_trace(
            go.Scatter3d(
                x=[points[selected_idx, 0]],
                y=[points[selected_idx, 1]],
                z=[points[selected_idx, 2]],
                mode="markers",
                marker=dict(
                    size=candidate_size + 3,  # Larger than candidates
                    color=[q_vals[selected_idx]],
                    colorscale="Turbo",
                    cmin=q_min,
                    cmax=q_max,
                    symbol=marker_style["symbol"],  # Same symbol as candidates
                    line=dict(width=1, color="black"),
                ),
                name=f"{source_name} selected",
                legendgroup=f"{source_name}_selected",
                hovertemplate=(
                    f"<b>{source_name} selected</b><br>"
                    f"{labels[triplet[0]]}: %{{x:.3f}}<br>"
                    f"{labels[triplet[1]]}: %{{y:.3f}}<br>"
                    f"{labels[triplet[2]]}: %{{z:.3f}}<br>"
                    f"Q={q_vals[selected_idx]:.3f}<extra></extra>"
                ),
                showlegend=show_selected_legend,
            ),
            row=row,
            col=col,
        )


def _get_q_range(sources, cmin=None, cmax=None):
    all_qs = [
        np.asarray(src["q_values"]).reshape(-1)
        for src in sources
        if np.asarray(src["q_values"]).size > 0
    ]
    if not all_qs:
        return None, None
    q_values_concat = np.concatenate(all_qs, axis=0)
    q_min = q_values_concat.min() if cmin is None else cmin
    q_max = q_values_concat.max() if cmax is None else cmax
    if q_min == q_max:
        q_max = q_min + 1e-6
    return q_min, q_max


def build_state_combined_figure(
    sources,
    dim_labels,
    dim_triplets,
    cmin=None,
    cmax=None,
):
    """Build a single multi-panel figure (all 3D triplets + per-dim lines) for one state."""
    if not sources:
        return None

    action_dim = sources[0]["candidates"].shape[-1]
    labels = _ensure_dim_labels(dim_labels, action_dim)

    triplets = [t for t in (dim_triplets or []) if len(t) == 3 and max(t) < action_dim]
    if not triplets:
        if action_dim < 3:
            raise ValueError("Need at least 3 action dims to build combined figure.")
        triplets = [(0, 1, 2)]

    # Dimensions that show up in any triplet are already handled in 3D
    covered_dims = set()
    for triplet in triplets:
        covered_dims.update(triplet)
    remaining_dims = [d for d in range(action_dim) if d not in covered_dims]

    # Compute a shared Q range so all subplots use consistent coloring.
    q_min, q_max = _get_q_range(sources, cmin, cmax)
    if q_min is None:
        return None
    source_symbols = _assign_marker_symbols(sources)

    num_triplets = len(triplets)
    num_cols = num_triplets + len(remaining_dims)
    specs = [
        [{"type": "scene"} for _ in triplets] + [{"type": "xy"} for _ in remaining_dims]
    ]
    subplot_titles = [
        f"{labels[a]}-{labels[b]}-{labels[c]}" for (a, b, c) in triplets
    ] + [labels[d] for d in remaining_dims]
    # Allocate a bit more width to 3D plots; share residual across 2D plots.
    if remaining_dims:
        column_widths = [0.6 / len(triplets) for _ in triplets] + [
            0.4 / len(remaining_dims) for _ in remaining_dims
        ]
    else:
        column_widths = [1 / len(triplets)] * len(triplets)
    fig = make_subplots(
        rows=1,
        cols=num_cols,
        specs=specs,
        column_widths=column_widths,
        subplot_titles=subplot_titles,
    )

    selected_legend_shown = {
        src["name"]: False for src in sources if src.get("selected_idx") is not None
    }

    # 3D subplots (one per triplet)
    for triplet_idx, triplet in enumerate(triplets):
        col = triplet_idx + 1
        for source_idx, source in enumerate(sources):
            candidates = np.asarray(source["candidates"])
            q_vals = np.asarray(source["q_values"]).reshape(-1)
            if candidates.shape[0] != q_vals.shape[0]:
                raise ValueError(
                    f"Source '{source['name']}' has mismatched candidates ({candidates.shape}) "
                    f"and q_values ({q_vals.shape})."
                )
            _add_3d_traces(
                fig,
                triplet=triplet,
                points=candidates[:, triplet],
                q_vals=q_vals,
                labels=labels,
                source_name=source["name"],
                marker_style=source_symbols[source["name"]],
                is_random="random" in source["name"].lower(),
                selected_idx=source.get("selected_idx"),
                show_colorbar=triplet_idx == 0 and source_idx == 0,
                show_legend_entry=(triplet_idx == 0),
                show_selected_legend=(
                    source.get("selected_idx") is not None
                    and not selected_legend_shown.get(source["name"], False)
                ),
                q_min=q_min,
                q_max=q_max,
                row=1,
                col=col,
            )
            if source.get("selected_idx") is not None:
                selected_legend_shown[source["name"]] = True
        fig.update_scenes(
            row=1,
            col=col,
            xaxis=dict(range=[-1, 1], title=labels[triplet[0]]),
            yaxis=dict(range=[-1, 1], title=labels[triplet[1]]),
            zaxis=dict(range=[-1, 1], title=labels[triplet[2]]),
        )

    # 2D projections for dimensions not in any triplet (dim vs Q)
    for idx, dim in enumerate(remaining_dims):
        col = num_triplets + idx + 1
        label = labels[dim]
        for source in sources:
            candidates = np.asarray(source["candidates"])
            q_vals = np.asarray(source["q_values"]).reshape(-1)
            x_vals = candidates[:, dim]
            style = source_symbols[source["name"]]
            is_random = "random" in source["name"].lower()
            if is_random:
                candidate_size = max(style["size"], 5)
            elif candidates.shape[0] > 1:
                candidate_size = 4
            else:
                candidate_size = style["size"]
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=q_vals,
                    mode="markers",
                    marker=dict(
                        size=candidate_size,
                        symbol=style["symbol"],
                        color=q_vals,
                        colorscale="Turbo",
                        cmin=q_min,
                        cmax=q_max,
                        line=dict(width=0.5, color="black"),
                    ),
                    name=source["name"],
                    legendgroup=source["name"],
                    text=[f"{source['name']}: Q={q:.3f}" for q in q_vals],
                    hovertemplate=(
                        f"<b>{source['name']}</b><br>"
                        f"{label}: %{{x:.3f}}<br>"
                        "Q: %{y:.3f}<extra></extra>"
                    ),
                    showlegend=False,
                ),
                row=1,
                col=col,
            )
            if source.get("selected_idx") is not None:
                sel_idx = int(source["selected_idx"])
                fig.add_trace(
                    go.Scatter(
                        x=[x_vals[sel_idx]],
                        y=[q_vals[sel_idx]],
                        mode="markers",
                        marker=dict(
                            size=candidate_size + 3,  # Larger than candidates
                            color=[q_vals[sel_idx]],
                            colorscale="Turbo",
                            cmin=q_min,
                            cmax=q_max,
                            symbol=style["symbol"],  # Same symbol as candidates
                            line=dict(width=1, color="black"),
                        ),
                        name=f"{source['name']} selected",
                        legendgroup=f"{source['name']}_selected",
                        hovertemplate=(
                            f"<b>{source['name']} selected</b><br>"
                            f"{label}: %{{x:.3f}}<br>"
                            f"Q: {q_vals[sel_idx]:.3f}<extra></extra>"
                        ),
                        showlegend=(
                            not selected_legend_shown.get(source["name"], False)
                        ),
                    ),
                    row=1,
                    col=col,
                )
                if source.get("selected_idx") is not None:
                    selected_legend_shown[source["name"]] = True
        fig.update_yaxes(
            title_text="Q-value",
            range=[q_min, q_max],
            autorange=False,
            row=1,
            col=col,
        )
        fig.update_xaxes(
            title_text=label if idx == len(remaining_dims) - 1 else "",
            range=[-1, 1],
            autorange=False,
            row=1,
            col=col,
        )

    fig.update_layout(
        height=600,
        margin=dict(l=0, r=0, b=0, t=80),
        legend=LEGEND_STYLE,
        uirevision="combined_plot",
    )
    # Ensure each 3D subplot keeps axis limits
    for triplet_idx, triplet in enumerate(triplets):
        col = triplet_idx + 1
        fig.update_scenes(
            row=1,
            col=col,
            xaxis=dict(range=[-1, 1], title=labels[triplet[0]]),
            yaxis=dict(range=[-1, 1], title=labels[triplet[1]]),
            zaxis=dict(range=[-1, 1], title=labels[triplet[2]]),
        )
    return fig


def visualize_action_candidates(all_episode_diagnostics, max_episodes_to_visualize=3):
    """Visualize candidate diagnostics with per-trajectory sliders."""

    if not all_episode_diagnostics:
        return []

    num_to_viz = min(max_episodes_to_visualize, len(all_episode_diagnostics))
    if len(all_episode_diagnostics) > num_to_viz:
        idxs = np.random.choice(len(all_episode_diagnostics), num_to_viz, replace=False)
        selected_trajectories = [all_episode_diagnostics[i] for i in sorted(idxs)]
    else:
        selected_trajectories = all_episode_diagnostics[:num_to_viz]

    # Filter out empty episodes
    selected_trajectories = [ep for ep in selected_trajectories if ep]
    if not selected_trajectories:
        return []

    outputs = []
    for traj_idx, trajectory in enumerate(selected_trajectories):
        traj_figs = []
        for diag in trajectory:
            try:
                fig = build_state_combined_figure(
                    sources=[
                        dict(
                            name=f"trajectory_{traj_idx}",
                            candidates=diag["candidates"],
                            q_values=diag["q_values"],
                            selected_idx=diag["selected_idx"],
                        )
                    ],
                    dim_labels=None,
                    dim_triplets=[(0, 1, 2)]
                    if diag["candidates"].shape[-1] >= 3
                    else [],
                )
            except ValueError:
                fig = None
            if fig is not None:
                traj_figs.append(wandb.Plotly(fig))
        if traj_figs:
            outputs.append((traj_idx, traj_figs))

    return outputs
