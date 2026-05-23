import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import os
import yaml
from inductivebiasprobes import ModelConfig, Model
from inductivebiasprobes.paths import PHYSICS_DATA_DIR, PHYSICS_CONFIG_DIR
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import distance
sns.set()

from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib import colors as mcolors

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


PLANET_NAMES = ["Mercury", "Venus", "Earth", "Mars",
                "Jupiter", "Saturn", "Uranus", "Neptune"]
PLANET_COLORS = ["#B1B1B1", "#F5C16C", "#4EA3FF", "#C1440E",
                 "#F1E4B3", "#D8C17A", "#7FFFD4", "#4256FF"]

def load_model(checkpoint, model_type="gpt"):
    base_dir = Path(__file__).resolve().parent.parent.parent
    ckpt_path = base_dir / "checkpoints" / "physics" / model_type / checkpoint / "ckpt.pt"
    print(f"Loading checkpoint from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    checkpoint_model_args = checkpoint["model_args"]

    fixed_configs = {
        "model_type",
        "n_embd",
        "n_layer",
        "bias",
        "input_dim",
        "block_size",
        "input_vocab_size",
        "n_head",
        "dropout",
        "dt_rank",
        "d_state",
        "expand_factor",
        "d_conv",
        "dt_min",
        "dt_max",
        "dt_init",
        "dt_scale",
        "dt_init_floor",
        "rms_norm_eps",
        "conv_bias",
        "inner_layernorms",
    }
    mutable_configs = {
        "output_dim",
        "mask_id",
        "output_vocab_size",
        "pscan",
        "use_cuda",
    }
    all_configs = fixed_configs | mutable_configs
    load_model_args = {}
    for k in all_configs:
        if k in checkpoint_model_args:
            load_model_args[k] = checkpoint_model_args[k]

    model_config = ModelConfig(**load_model_args)
    model = Model(model_config)

    state_dict = checkpoint["model"]
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    model.config = model_config
    return model


def undiscretize_data(data, num_bins, min_value, max_value):
    lo, hi = min_value, max_value
    width = (hi - lo) / num_bins
    # Calculate the midpoint of each bin
    undiscretized_values = lo + (data + 0.5) * width
    return undiscretized_values


def farthest_point_sampling(candidates: np.ndarray, k: int, start_idx: int | None = None):
    """
    Pick k points from `candidates` (shape [N,2]) so that the minimum pairwise
    distance inside the picked set is as large as possible, using greedy FPS.

    Parameters
    ----------
    candidates : (N,2) float array
    k          : number of points to return
    start_idx  : optional index for the first point (defaults to random)

    Returns
    -------
    idx  : (k,) int array of indices into `candidates`
    pts  : (k,2) float array of the selected coordinates
    """
    N = len(candidates)
    if k >= N:
        return np.arange(N), candidates.copy()

    # Pre-compute the full distance matrix once (saves work for moderate N)
    D = distance.cdist(candidates, candidates, metric='euclidean')

    if start_idx is None:
        start_idx = np.random.randint(N)

    chosen = [start_idx]                          # indices we already have
    d_to_set = D[start_idx].copy()                # distance of every point to nearest chosen

    for _ in range(1, k):
        next_idx = np.argmax(d_to_set)            # farthest point so far
        chosen.append(next_idx)
        # update: distance to the new set is the min of old dist and dist to new point
        d_to_set = np.minimum(d_to_set, D[next_idx])

    chosen = np.array(chosen)
    return chosen, candidates[chosen]


def add_arrows_3d(ax, x, y, u, v, *, scale=1.0, linewidth=2.0,
                  color="k", alpha=1.0, arrow_length_ratio=0.13, label=None):
    z = np.zeros_like(x)
    w = np.zeros_like(u)
    ax.quiver(x, y, z,
              u * scale, v * scale, w,
              length=1, normalize=False,
              linewidth=linewidth,
              color=color,
              arrow_length_ratio=arrow_length_ratio,
              alpha=alpha)
    if label is not None:
        ax.plot([], [], [], color=color, linewidth=linewidth, label=label)


def setup_common(ax, planet_idx, title_suffix, arrow_u, arrow_v,
                 arrow_color, arrow_label,
                 xmin, xmax, ymin, ymax, zmin, zmax,
                 force_scale, planet_sizes, sun_size,
                 obs, timesteps_to_plot,
                 draw_title=True):
    planet_legend_name = PLANET_NAMES[planet_idx] if draw_title else None
    ax.scatter(obs[timesteps_to_plot, 0],
               obs[timesteps_to_plot, 1],
               zs=0, c=PLANET_COLORS[planet_idx],
               s=planet_sizes[planet_idx],
               label=planet_legend_name)

    add_arrows_3d(ax,
                  obs[timesteps_to_plot, 0],
                  obs[timesteps_to_plot, 1],
                  arrow_u, arrow_v,
                  scale=force_scale,
                  linewidth=3 if planet_idx == 2 else 2.5, # 2.25, 1.5
                  color=arrow_color,
                  arrow_length_ratio=0.20,
                  label=arrow_label)

    ax.scatter(0, 0, 0, s=sun_size, c="gold", edgecolors="darkorange", zorder=3)
    
    if draw_title:
        from matplotlib.lines import Line2D
        earth_marker_size = np.sqrt(planet_sizes[2])
        sun_handle = Line2D([], [], marker='o', linestyle='None',
                            markersize=earth_marker_size,
                            markerfacecolor='gold',
                            markeredgecolor='darkorange',
                            label="Sun")

    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_zlim(zmin, zmax)
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])

    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_edgecolor("#333333")
        pane.set_facecolor("black")
        pane.set_alpha(1.00)
        
    ax.view_init(elev=30, azim=45)

    if draw_title:
        ax.set_title(f"{PLANET_NAMES[planet_idx]} {title_suffix}",
                     color="black",
                     pad=-200, fontsize=35)

    handles, labels = ax.get_legend_handles_labels()
    custom_handles, custom_labels = [], []

    for h, l in zip(handles, labels):
        if l == PLANET_NAMES[planet_idx]:
            custom_handles.append(h)
            custom_labels.append(l)

    if draw_title:
        custom_handles.append(sun_handle)
        custom_labels.append("Sun")

    for h, l in zip(handles, labels):
        if l not in custom_labels:
            custom_handles.append(h)
            custom_labels.append(l)

    if draw_title: # just earth
        ncols = len(custom_handles)          # put every entry in one row
        leg = ax.legend(
                handles=custom_handles,
                labels=custom_labels,
                loc="upper center",          # start at the horizontal mid-point
                bbox_to_anchor=(0.5, 0.95),  # fine-tune position just above the axes
                ncol=ncols,                  # ***makes it horizontal***
                facecolor="white",
                fontsize=20,
                handlelength=1.2,
                handletextpad=0.4,
                columnspacing=0.8            # (optional) space between columns
        )

    else: # other planets
        leg = ax.legend(handles=custom_handles, labels=custom_labels,
                        loc="upper center",
                        facecolor="white",
                        fontsize=35,
                        handlelength=1.2, handletextpad=0.4)

    for txt in leg.get_texts():
        txt.set_color("black")


def make_force_pictures(all_preds_lssar, all_preds_softmax, all_truth, all_obs):
    """Generate 3-panel comparison: Ground Truth, LSSAR, Softmax."""
    force_scale = 18 
    plt.style.use("dark_background")
    plt.rcParams.update({
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "grid.color": "#444444",
        "grid.alpha": 0.4,
        "legend.framealpha": 0.8,
        "text.color": "black",
        "xtick.color": "black",
        "ytick.color": "black",
    })

    num_to_plot = 40
    smas = [0.387, 0.723, 1.000, 1.524, 5.203, 9.537, 19.189, 30.069]
    planet_sizes = {0: 100, 1: 200, 2: 300, 3: 150, 4: 300, 5: 300, 6: 250, 7: 250}

    for planet_idx in range(8):
        force = all_truth[planet_idx]
        lssar_force = all_preds_lssar[planet_idx]
        softmax_force = all_preds_softmax[planet_idx]
        obs = all_obs[planet_idx]

        timesteps_to_plot, _ = farthest_point_sampling(obs, num_to_plot)

        orbit_scale = smas[-1] / smas[planet_idx]

        obs = orbit_scale * obs

        sun_size = 3600 if planet_idx == 2 else 800 - 700 * planet_idx / 7
        xmin, xmax = obs[:, 0].min() + 5, obs[:, 0].max() - 5
        ymin, ymax = obs[:, 1].min() + 5, obs[:, 1].max() - 5
        zmin, zmax = -25, 25

        # 3 panels instead of 2
        figsize = (21, 8) if planet_idx != 2 else (30, 10)
        fig = plt.figure(figsize=figsize)
        ax_true = fig.add_subplot(1, 3, 1, projection="3d")
        ax_lssar = fig.add_subplot(1, 3, 2, projection="3d")
        ax_softmax = fig.add_subplot(1, 3, 3, projection="3d")
        
        draw_titles = (planet_idx == 2)
        if planet_idx != 2:                    # 2 → Earth
            fig.subplots_adjust(wspace=0.05,   
                                left=0.03,     
                                right=0.97)
        else:
            fig.subplots_adjust(wspace=-0.15,   
                                left=0.03,      
                                right=0.97)

        # Ground Truth (left)
        setup_common(ax_true, planet_idx, "(Ground Truth)",
                     force[timesteps_to_plot, 0],
                     force[timesteps_to_plot, 1],
                     "#00A0C0", "True force",
                     xmin, xmax, ymin, ymax, zmin, zmax,
                     force_scale, planet_sizes, sun_size,
                     obs, timesteps_to_plot,
                     draw_title=draw_titles)

        # LSSAR (middle)
        setup_common(ax_lssar, planet_idx, "(LSSAR)",
                     lssar_force[timesteps_to_plot, 0],
                     lssar_force[timesteps_to_plot, 1],
                     "#FF1493", "LSSAR predicted",
                     xmin, xmax, ymin, ymax, zmin, zmax,
                     force_scale, planet_sizes, sun_size,
                     obs, timesteps_to_plot,
                     draw_title=draw_titles)

        # Softmax (right)
        setup_common(ax_softmax, planet_idx, "(Softmax)",
                     softmax_force[timesteps_to_plot, 0],
                     softmax_force[timesteps_to_plot, 1],
                     "#FFA500", "Softmax predicted",
                     xmin, xmax, ymin, ymax, zmin, zmax,
                     force_scale, planet_sizes, sun_size,
                     obs, timesteps_to_plot,
                     draw_title=draw_titles)

        if planet_idx != 2:
            center_x = 0.5
            fig.text(center_x, 0.87,
                     PLANET_NAMES[planet_idx],
                     color="black",
                     fontsize=50, ha="center", va="bottom")  # Titles for non earth planets

        os.makedirs("figs", exist_ok=True)
        fig_dir = "figs"
        out_path = os.path.join(fig_dir, f"force_{PLANET_NAMES[planet_idx].lower()}.pdf")
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)




def add_arrow(ax, x, y, u, v, scale, color, alpha=1.0):
    """Plot a single 3D arrow at z=0, with per-arrow alpha."""
    return ax.quiver(
        [x], [y], [0],
        [u*scale], [v*scale], [0],
        length=1, normalize=False,
        color=color,
        linewidth=2.5, arrow_length_ratio=0.1,
        alpha=alpha
    )


def make_force_animation(all_preds_lssar, all_preds_softmax, all_truth, all_obs, planet_idx=2):
    """Generate 3-panel animation: Ground Truth, LSSAR, Softmax."""
    # Reset rcparams to default
    plt.rcParams.update(plt.rcParamsDefault)
    
    force_scale = 18
    save_dir = "figs"
    gif_name    = f"forces_{PLANET_NAMES[planet_idx].lower()}.gif"

    plt.style.use("dark_background")
    plt.rcParams.update({
        "axes.facecolor":    "#111111",
        "figure.facecolor":  "black",
        "grid.color":        "#444444",
        "grid.alpha":        0.4,
        "legend.framealpha": 0.8,
        "text.color":        "white",
        "xtick.color":       "white",
        "ytick.color":       "white",
    })

    force_true  = all_truth[planet_idx]
    force_lssar = all_preds_lssar[planet_idx]
    force_softmax = all_preds_softmax[planet_idx]
    obs         = all_obs[planet_idx]

    # Only include the first 100 timesteps.  
    timesteps = np.arange(0, len(obs), 2)
    timesteps = timesteps[:100]

    # rescale so all orbits fit nicely
    smas        = [0.387,0.723,1.000,1.524,5.203,9.537,19.189,30.069]
    scale       = smas[-1] / smas[planet_idx]
    obs         = scale * obs

    # axis limits
    xmin, xmax = obs[:, 0].min() + 5, obs[:, 0].max() - 5
    ymin, ymax = obs[:, 1].min() + 5, obs[:, 1].max() - 5
    zmin, zmax = -25, 25  # same for all

    # ——— Set up figure & static elements (3 panels) ———
    fig = plt.figure(figsize=(21, 8), facecolor="black")
    ax_t = fig.add_subplot(1, 3, 1, projection="3d", facecolor="black")
    ax_lssar = fig.add_subplot(1, 3, 2, projection="3d", facecolor="black")
    ax_softmax = fig.add_subplot(1, 3, 3, projection="3d", facecolor="black")

    for ax in (ax_t, ax_lssar, ax_softmax):
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_zlim(zmin, zmax)
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
        ax.view_init(elev=30, azim=45)
        ax.scatter(0,0,0, s=7000,  
                   c="gold", edgecolors="darkorange", zorder=3,
                   alpha=0.6)
        ax.tick_params(colors="white")

        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_edgecolor("#333333")
            pane.set_facecolor("#111111")
            pane.set_alpha(1.00)

    ax_t.set_title("Ground Truth", fontsize=28, y=1.05)
    ax_lssar.set_title("LSSAR", fontsize=28, y=1.05)
    ax_softmax.set_title("Softmax", fontsize=28, y=1.05)

    true_color = "#00FFFF"   # cyan
    lssar_color = "#FF1493"  # magenta
    softmax_color = "#FFA500"  # orange
    
    true_handle = Line2D([0],[0], color=true_color, lw=2, label="True force")
    lssar_handle = Line2D([0],[0], color=lssar_color, lw=2, label="LSSAR")
    softmax_handle = Line2D([0],[0], color=softmax_color, lw=2, label="Softmax")

    # proxy for the planet
    earth_handle = Line2D(
        [], [], 
        marker='o', linestyle='None', 
        markersize=10,
        markerfacecolor=PLANET_COLORS[planet_idx],
        label=PLANET_NAMES[planet_idx]
    )

    # proxy for the sun
    sun_handle = Line2D(
        [], [], 
        marker='o', linestyle='None', 
        markersize=12,
        markeredgecolor='darkorange',
        markerfacecolor='gold',
        label='Sun'
    )

    ax_t.legend(handles=[earth_handle, sun_handle, true_handle],
                loc="upper center", ncols=3, fontsize=16,
                handlelength=1.2, handletextpad=0.4, columnspacing=0.8,
                bbox_to_anchor=(0.5, 0.93))
    ax_lssar.legend(handles=[earth_handle, sun_handle, lssar_handle],
                loc="upper center", ncols=3, fontsize=16,
                handlelength=1.2, handletextpad=0.4, columnspacing=0.8,
                bbox_to_anchor=(0.5, 0.93))
    ax_softmax.legend(handles=[earth_handle, sun_handle, softmax_handle],
                loc="upper center", ncols=3, fontsize=16,
                handlelength=1.2, handletextpad=0.4, columnspacing=0.8,
                bbox_to_anchor=(0.5, 0.93))


    dynamic_artists = []
    HISTORY = 25  # fade length in frames 
    def update(i):
        # clear old artists
        for art in dynamic_artists:
            art.remove()
        dynamic_artists.clear()

        # only keep the last HISTORY frames
        start_k = max(0, i - HISTORY)
        for k in range(start_k, i + 1):
            t = timesteps[k]
            x, y = obs[t]

            # age = how many frames ago this obs was drawn
            age = i - k
            max_planet_alpha = 0.3
            force_alpha = 1.0 - (age / HISTORY)
            planet_alpha = max_planet_alpha - (age / HISTORY) * max_planet_alpha
            # clamp just in case
            force_alpha = max(0.0, min(1.0, force_alpha))
            planet_alpha = max(0.0, min(max_planet_alpha, planet_alpha))

            # RGBA color for quiver
            true_rgba = mcolors.to_rgba(true_color, force_alpha)
            lssar_rgba = mcolors.to_rgba(lssar_color, force_alpha)
            softmax_rgba = mcolors.to_rgba(softmax_color, force_alpha)

            # draw true force
            a_t = ax_t.quiver(
                [x], [y], [0],
                [force_true[t,0]*force_scale],
                [force_true[t,1]*force_scale],
                [0], length=1, normalize=False,
                color=[true_rgba], linewidth=3., 
                arrow_length_ratio=0.2 
            )
            s_t = ax_t.scatter(
                x, y, 0,
                c=[PLANET_COLORS[planet_idx]],
                s=300,
                alpha=planet_alpha,
                zorder=5
            )

            # draw LSSAR force
            a_lssar = ax_lssar.quiver(
                [x], [y], [0],
                [force_lssar[t,0]*force_scale],
                [force_lssar[t,1]*force_scale],
                [0], length=1, normalize=False,
                color=[lssar_rgba], linewidth=3., 
                arrow_length_ratio=0.2
            )
            s_lssar = ax_lssar.scatter(
                x, y, 0,
                c=[PLANET_COLORS[planet_idx]],
                s=300, 
                alpha=planet_alpha,
                zorder=5
            )

            # draw Softmax force
            a_softmax = ax_softmax.quiver(
                [x], [y], [0],
                [force_softmax[t,0]*force_scale],
                [force_softmax[t,1]*force_scale],
                [0], length=1, normalize=False,
                color=[softmax_rgba], linewidth=3., 
                arrow_length_ratio=0.2
            )
            s_softmax = ax_softmax.scatter(
                x, y, 0,
                c=[PLANET_COLORS[planet_idx]],
                s=300, 
                alpha=planet_alpha,
                zorder=5
            )

            dynamic_artists.extend([a_t, s_t, a_lssar, s_lssar, a_softmax, s_softmax])

    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.02)

    # ——— Build FuncAnimation ———
    anim = FuncAnimation(fig, update,
                         frames=len(timesteps),
                         interval=500,  # ms between frames
                         blit=False)

    # ——— Save GIF to disk ———
    anim.save(os.path.join(save_dir, gif_name), writer=PillowWriter(fps=12), dpi=75) 
    print(f"Saved GIF at {os.path.join(save_dir, gif_name)}")


def main():
    parser = argparse.ArgumentParser(description="Plot force predictions")
    parser.add_argument("--lssar_checkpoint", type=str, default="next_token_pt_force_vector_transfer",
                        help="LSSAR checkpoint name")
    parser.add_argument("--softmax_checkpoint", type=str, default="next_token_pt_force_vector_transfer",
                        help="Softmax checkpoint name")
    args = parser.parse_args()
    
    # Load LSSAR model
    print("Loading LSSAR model...")
    model_lssar = load_model(args.lssar_checkpoint, "lssar")
    model_lssar.eval()
    
    # Load Softmax model
    print("Loading Softmax model...")
    model_softmax = load_model(args.softmax_checkpoint, "softmax")
    model_softmax.eval()

    with (PHYSICS_CONFIG_DIR / ("force_vector_config.yaml")).open("r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    obs = np.load(PHYSICS_DATA_DIR / "obs_solar_system_two_body.npy")
    true_state = np.load(PHYSICS_DATA_DIR / "state_solar_system_two_body.npy")
    true_force_vectors = np.load(PHYSICS_DATA_DIR / "force_vector_solar_system_two_body.npy")

    all_preds_lssar = []
    all_preds_softmax = []
    all_truth = []
    all_obs = []
    
    for planet_idx in range(obs.shape[0]):
        x = torch.from_numpy(obs[planet_idx]).long().unsqueeze(0)[:, :-1, :]
        
        # LSSAR predictions
        with torch.no_grad():
            logits_lssar = model_lssar(x)
            x_lssar, y_lssar = logits_lssar[0, :, 0], logits_lssar[0, :, 1]
        
        # Softmax predictions
        with torch.no_grad():
            logits_softmax = model_softmax(x)
            x_softmax, y_softmax = logits_softmax[0, :, 0], logits_softmax[0, :, 1]

        preds_lssar = np.stack([x_lssar.cpu().numpy(), y_lssar.cpu().numpy()], axis=-1)
        preds_softmax = np.stack([x_softmax.cpu().numpy(), y_softmax.cpu().numpy()], axis=-1)
        truth = true_force_vectors[planet_idx][:-1, :2]
        
        # Remove sun indices
        preds_lssar = preds_lssar[1::2, :]
        preds_softmax = preds_softmax[1::2, :]
        truth = truth[1::2, :]
        planet_obs = undiscretize_data(obs[planet_idx, :-1, :][1::2, :], config["input_vocab_size"] - 3, -50, 50)
        
        all_preds_lssar.append(preds_lssar)
        all_preds_softmax.append(preds_softmax)
        all_truth.append(truth)
        all_obs.append(planet_obs)

    # Make the 3-panel comparison pictures
    print("Generating 3-panel comparison (Ground Truth, LSSAR, Softmax)...")
    make_force_pictures(all_preds_lssar, all_preds_softmax, all_truth, all_obs)
    
    # For animation, use LSSAR predictions (can be extended for 3-panel animation if needed)
    print("Generating 3-panel force animation (Ground Truth, LSSAR, Softmax)...")
    make_force_animation(all_preds_lssar, all_preds_softmax, all_truth, all_obs)


if __name__ == "__main__":
    main()