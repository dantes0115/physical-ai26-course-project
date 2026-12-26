"""Make the report figures in report/figures/.

Run from the repository root in the general environment: .venv/bin/python report/make_figures.py
Needs data that is not in git: datasets/dantes0115/, stores/, and the recorded rollouts (ROLLOUTS below).
The training losses come from report/data/loss_history.csv, exported from Weights & Biases.
"""

import csv
import json
import os
import shutil
from pathlib import Path

import av
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

OUT = Path("report/figures")
DATA = Path("datasets/dantes0115")
ROLLOUTS = Path(os.environ.get("ROLLOUTS", Path.home() / "physical-ai-logs/diag"))
BLUE, ORANGE, PINK, INK, MUTED, GRID = "#257de0", "#f47230", "#ee7fac", "#191919", "#666666", "#e4e4e4"
GREEN = "#0f6e55"
# Experiment -> (label, color). "2-half" is a random half of the round 2 demonstrations.
ROUND = {"1": ("Round 1 (150)", BLUE), "2-half": ("Round 2, half (154)", GREEN), "2": ("Round 2, all (309)", ORANGE)}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.titlesize": 9.5, "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)


def table(name):
    files = sorted((DATA / name / "data").rglob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def episode_frames(name, camera, episode, indices):
    """Decode the given frames of one episode."""
    root = DATA / name
    info = json.loads((root / "meta/info.json").read_text())
    meta = pd.concat([pd.read_parquet(f) for f in sorted((root / "meta/episodes").rglob("*.parquet"))])
    row = meta[meta.episode_index == episode].iloc[0]
    key = f"observation.images.{camera}"
    path = root / info["video_path"].format(video_key=key, chunk_index=int(row[f"videos/{key}/chunk_index"]),
                                            file_index=int(row[f"videos/{key}/file_index"]))
    start = round(float(row[f"videos/{key}/from_timestamp"]) * info["fps"])
    wanted, found = {start + i for i in indices}, {}
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        video.seek(int(start / info["fps"] / stream.time_base), stream=stream)
        for frame in video.decode(stream):
            n = round(float(frame.pts * stream.time_base) * info["fps"])
            if n in wanted:
                found[n] = frame.to_ndarray(format="rgb24")
            if n >= max(wanted):
                break
    return [found[start + i] for i in indices]


def strip(rows, titles, row_labels, name, width=7.2):
    """Grid of images: rows of frames with a title per column and a label per row."""
    n, m = len(rows), len(rows[0])
    fig, axes = plt.subplots(n, m, figsize=(width, width / m * 0.75 * n + 0.25), squeeze=False)
    for r, row in enumerate(rows):
        for c, image in enumerate(row):
            ax = axes[r][c]
            ax.imshow(Image.fromarray(image).resize((400, 300), Image.LANCZOS))
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if titles and r == 0:
                ax.set_title(titles[c], fontsize=8)
        axes[r][0].set_ylabel(row_labels[r], fontsize=8, color=INK)
    fig.subplots_adjust(wspace=0.03, hspace=0.04)
    fig.savefig(OUT / name, dpi=220, pil_kwargs={"quality": 88})
    plt.close(fig)


def coverage():
    """The figures written by `store.py verify` and `store.py compare`, copied unchanged."""
    for r, log in ((1, "20261225-092816"), (2, "20261225-162414")):
        src = Path(f"stores/cup-stacking-r{r}/figures")
        for axis, factor in (("object_pose", "blue_cup"), ("object_pose", "pink_cup"), ("image_augmentation", "rect_light")):
            shutil.copyfile(src / f"{axis}__{factor}.png", OUT / f"r{r}_verify_{factor}.png")
            shutil.copyfile(src / "compare" / f"{axis}__{log}__{factor}.png", OUT / f"r{r}_compare_{factor}.png")
    shutil.copyfile("stores/cup-stacking-r2-half/figures/compare/object_pose__20261226-041331__blue_cup.png",
                    OUT / "r2half_compare_blue_cup.png")


def loss():
    rows = list(csv.DictReader(open("report/data/loss_history.csv")))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, key, title in zip(axes, ("train_loss", "train_l1_loss"), ("train/loss (L1 + 10 × KL)", "train/l1_loss")):
        for r, (label, color) in ROUND.items():
            pts = [(int(x["step"]) / 1000, float(x[key])) for x in rows if x["round"] == r]
            ax.plot(*zip(*pts), color=color, lw=1.4, label=label)
        ax.set_yscale("log")
        ticks = [0.05, 0.1, 0.5, 1, 5] if key == "train_loss" else [0.04, 0.06, 0.1, 0.2, 0.4]
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("training step (thousands)"), ax.set_title(title, loc="left"), ax.set_xlim(0, 51)
    axes[0].set_ylabel("loss (log scale)"), axes[0].legend()
    fig.tight_layout()
    save(fig, "loss_curves.png")


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def rollout_counts():
    """{(experiment, step): successes} from outputs/rollout/."""
    counts = {}
    for f in sorted(Path("outputs/rollout").glob("*.jsonl")):
        lines = [json.loads(x) for x in f.read_text().splitlines()]
        parts = lines[0]["checkpoint"].split("/")
        runs = [x for x in lines if x["type"] == "episode"]
        assert len(runs) == 50 and lines[0]["seed"] == 42
        experiment = "1" if "-r1-" in parts[2] else "2-half" if "-r2-half-" in parts[2] else "2"
        counts[experiment, int(parts[-2])] = sum(x["status"] == "succeeded" for x in runs)
    return counts


def success():
    counts = rollout_counts()
    print(counts)
    steps = sorted({s for _, s in counts})
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for (r, (label, color)), dx in zip(ROUND.items(), (-0.29, 0, 0.29)):
        for i, s in enumerate(steps):
            if (r, s) not in counts:
                if r == "1":  # one label for both missing bars
                    ax.text(i - 0.145, 1.5, "not trained", ha="center", va="bottom", fontsize=7, color=MUTED)
                continue
            k = counts[r, s]
            lo, hi = wilson(k, 50)
            ax.bar(i + dx, 2 * k, 0.26, color=color, label=label if i == 0 else None)
            ax.plot([i + dx] * 2, [100 * lo, 100 * hi], color=INK, lw=1)
            ax.text(i + dx, 100 * hi + 2, f"{k}/50", ha="center", fontsize=8)
    ax.set_xticks(range(len(steps)), [f"{s // 1000}k" for s in steps])
    ax.set_ylim(0, 100), ax.set_xlabel("training steps of the checkpoint"), ax.set_ylabel("success rate (%)")
    ax.grid(axis="x", visible=False), ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "success_by_checkpoint.png")


def start_positions():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), sharey=True)
    for ax, r in zip(axes, (1, 2)):
        d = table(f"cup-stacking-r{r}")
        d = d[d.frame_index == 0]
        for cup, color, x0 in (("blue", BLUE, 8.80), ("pink", PINK, 9.00)):
            p = np.stack(d[f"object_position.{cup}_cup"])
            ax.scatter(p[:, 0], p[:, 1], s=11, color=color, lw=0.3, edgecolor="white", label=f"{cup} cup", zorder=3)
            ax.add_patch(plt.Rectangle((x0, 6.38), 0.2, 0.2, fill=False, ec=color, lw=1.2, ls="--", zorder=2))
        ax.set_title(f"Round {r}: {len(d)} episodes", loc="left")
        ax.set_xlabel("x (m)"), ax.set_aspect("equal"), ax.set_xlim(8.78, 9.22), ax.set_ylim(6.36, 6.60)
    axes[0].set_ylabel("y (m)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    save(fig, "start_positions.png")


def demonstration(episode=0):
    """Frames, and commanded vs measured joints, of one round 2 demonstration."""
    steps = [0, 160, 285, 390, 560, 694]
    names = ["start", "above blue cup", "grasp", "lift", "above pink cup", "end"]
    rows = [episode_frames("cup-stacking-r2", c, episode, steps) for c in ("front", "wrist")]
    strip(rows, [f"{n}\n{s / 60:.1f} s" for n, s in zip(names, steps)], ["front", "wrist"], "demo_frames.jpg")

    d = table("cup-stacking-r2")
    d = d[d.episode_index == episode]
    state, action, t = np.stack(d["observation.state"]), np.stack(d["action"]), d.frame_index / 60
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.1), sharex=True)
    for j, ax in enumerate(axes.flat):
        if j < 7:
            ax.plot(t, action[:, j], color=ORANGE, lw=2.0, label="action (target)")
            ax.plot(t, state[:, j], color=BLUE, lw=1.0, label="observation.state")
            ax.set_title(f"joint {j + 1} (rad)", loc="left", fontsize=8)
        else:
            ax.plot(t, action[:, 7], color=ORANGE, lw=2.0)
            ax.set_title("gripper command", loc="left", fontsize=8)
            ax.set_yticks([-1, 1], ["close", "open"])
        ax.tick_params(labelsize=7)
    for ax in axes[1]:
        ax.set_xlabel("time (s)", fontsize=8)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout()
    save(fig, "demo_joints.png")


def lighting():
    """First front frames of the round 2 episodes closest to the four corners of the light range."""
    d = table("cup-stacking-r2")
    d = d[d.frame_index == 0].reset_index(drop=True)
    light = np.stack(d["lighting.rect_light"])
    scaled = (light - [2500, 3000]) / [5500, 3500]
    chosen = [int(np.argmin(np.hypot(*(scaled - c).T))) for c in ((0, 0), (0, 1), (1, 0), (1, 1))]
    row = [episode_frames("cup-stacking-r2", "front", e, [0])[0] for e in chosen]
    strip([row], [f"intensity {light[e][0]:.0f}\n{light[e][1]:.0f} K" for e in chosen], [""], "lighting_examples.jpg")


def rollouts():
    """Cropped front-camera frames of evaluation runs; image k of a recording is simulation step 6 k."""
    def frames(run, steps, wrist=False):
        z = np.load(ROLLOUTS / f"{run}.npz")
        print(run, "success" if z["ok"][0] else "failure", len(z["T"]), "steps")
        last = len(z["V"]) - 1
        # Left half of each image: front camera, cropped to the arm and the cups. Right half: wrist camera.
        view = np.s_[:, 640:] if wrist else np.s_[90:315, 180:480]
        return [z["V"][last if s is None else min(s // 6, last)][view] for s in steps]

    # Runs are numbered from 1, as in the report; the files count from 0.
    for name, prefix, runs, steps in (
        ("rollout_failures_r1.jpg", "eval-30k-ep", (2, 4), (0, 160, 240, 300, 420, None)),
        ("rollout_success_r2.jpg", "r2-eval-ep", (1, 3), (0, 160, 280, 400, 520, None)),
    ):
        rows = [frames(f"{prefix}{run - 1:02d}", steps) for run in runs]
        strip(rows, ["end" if s is None else f"{s / 60:.1f} s" for s in steps], [f"run {run}" for run in runs], name)
    steps = (280, 400, 540, 600, 660, None)
    strip([frames("r2-eval-ep03", steps), frames("r2-eval-ep03", steps, wrist=True)],
          ["end" if s is None else f"{s / 60:.1f} s" for s in steps], ["front", "wrist"], "rollout_failure_r2.jpg")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for make in (coverage, loss, success, start_positions, demonstration, lighting, rollouts):
        make()
