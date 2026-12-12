#!/usr/bin/env python3
"""Run the five SK experiments and export their measured results."""

import csv
import fcntl
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "practice2/results"
ENV_ANCHOR = "    raw_env = registry.load(ENV_NAME, config=env_cfg)"
PPO_ANCHOR = "    cfg_dict = build_runner_cfg(raw_env.observation_size)"
EXPERIMENTS = {
    "baseline": (1001, ""),
    "max_iters_500": (500, ""),
    "box_target_strong": (1001, "env_cfg.reward_config.scales.box_target = 40.0"),
    "qpos_strong": (1001, "env_cfg.reward_config.scales.robot_target_qpos = 30.0"),
    "learning_rate_3e4": (1001, 'cfg_dict["algorithm"]["learning_rate"] = 0.0003'),
}
EPISODE = re.compile(
    r"Эпизод (\d+)/10: reward = ([\d.eE+-]+), захват: ([✔✘]), "
    r"успех: ([✔✘]) \(расстояние до цели = ([\d.eE+-]+) м"
)


def training_command(name, folder):
    iterations, override = EXPERIMENTS[name]
    script = Path("train.py")
    if override:
        source = script.read_text(encoding="utf-8")
        if override.startswith("env_cfg."):
            anchor = ENV_ANCHOR
            replacement = f"    {override}\n{anchor}"
        else:
            anchor = PPO_ANCHOR
            replacement = f"{anchor}\n    {override}"
        if source.count(anchor) != 1:
            raise RuntimeError(f"Cannot locate the override point for {name}")
        script = folder / "train_variant.py"
        script.write_text(source.replace(anchor, replacement, 1), encoding="utf-8")
    return [
        "python3", "-u", str(script), "--exp_name", name, "--num_envs", "4096",
        "--max_iters", str(iterations), "--seed", "42",
    ]


def run_logged(command, folder, phase):
    marker = folder / f"{phase}.exit"
    if marker.is_file() and marker.read_text().strip() == "0":
        return
    with (folder / f"{phase}.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, env=child_env(), stdout=log, stderr=subprocess.STDOUT)
    marker.write_text(f"{result.returncode}\n")
    result.check_returncode()


def child_env():
    return {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }


def checkpoint_in(folder):
    checkpoints = [
        (int(match[1]), file)
        for file in folder.glob("model_*.pt")
        if (match := re.fullmatch(r"model_(\d+)\.pt", file.name))
    ]
    return max(checkpoints)[1]


def read_result(name, folder, command, checkpoint):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
    rewards = events.Scalars("Train/mean_reward")
    rates = events.Scalars("Loss/learning_rate")
    if not rewards or not math.isfinite(rewards[-1].value):
        raise RuntimeError(f"{name}: no finite final training reward")
    train_log = (folder / "train.log").read_text(encoding="utf-8")
    duration = re.search(r"Обучение завершено за (\d+) с", train_log)
    if not duration:
        raise RuntimeError(f"{name}: training completion or duration is missing")
    inference_log = (folder / "inference.log").read_text(encoding="utf-8")
    episodes = [
        (int(number), float(reward), int(grasp == "✔"), int(success == "✔"), float(distance))
        for number, reward, grasp, success, distance in EPISODE.findall(inference_log)
    ]
    if [ep[0] for ep in episodes] != list(range(1, 11)):
        raise RuntimeError(f"{name}: expected exactly ten inference episodes")
    mean_distance = sum(ep[4] for ep in episodes) / 10
    return {
        "name": name,
        "command": shlex.join(command),
        "override": EXPERIMENTS[name][1],
        "checkpoint": checkpoint.name,
        "reward": rewards[-1].value,
        "successes": sum(ep[3] for ep in episodes),
        "grasps": sum(ep[2] for ep in episodes),
        "seconds": int(duration[1]),
        "mean_distance": mean_distance,
        "episodes": episodes,
        "rewards": rewards,
        "rates": rates,
    }


def export_results(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RESULTS.mkdir(parents=True, exist_ok=True)
    base = next((row for row in rows if row["name"] == "baseline"), None)
    with (RESULTS / "experiments.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "experiment", "training_command", "override", "checkpoint", "train_mean_reward",
            "successes", "episodes", "grasps", "training_seconds", "mean_final_distance_m",
            "delta_mean_reward", "delta_sr_percentage_points",
        ])
        for row in rows:
            writer.writerow([
                row["name"], row["command"], row["override"], row["checkpoint"],
                f'{row["reward"]:.4f}', row["successes"], 10, row["grasps"], row["seconds"],
                f'{row["mean_distance"]:.4f}',
                f'{row["reward"] - base["reward"]:+.4f}' if base else "",
                (row["successes"] - base["successes"]) * 10 if base else "",
            ])
    with (RESULTS / "episodes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["experiment", "episode", "inference_reward", "grasp", "success", "final_distance_m"])
        writer.writerows((row["name"], *ep) for row in rows for ep in row["episodes"])

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    for row in rows:
        label = row["name"]
        axes[0].plot(
            [p.step for p in row["rewards"]], [p.value for p in row["rewards"]], label=label,
        )
        if label in {"baseline", "learning_rate_3e4"} and row["rates"]:
            axes[1].plot(
                [p.step for p in row["rates"]], [p.value for p in row["rates"]], label=label,
            )
    axes[0].set_ylabel("Training mean reward")
    axes[1].set_ylabel("PPO learning rate")
    for axis in axes:
        axis.set_xlabel("Training iteration")
        if axis.lines:
            axis.legend()
        axis.grid(alpha=0.25)
    fig.savefig(RESULTS / "learning-curves.png", dpi=160)
    plt.close(fig)


def run_experiment(name):
    folder = Path("logs") / name
    folder.mkdir(parents=True, exist_ok=True)
    command = training_command(name, folder)
    print(f"{name}: обучение", flush=True)
    run_logged(command, folder, "train")
    checkpoint = checkpoint_in(folder)
    print(f"{name}: инференс ({checkpoint.name})", flush=True)
    video = folder / "inference.mp4"
    run_logged([
        "python3", "-u", "inference.py", "--checkpoint", str(checkpoint),
        "--episodes", "10", "--seed", "42", "--record", str(video),
    ], folder, "inference")
    from imageio_ffmpeg import get_ffmpeg_exe

    subprocess.run([
        get_ffmpeg_exe(), "-hide_banner", "-nostdin", "-v", "error", "-xerror",
        "-i", str(video), "-map", "0:v:0", "-f", "null", "-",
    ], check=True)
    return read_result(name, folder, command, checkpoint)


def main():
    os.chdir(ROOT)
    Path("logs").mkdir(exist_ok=True)
    rows = []
    with Path("logs/practice2-sk.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        baseline_marker = Path("logs/baseline/train.exit")
        if "--wait-for-baseline" in sys.argv:
            while not baseline_marker.exists():
                time.sleep(20)
            if baseline_marker.read_text().strip() != "0":
                raise RuntimeError("The baseline already in progress failed. See logs/baseline/train.log.")
        failures = []
        for name in EXPERIMENTS:
            try:
                row = run_experiment(name)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                print(f"{name}: {error}", file=sys.stderr, flush=True)
                failures.append(name)
                continue
            rows.append(row)
            export_results(rows)
            print(f"{name}: результаты сохранены", flush=True)
        if failures:
            raise SystemExit(f"Опыты с ошибками: {', '.join(failures)}")


if __name__ == "__main__":
    main()
