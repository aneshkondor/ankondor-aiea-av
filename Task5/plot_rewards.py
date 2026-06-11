import argparse
import glob
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def load_scalar(logdir, tag):
    event_files = glob.glob(os.path.join(logdir, "**", "events.out.tfevents.*"), recursive=True)
    run_dirs = sorted({os.path.dirname(ef) for ef in event_files})
    steps, values = [], []
    for(run_dir) in run_dirs:
        acc = EventAccumulator(run_dir)
        acc.Reload()
        if(tag in acc.Tags().get("scalars", [])):
            for(e) in acc.Scalars(tag):
                steps.append(e.step)
                values.append(e.value)
    paired = sorted(zip(steps, values))
    if(not paired):
        return [], []
    s, v = zip(*paired)
    return list(s), list(v)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logdir", default="tb_logs")
    p.add_argument("--out", default="reward_curve.png")
    args = p.parse_args()

    plt.figure(figsize=(8, 5))
    plotted = False
    tags = [("rollout/ep_rew_mean", "Training reward"), ("eval/mean_reward", "Eval reward")]
    for(tag, label) in tags:
        steps, values = load_scalar(args.logdir, tag)
        if(steps):
            plt.plot(steps, values, label=label, marker="o", markersize=3)
            plotted = True
            print(f"{tag}: {len(steps)} points, final={values[-1]:.1f}")
        else:
            print(f"{tag}: not found")

    if(not plotted):
        raise SystemExit("No reward scalars found. Did training log to this --logdir?")

    plt.xlabel("Timesteps")
    plt.ylabel("Episode reward")
    plt.title("PPO on CarRacing-v3")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")

if(__name__=="__main__"):
    main()