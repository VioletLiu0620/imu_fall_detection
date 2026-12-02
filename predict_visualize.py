import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from model import FallDetection1D
from load_phone_data import load_phone_date, to_window, CONSTANT, TRIM_END

CHECKPOINT = "best_mag.pth"
DATA_DIR = "phone_data"
OUT_DIR = "results"

model = FallDetection1D(input_shape=1, output_shape=3, hidden_units=32)
model(torch.zeros(1, 1, 256))
model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
model.eval()


def predict(folder):
    desired_mag, desired_time = load_phone_date(folder)
    windows, center_time = to_window(desired_mag, desired_time)

    with torch.inference_mode():
        prob = torch.softmax(model(windows), dim=1).numpy()

    return desired_mag, desired_time, center_time, prob


def has_fall(prob):
    pred_class = prob.argmax(axis=1)
    is_fall = pred_class == 2

    for i in range(len(is_fall) - 1):
        if is_fall[i] and is_fall[i + 1]:
            return True
    return False


def load_xyz(folder):
    acc = pd.read_csv(f"{folder}/Accelerometer.csv")
    gra = pd.read_csv(f"{folder}/Gravity.csv")
    merged = pd.merge(acc, gra, on="time", suffixes=("_acc", "_gra"))

    time = merged["seconds_elapsed_acc"].to_numpy()
    total = (merged[["x_acc", "y_acc", "z_acc"]].to_numpy()
             + merged[["x_gra", "y_gra", "z_gra"]].to_numpy()) / 9.81

    keep = time < time[-1] - TRIM_END
    return time[keep], total[keep]


def short_name(folder_name):
    return folder_name.split("-")[0]


def animate_for_video(folder, label, truth, pred, out_path, fps=20):
    time, total = load_xyz(folder)
    desired_mag, desired_time, center_time, prob = predict(folder)
    is_fall_window = prob.argmax(axis=1) == 2

    truth_text = "FALL" if truth else "ADL"
    pred_text = "FALL" if pred else "ADL"
    correct = truth == pred

    fig, ax = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)

    fig.suptitle(label, fontsize=14, fontweight="bold", y=0.995)
    fig.text(0.01, 0.955, f"True: {truth_text}", fontsize=13, fontweight="bold",
             color="white", bbox=dict(facecolor="dimgray", edgecolor="none", pad=6))
    fig.text(0.22, 0.955, f"Model: {pred_text}", fontsize=13, fontweight="bold", color="white",
             bbox=dict(facecolor="red" if pred else "green", edgecolor="none", pad=6))
    fig.text(0.99, 0.955, "CORRECT" if correct else "WRONG", fontsize=13, fontweight="bold",
             ha="right", color="green" if correct else "red")

    ax[0].plot(time, total[:, 0], label="x")
    ax[0].plot(time, total[:, 1], label="y")
    ax[0].plot(time, total[:, 2], label="z")
    ax[0].set_ylabel("acceleration (g)")
    ax[0].legend(loc="upper right")

    ax[1].plot(desired_time, desired_mag / CONSTANT, color="black")
    ax[1].axhline(1, ls="--", color="gray")
    ax[1].set_ylabel("magnitude (g)")

    step_half = (center_time[1] - center_time[0]) / 2 if len(center_time) > 1 else 0.08
    for t, f in zip(center_time, is_fall_window):
        if f:
            ax[2].axvspan(t - step_half, t + step_half, color="red", alpha=0.15, lw=0)
    ax[2].plot(center_time, prob[:, 2], label="P(fall)", lw=2, color="red")
    ax[2].plot(center_time, prob[:, 1], label="P(pre-fall)", lw=1, color="orange")
    ax[2].set_ylim(0, 1)
    ax[2].set_ylabel("probability")
    ax[2].set_xlabel("time (s)   (red shading = window predicted as fall)")
    ax[2].legend(loc="upper right")

    for a in ax:
        a.grid(alpha=0.3)

    lines = [a.axvline(time[0], color="blue", lw=1.5) for a in ax]
    plt.tight_layout(rect=(0, 0, 1, 0.93))

    frames = np.arange(time[0], time[-1], 1 / fps)

    def update(t):
        for line in lines:
            line.set_xdata([t, t])
        return lines

    anim = FuncAnimation(fig, update, frames=frames, blit=True)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close()


if __name__ == "__main__":
    os.makedirs(f"{OUT_DIR}/correct", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/wrong", exist_ok=True)

    names = sorted(n for n in os.listdir(DATA_DIR) if os.path.isdir(f"{DATA_DIR}/{n}"))
    rows = []

    for name in names:
        folder = f"{DATA_DIR}/{name}"
        label = short_name(name)
        desired_mag, desired_time, center_time, prob = predict(folder)

        truth = label.startswith("fall")
        pred = has_fall(prob)
        correct = truth == pred

        truth_text = "FALL" if truth else "ADL"
        pred_text = "FALL" if pred else "ADL"
        sub = "correct" if correct else "wrong"
        out_path = f"{OUT_DIR}/{sub}/{label}__true-{truth_text}__pred-{pred_text}.gif"

        animate_for_video(folder, label, truth, pred, out_path)

        rows.append((label, truth_text, pred_text, prob[:, 2].max(), sub))
        print(f"{label:18s} true: {truth_text:4s}  pred: {pred_text:4s}  max P(fall): {prob[:, 2].max():.2f}  {sub}")

    falls = [r for r in rows if r[1] == "FALL"]
    adls = [r for r in rows if r[1] == "ADL"]
    detected = sum(r[2] == "FALL" for r in falls)
    false_alarms = sum(r[2] == "FALL" for r in adls)
    correct_total = sum(r[4] == "correct" for r in rows)

    lines = [f"{'recording':18s}  {'true':4s}  {'pred':4s}  {'max P(fall)':>11s}  result"]
    for label, t, p, m, sub in rows:
        lines.append(f"{label:18s}  {t:4s}  {p:4s}  {m:11.2f}  {sub}")
    lines.append("")
    lines.append(f"Falls detected:  {detected}/{len(falls)}")
    lines.append(f"False alarms:    {false_alarms}/{len(adls)}")
    lines.append(f"Overall correct: {correct_total}/{len(rows)}")
    summary = "\n".join(lines)

    with open(f"{OUT_DIR}/summary.txt", "w") as f:
        f.write(summary + "\n")
    print("\n" + summary)
