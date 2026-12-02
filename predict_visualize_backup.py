import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

from model import FallDetection1D
from load_phone_data import load_phone_date, to_window, CONSTANT

CHECKPOINT = "best_mag.pth"
DATA_DIR = "phone_data"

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


def plot_recording(folder):
    desired_mag, desired_time, center_time, prob = predict(folder)

    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)

    ax[0].plot(desired_time, desired_mag / CONSTANT)
    ax[0].set_ylabel("acceleration (g)")
    ax[0].set_title(os.path.basename(folder))

    ax[1].plot(center_time, prob[:, 2], label="P(fall)", lw=2)
    ax[1].plot(center_time, prob[:, 1], label="P(pre-fall)", lw=1)
    ax[1].set_ylim(0, 1)
    ax[1].set_ylabel("probability")
    ax[1].set_xlabel("time (s)")
    ax[1].legend()

    plt.tight_layout()
    plt.savefig(f"{folder}.png", dpi=150)
    plt.close()


def load_xyz(folder):
    acc = pd.read_csv(f"{folder}/Accelerometer.csv")
    gra = pd.read_csv(f"{folder}/Gravity.csv")
    merged = pd.merge(acc, gra, on="time", suffixes=("_acc", "_gra"))

    time = merged["seconds_elapsed_acc"].to_numpy()
    total = (merged[["x_acc", "y_acc", "z_acc"]].to_numpy()
             + merged[["x_gra", "y_gra", "z_gra"]].to_numpy()) / 9.81
    return time, total


def animate_for_video(folder, fps=20):
    time, total = load_xyz(folder)
    desired_mag, desired_time, center_time, prob = predict(folder)

    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)

    ax[0].plot(time, total[:, 0], label="x")
    ax[0].plot(time, total[:, 1], label="y")
    ax[0].plot(time, total[:, 2], label="z")
    ax[0].set_ylabel("acceleration (g)")
    ax[0].set_title(os.path.basename(folder))
    ax[0].legend(loc="upper right")

    ax[1].plot(desired_time, desired_mag / CONSTANT, color="black")
    ax[1].axhline(1, ls="--", color="gray")
    ax[1].set_ylabel("magnitude (g)")

    ax[2].plot(center_time, prob[:, 2], label="P(fall)", lw=2, color="red")
    ax[2].plot(center_time, prob[:, 1], label="P(pre-fall)", lw=1, color="orange")
    ax[2].set_ylim(0, 1)
    ax[2].set_ylabel("probability")
    ax[2].set_xlabel("time (s)")
    ax[2].legend(loc="upper right")

    for a in ax:
        a.grid(alpha=0.3)

    lines = [a.axvline(time[0], color="blue", lw=1.5) for a in ax]
    plt.tight_layout()

    frames = np.arange(time[0], time[-1], 1 / fps)

    def update(t):
        for line in lines:
            line.set_xdata([t, t])
        return lines

    anim = FuncAnimation(fig, update, frames=frames, blit=True)
    anim.save(f"{folder}_video.gif", writer=PillowWriter(fps=fps))
    plt.close()


if __name__ == "__main__":
    names = sorted(n for n in os.listdir(DATA_DIR) if os.path.isdir(f"{DATA_DIR}/{n}"))
    correct = 0

    for name in names:
        folder = f"{DATA_DIR}/{name}"
        desired_mag, desired_time, center_time, prob = predict(folder)

        truth = name.startswith("fall")
        pred = has_fall(prob)
        if truth == pred:
            correct += 1

        animate_for_video(folder)

        truth_text = "FALL" if truth else "ADL"
        pred_text = "FALL" if pred else "ADL"
        result = "correct" if truth == pred else "wrong"
        print(f"{name:20s} true: {truth_text:4s}  pred: {pred_text:4s}  max P(fall): {prob[:, 2].max():.2f}  {result}")

    print(f"\n{correct}/{len(names)} recordings correct")
