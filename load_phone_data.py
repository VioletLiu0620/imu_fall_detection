import pandas as pd
import numpy as np
import torch

CONSTANT = 0.232
FREQ = 200
WINDOW = 256
TRIM_END = 2.0

def load_phone_date(folder):
    acc = pd.read_csv(f"{folder}/Accelerometer.csv")
    gra = pd.read_csv(f"{folder}/Gravity.csv")
    
    merged = pd.merge(acc, gra, on= "time", suffixes= ("_acc", "_gra") )
    
    time = merged["seconds_elapsed_acc"].to_numpy()
    
    total = (merged[["x_acc", "y_acc", "z_acc"]].to_numpy() + merged[["x_gra", "y_gra", "z_gra"]].to_numpy())
    
    mag = np.linalg.norm(total, axis=1) / 9.81 * CONSTANT
    
    keep = time < time[-1] - TRIM_END
    time = time[keep]
    mag = mag[keep]
    
    desired_time = np.arange(time[0], time[-1], 1/FREQ)
    
    desired_mag = np.interp(desired_time, time, mag)
    
    return desired_mag, desired_time

def to_window(desired_mag, desired_time, step=32):
    if len(desired_mag) < WINDOW:
        raise ValueError(f"recording too short: {len(desired_mag)/FREQ:.2f}s, need at least {WINDOW/FREQ:.2f}s")

    starts = np.arange(0, len(desired_mag) - WINDOW + 1, step)   # where each window begins: 0, 32, 64, ...

    windows = []
    for s in starts:
        windows.append(desired_mag[s:s + WINDOW])                # one window of 256 readings

    windows = np.stack(windows)                                  # (num_windows, 256)
    windows = windows[:, None, :]                                # (num_windows, 1, 256) for Conv1d
    center_time = desired_time[starts + WINDOW // 2]             # time at the middle of each window

    return torch.tensor(windows, dtype=torch.float32), center_time