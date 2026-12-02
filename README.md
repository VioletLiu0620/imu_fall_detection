# IMU Fall Detection

Detecting falls from phone accelerometer data with a small 1D CNN, trained on SisFall and tested on my own phone recordings.

This is an intro-level project built in about a week. I tried to be careful about each step and honest about what does not work yet.

## Overview

1. Train a 1D CNN on SisFall windows (1.28 s each) to classify **non-fall / pre-fall / fall**.
2. Convert my iPhone recordings (Sensor Logger) into the same format.
3. Slide the model over each recording and check whether it detects the fall.

## Data

**Training:** [SisFall](https://pmc.ncbi.nlm.nih.gov/articles/PMC5298771) via a preprocessed Kaggle version ([SisFall Enhanced](https://www.kaggle.com/datasets/nvnikhil0001/sisfall-enhanced)), labeled with the temporal annotations from [Musci et al. 2018](https://arxiv.org/abs/1804.04976).

| | windows | non-fall | pre-fall | fall |
|---|---|---|---|---|
| train | 77,871 | 74,937 | 696 | 2,238 |
| val | 20,233 | 19,463 | 221 | 549 |
| test | 18,884 | 18,180 | 157 | 547 |

Each window is 256 samples at 200 Hz (1.28 s) × 6 channels.

**Things I had to figure out, since the preprocessed files are not documented:**
- The files are raw binary: `x` is float32 → reshape to `(-1, 256, 6)`, `y` is one-hot int8 → reshape to `(-1, 3)`.
- Channels 0–2 are an accelerometer (they read gravity when still), channels 3–5 are the gyroscope (they read ~0 when still).
- 1 g = **0.232** in this dataset (from motionless windows and the median magnitude). The gyroscope scale is unknown.
- There are no subject IDs and the windows are shuffled, so the split is probably not by person.

**Testing on my phone:** 20 recordings with an iPhone clipped at my waist (Sensor Logger, 100 Hz), 10 falls onto a mattress and 10 everyday activities.

## Method

**Model:** small 1D CNN (BatchNorm → 2× Conv1d + ReLU → MaxPool → Dropout → Linear), trained with class-weighted cross-entropy (square-root of inverse class frequency), Adam (lr 1e-3), batch size 128, early stopping on validation loss. Validation and test are evaluated with macro-F1 because 96% of windows are non-fall.

**Why magnitude only:** the 6-channel model works best on SisFall, but I could not use it on my phone because the dataset does not document the axis mapping or gyroscope scale, and my phone's orientation differs. Acceleration magnitude √(x²+y²+z²) does not depend on orientation and needs only one calibration.

**Phone pipeline** (`load_phone_data.py`):
1. Add `Gravity.csv` back to `Accelerometer.csv` (Sensor Logger removes gravity, SisFall includes it).
2. Magnitude → divide by 9.81 → multiply by 0.232. Check: my phone's median is **0.2318**, the training median is **0.2320**.
3. Resample 100 Hz → 200 Hz, drop the last 2 s (stopping the recording), cut into 256-sample windows with step 32.
4. A recording counts as a fall if **2 consecutive windows** are predicted as fall.

## Results

**SisFall test set**

| model | fall recall | fall F1 | pre-fall F1 | macro-F1 |
|---|---|---|---|---|
| 6-channel (acc + gyro) | 0.927 | 0.877 | 0.263 | 0.709 |
| magnitude only | 0.731 | 0.655 | 0.173 | 0.603 |

**My phone recordings** (magnitude model)

| | result |
|---|---|
| falls detected | **8 / 10** |
| false alarms | **5 / 10** |

| works | struggles |
|---|---|
| forward falls 3/3, side falls 2/2, falls off bed 2/2 | backward falls 1/3 |
| walking 2/2, lying down 2/2 | jumps 0/2, picking up 0/2, sitting hard 1/2 |

Each recording has an animated plot (x, y, z / magnitude / P(fall)) with the model's decision, saved to `results/correct/` and `results/wrong/`. A summary is in `results/summary.txt`.

## Limitations

- **Magnitude can't see posture.** It measures how hard an impact is, not whether I ended up lying down, so jump landings look like falls.
- **Possible leakage in SisFall numbers.** No subject IDs, so I could not split by person.
- **Small, single-person test.** 20 clips, one person, falls onto a mattress (softer than real falls, especially backward).
- **Offline only.** Runs on recorded clips, not in real time yet.

## Next steps

1. Rebuild on the raw SisFall files with documented sensor units and a subject-wise split.
2. Use all 6 channels with rotation augmentation so the model can use posture and rotation.
3. Add posture after the impact (from the phone's gravity vector) to reduce false alarms.
4. Real-time streaming from the phone, and possibly MobilePoser poses as input.
5. Test on MobiFall / MobiAct, which were recorded with a phone in the pocket.

## Files

| file | what it does |
|---|---|
| `download_data.py` | downloads SisFall Enhanced from Kaggle into `data/` |
| `load_data.py` | loads and reshapes the binary files |
| `train.py` | dataloaders, train/val/test steps, early stopping |
| `model.py` | the 1D CNN |
| `main.py` | runs training |
| `load_phone_data.py` | converts a Sensor Logger recording into model windows |
| `predict_visualize.py` | runs the model on all recordings and makes the animated plots |
| `best_1128.pth` / `best_mag.pth` | 6-channel / magnitude checkpoints |

## How to run

```bash
pip install torch numpy pandas scikit-learn matplotlib tqdm kagglehub
python download_data.py
python main.py                  # train
python predict_visualize.py     # test on recordings in phone_data/<name>/
```

Recording folders should start with `fall_` or `adl_` (that's how the true label is read).
