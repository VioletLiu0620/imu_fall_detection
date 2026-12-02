import torch
import numpy as np
from torch import nn
from tqdm import tqdm
from model import FallDetection1D
from train import get_dataloaders, train

# device agnostic code
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Current Device: {device}")
torch.manual_seed(42)

# get all dataloaders
train_dataloader, val_dataloader, test_dataloader = get_dataloaders(BATCH_SIZE=128, N_WORKERS=0)

# load weights
w = np.loadtxt("data/sisfall/Three Classes/weights_3.txt")[::-1].copy()
w = w ** 0.5                                  # soften: [1.0, 10.4, 5.8]

# set up the model
model = FallDetection1D(input_shape=1,
                        output_shape=3,
                        hidden_units=32).to(device)

# dry run for lazy linear
model(torch.zeros(1, 1, 256, device=device))

loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32).to(device))
optimizer = torch.optim.Adam(model.parameters(), lr=0.001) # default lr

result = train(model= model,
                train_dataloader= train_dataloader,
                val_dataloader= val_dataloader,
                test_dataloader= test_dataloader,
                loss_fn= loss_fn,
                optimizer= optimizer,
                epochs= 50,
                device= device)


