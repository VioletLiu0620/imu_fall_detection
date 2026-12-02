import torch
from torch import nn

# only need 1D here, 6 channels 1 time
class FallDetection1D(nn.Module):
    def __init__(self,
                input_shape: int,
                output_shape: int,
                hidden_units: int):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.BatchNorm1d(input_shape),  
            nn.Conv1d(in_channels= input_shape,
                    out_channels= hidden_units,
                    kernel_size= 3,
                    stride= 1,
                    padding= 0),
            nn.ReLU(),
            nn.Conv1d(in_channels= hidden_units,
                                out_channels= hidden_units,
                                kernel_size= 3,
                                stride= 1,
                                padding= 0),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.5),
            nn.Flatten(),
            nn.LazyLinear(out_features= output_shape)
        )
    def forward(self, x):
        return self.conv_layers(x)
        