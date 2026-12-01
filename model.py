import torch
from torch import nn
from train import train

# only need 1D here, 6 channels 1 time
class FallDetection1D(nn.Module):
    def __int__(self,
                input_shape: 6,
                output_shape: int,
                hidden_units: int):
        super.__int__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(in_channels= input_shape,
                    out_channels= hidden_units,
                    kernel_size= 3,
                    stride= 0,
                    padding= 0)
            
            nn.ReLU(),
            nn.Conv1d(in_channels= hidden_units,
                                out_channels= hidden_units,
                                kernel_size= 3,
                                stride= 0,
                                padding= 0)
            nn.MaxPooling1d(kernel=2)
            
            nn.Dropout(0.5),
            nn.Flatten(),
            nn.LazyLinear(out_features= output_shape)
        )
        