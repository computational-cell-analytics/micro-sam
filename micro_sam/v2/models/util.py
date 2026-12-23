import torch
import torch.nn as nn


class CustomActivation(nn.Module):
    """Apply sigmoid to foreground and optional auxiliary channels, and tanh to distances."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # In bfloat16 the sigmoid saturates to exactly one from a logit of 6.5, which zeroes the loss gradient.
        x = x.float()
        return torch.cat([torch.sigmoid(x[:, :1]), torch.tanh(x[:, 1:4]), torch.sigmoid(x[:, 4:])], dim=1)
