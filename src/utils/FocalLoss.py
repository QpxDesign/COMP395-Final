import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, inputs, targets):
        # Calculate cross entropy for each sample
        ce_loss = F.cross_entropy(
            inputs,
            targets,
            reduction="none"
        )

        # Probability assigned to the correct class
        pt = torch.exp(-ce_loss)

        # Apply focal weighting
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        # Optional class weighting
        if self.alpha is not None:
            focal_loss = self.alpha[targets] * focal_loss

        return focal_loss.mean()
