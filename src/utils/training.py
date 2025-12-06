# src/utils/training.py
import os
import torch


def save_checkpoint(model, optimizer, epoch, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
        },
        path,
    )


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
