"""Compact actor: same observations and requested phases as the scratch teacher."""

import hashlib

import numpy as np
import torch
from torch import nn


class StudentMLP(nn.Module):
    def __init__(self, hidden=(32, 16)):
        super().__init__()
        self.hidden = list(hidden)
        layers = []
        previous = 29
        for width in hidden:
            layers.extend([nn.Linear(previous, width), nn.ReLU()])
            previous = width
        layers.append(nn.Linear(previous, 2))
        self.network = nn.Sequential(*layers)

    def forward(self, observations):
        return self.network(observations)

    def predict(self, observations, deterministic=True):
        if not deterministic:
            raise ValueError('Student evaluation uses deterministic requested phases')
        self.eval()
        with torch.inference_mode():
            values = self(torch.as_tensor(observations, dtype=torch.float32))
            return values.argmax(dim=-1).cpu().numpy(), None


def fingerprint(model):
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def kd_loss(student_logits, teacher_logits, temperature=2.0, soft_weight=0.8):
    from torch.nn import functional as F
    soft = F.kl_div(F.log_softmax(student_logits / temperature, dim=-1),
                    F.softmax(teacher_logits / temperature, dim=-1), reduction='batchmean') * temperature**2
    hard = F.cross_entropy(student_logits, teacher_logits.argmax(dim=-1))
    return soft_weight * soft + (1 - soft_weight) * hard, soft, hard


def load_student(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = StudentMLP(checkpoint['hidden'])
    model.load_state_dict(checkpoint['model'])
    return model.eval()
