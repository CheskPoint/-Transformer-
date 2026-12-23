import math

import torch
from torch.nn import functional as F

from .models import ClassifierOutput


def classification_loss(output: ClassifierOutput, fine_target: torch.Tensor,
                        coarse_target: torch.Tensor, lambda_coarse: float = 0.5):
    """Compute CE on raw logits for the available heads."""
    if not math.isfinite(lambda_coarse) or lambda_coarse < 0:
        raise ValueError("lambda_coarse must be finite and nonnegative")
    fine_loss = F.cross_entropy(output.fine_logits, fine_target)
    if output.coarse_logits is None:
        return fine_loss, {"fine_ce": fine_loss}
    coarse_loss = F.cross_entropy(output.coarse_logits, coarse_target)
    return fine_loss + lambda_coarse * coarse_loss, {"fine_ce": fine_loss, "coarse_ce": coarse_loss}
