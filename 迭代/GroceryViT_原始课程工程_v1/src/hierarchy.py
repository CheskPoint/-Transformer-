import torch

from .models import ClassifierOutput


def aggregate_parent_probabilities(fine: torch.Tensor, parents: torch.Tensor, num_coarse: int) -> torch.Tensor:
    indices = parents.to(device=fine.device, dtype=torch.long).unsqueeze(0).expand(fine.shape[0], -1)
    return fine.new_zeros((fine.shape[0], num_coarse)).scatter_add(1, indices, fine)


def class_probabilities(output: ClassifierOutput, parents: torch.Tensor, num_coarse: int) -> tuple:
    fine = output.fine_logits.softmax(dim=1)
    coarse = (aggregate_parent_probabilities(fine, parents, num_coarse) if output.coarse_logits is None
              else output.coarse_logits.softmax(dim=1))
    return fine, coarse


def graded_prediction(fine: torch.Tensor, coarse: torch.Tensor, parents: torch.Tensor,
                      tau_fine: float, tau_coarse: float) -> dict[str, torch.Tensor]:
    if not (0 <= tau_fine <= 1 and 0 <= tau_coarse <= 1):
        raise ValueError("Thresholds must lie in [0, 1]")
    fine_conf, fine_idx = fine.max(dim=1)
    coarse_conf, coarse_idx = coarse.max(dim=1)
    consistent = parents.to(fine_idx.device)[fine_idx] == coarse_idx
    emit_coarse = coarse_conf >= tau_coarse
    emit_fine = emit_coarse & consistent & (fine_conf >= tau_fine)
    return {"fine_idx": fine_idx, "coarse_idx": coarse_idx, "fine_confidence": fine_conf,
            "coarse_confidence": coarse_conf, "consistent": consistent,
            "emit_fine": emit_fine, "emit_coarse_only": emit_coarse & ~emit_fine, "reject": ~emit_coarse}


def constrained_scores(fine: torch.Tensor, coarse: torch.Tensor, parents: torch.Tensor) -> torch.Tensor:
    scores = fine * coarse[:, parents.to(device=fine.device, dtype=torch.long)]
    return scores / scores.sum(dim=1, keepdim=True).clamp_min(torch.finfo(scores.dtype).tiny)
