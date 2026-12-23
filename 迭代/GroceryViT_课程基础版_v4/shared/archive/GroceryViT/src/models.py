from dataclasses import dataclass
from pathlib import Path

from timm import create_model
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .sources import WEIGHTS, require_weight
from .transforms import PreprocessSpec


DEIT_VARIANT = "deit_tiny_patch16_224.fb_in1k"
RESNET_WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
MODEL_IDS = ("M1", "M2", "M3", "M4", "M5")


@dataclass(frozen=True)
class ClassifierOutput:
    fine_logits: torch.Tensor
    coarse_logits: torch.Tensor | None = None


class GroceryClassifier(nn.Module):
    def __init__(self, model_id: str, labels: dict, weights_dir: Path, seed: int,
                 *, unfreeze_blocks: int = 1, _from_checkpoint: bool = False):
        super().__init__()
        if model_id not in MODEL_IDS:
            raise ValueError(f"Unknown model {model_id!r}")
        if unfreeze_blocks not in (1, 2):
            raise ValueError("M4/M5 support one or two unfrozen encoder blocks")
        self.model_id = model_id
        self.unfreeze_blocks = unfreeze_blocks
        self.backbone_name = "resnet18" if model_id == "M1" else "deit_tiny"
        self.weight_sha256 = None
        path = None
        if not _from_checkpoint:
            path, self.weight_sha256 = require_weight(weights_dir, self.backbone_name)

        if model_id == "M1":
            self.backbone = resnet18(weights=None)
            if path is not None:
                if RESNET_WEIGHTS.url != WEIGHTS[self.backbone_name].url:
                    raise ValueError("The local ResNet18 weight source does not match IMAGENET1K_V1")
                self.backbone.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            expected = RESNET_WEIGHTS.transforms()
            self.preprocess = PreprocessSpec(mean=tuple(expected.mean), std=tuple(expected.std))
            self.feature_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            self.backbone = create_model(
                DEIT_VARIANT, pretrained=path is not None, num_classes=0,
                pretrained_cfg_overlay={"file": str(path.resolve())} if path else None,
            )
            expected = self.backbone.pretrained_cfg
            self.preprocess = PreprocessSpec(mean=tuple(expected["mean"]), std=tuple(expected["std"]))
            self.feature_dim = self.backbone.num_features

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.fine_head = nn.Linear(self.feature_dim, len(labels["fine_classes"]))
            self.coarse_head = (nn.Linear(self.feature_dim, len(labels["coarse_classes"]))
                                if model_id in ("M3", "M4") else None)
        self.backbone.requires_grad_(False)
        if model_id in ("M4", "M5"):
            for layer in self.unfrozen_modules():
                layer.requires_grad_(True)
        self.train()

    def unfrozen_modules(self) -> tuple[nn.Module, ...]:
        if self.model_id not in ("M4", "M5"):
            return ()
        return (*self.backbone.blocks[-self.unfreeze_blocks:], self.backbone.norm)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        if mode:
            for layer in self.unfrozen_modules():
                layer.train()
        return self

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        if self.model_id in ("M4", "M5"):
            return self.backbone(images)
        with torch.no_grad():
            return self.backbone(images)

    def classify_features(self, features: torch.Tensor) -> ClassifierOutput:
        return ClassifierOutput(self.fine_head(features),
                                None if self.coarse_head is None else self.coarse_head(features))

    def forward(self, images: torch.Tensor) -> ClassifierOutput:
        return self.classify_features(self.extract_features(images))

    def parameter_counts(self) -> dict[str, int]:
        return {"total": sum(p.numel() for p in self.parameters()),
                "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad)}

    def optim_groups(self, head_lr: float = 1e-3, backbone_lr: float = 1e-5) -> list[dict]:
        heads = list(self.fine_head.parameters())
        if self.coarse_head is not None:
            heads.extend(self.coarse_head.parameters())
        groups = [{"params": heads, "lr": head_lr, "name": "heads"}]
        if self.model_id in ("M4", "M5"):
            groups.append({"params": [p for p in self.backbone.parameters() if p.requires_grad],
                           "lr": backbone_lr, "name": "unfrozen_backbone"})
        return groups
