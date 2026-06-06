import torch
import torch.nn as nn
import numpy as np

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BERT_DIM     = 768
NUMERIC_DIM  = 22    # must match len(FEATURE_COLS) in vectorizer.py
                     # 12 lexical + 8 prosodic + 2 sentiment = 22
FEATURE_DIM  = BERT_DIM + NUMERIC_DIM  # 790

DROPOUT      = 0.4


# ═══════════════════════════════════════════════════════════════
# BRANCH 1: Structural Timing Branch (Deep MLP)
# Processes the 22 linguistic/timing features.
# Input dim is passed dynamically so changing NUMERIC_DIM
# never causes a tensor shape crash.
# ═══════════════════════════════════════════════════════════════

class StructuralBranch(nn.Module):
    def __init__(self, input_dim: int = NUMERIC_DIM, output_dim: int = 128):
        super().__init__()
        # Hidden size scales with input_dim to avoid bottleneck
        hidden = max(128, input_dim * 4)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(hidden, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ═══════════════════════════════════════════════════════════════
# BRANCH 2: Deep Semantic Branch (BERT)
# Processes the BERT CLS embedding — global semantic meaning,
# tone, and linguistic flow of the transcript.
# ═══════════════════════════════════════════════════════════════

class SemanticBranch(nn.Module):
    def __init__(self, input_dim: int = BERT_DIM, output_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(256, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ═══════════════════════════════════════════════════════════════
# FULL LINGUISTIC MODEL
# Dense fusion of semantic BERT + structural timing features.
# ═══════════════════════════════════════════════════════════════

class DeepfakeDetector(nn.Module):
    def __init__(
        self,
        bert_dim:    int = BERT_DIM,
        numeric_dim: int = NUMERIC_DIM,
        branch_dim:  int = 128,
    ):
        super().__init__()

        # Branches built dynamically from passed dims
        self.semantic_branch   = SemanticBranch(bert_dim, branch_dim)
        self.structural_branch = StructuralBranch(numeric_dim, branch_dim)

        fusion_dim = branch_dim * 2  # 256

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(64, 1)
        )

    def forward(
        self,
        bert_features:    torch.Tensor,  # (batch, 768)
        numeric_features: torch.Tensor,  # (batch, NUMERIC_DIM)
    ) -> torch.Tensor:

        semantic   = self.semantic_branch(bert_features)       # (batch, 128)
        structural = self.structural_branch(numeric_features)  # (batch, 128)

        fused  = torch.cat([semantic, structural], dim=1)      # (batch, 256)
        logits = self.classifier(fused)                        # (batch, 1)
        return logits


def build_model(device: str = "cpu") -> DeepfakeDetector:
    model = DeepfakeDetector(
        bert_dim=BERT_DIM,
        numeric_dim=NUMERIC_DIM,
        branch_dim=128
    )
    model = model.to(device)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Model built successfully (Linguistic-Only).")
    print(f"  NUMERIC_DIM         : {NUMERIC_DIM}")
    print(f"  Total parameters    : {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Device              : {device}")
    return model


if __name__ == "__main__":
    model = build_model()
    print(model)