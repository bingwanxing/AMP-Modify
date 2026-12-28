"""Configuration and frozen asset provenance for candidate screening."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from filtering.encoder_assets import validate_encoder_assets


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".screening-cache"
REFERENCE_REPOSITORY = "jiayili11/amp_modification_filter"
REFERENCE_COMMIT = "cba5a4355043a468ce8f7a566a8dbee7e3846430"
ESM_REPOSITORY = "facebook/esm2_t33_650M_UR50D"
ESM_REVISION = "08e4846e537177426273712802403f7ba8261b6c"
ENCODER_WEIGHT_SHA256 = {
    "esm": "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0",
    "peptideclm": "84ff9e0d603d28b6323a81f129e853fea39f83284c96dff826fa3f727a3e3d31",
}
PEPTIDECLM_REPOSITORY = "aaronfeller/peptideclm-2-mlm-large"
PEPTIDECLM_REVISION = "343bcd9d0ea78c5994a13fcdc2b8d0054f9ecf6d"

MAIN_HEADS = (
    "Enterobacteriaceae",
    "Pseudomonadaceae",
    "Staphylococcaceae",
    "Enterococcaceae",
    "other Gram-negative",
    "other Gram-positive",
    "fungi",
)
LABEL_ORDER = ("strong", "medium", "weak", "very_weak", "inactive")
DIRECTION_LABELS = ("improve", "neutral", "worsen")

M2_CHECKPOINTS = (
    "m2_seed_20260729.pt",
    "m2_seed_20260730.pt",
    "m2_seed_20260731.pt",
    "m2_seed_20260733.pt",
    "m2_seed_20260802.pt",
)
C_MLP_CHECKPOINT = "c_mlp.pt"
V8_CHECKPOINT = "ours_v8.pt"


@dataclass(frozen=True)
class ScreeningPaths:
    cache_dir: Path
    checkpoint_dir: Path
    peptideclm_dir: Path
    esm_dir: Path

    @classmethod
    def from_environment(cls) -> "ScreeningPaths":
        cache = Path(
            os.environ.get("AMP_SCREENING_CACHE", str(DEFAULT_CACHE_DIR))
        ).expanduser()
        esm_default = DEFAULT_CACHE_DIR / "pretrained" / "esm2_t33_650M_UR50D"
        return cls(
            cache_dir=cache,
            checkpoint_dir=cache / "checkpoints",
            peptideclm_dir=cache / "pretrained" / "peptideclm-2-mlm-large",
            esm_dir=Path(
                os.environ.get("AMP_SCREENING_ESM_MODEL", str(esm_default))
            ).expanduser(),
        )

    def required_checkpoints(self) -> tuple[Path, ...]:
        return tuple(self.checkpoint_dir / name for name in M2_CHECKPOINTS) + (
            self.checkpoint_dir / C_MLP_CHECKPOINT,
            self.checkpoint_dir / V8_CHECKPOINT,
        )

    def validate(self) -> None:
        missing = [str(path) for path in self.required_checkpoints() if not path.is_file()]
        if not self.peptideclm_dir.is_dir():
            missing.append(str(self.peptideclm_dir))
        if not self.esm_dir.is_dir():
            missing.append(str(self.esm_dir))
        if missing:
            joined = "\n  - ".join(missing)
            raise FileNotFoundError(
                "Screening assets are incomplete. Run './run_filtering.sh setup'."
                f"\n  - {joined}"
            )
        validate_encoder_assets(self.esm_dir)
        validate_encoder_assets(self.peptideclm_dir, safetensors_only=True)


def normalize_target_family(value: str) -> str:
    compact = " ".join(value.strip().split())
    by_casefold = {head.casefold(): head for head in MAIN_HEADS}
    try:
        return by_casefold[compact.casefold()]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported target family {value!r}; choose one of {list(MAIN_HEADS)}"
        ) from exc
