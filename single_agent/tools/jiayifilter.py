"""Native inference backend for the frozen Jiayifilter Ours-v8 model.

The agent owns orchestration and result reduction.  It reuses the audited
structure/event adapters, but bypasses the legacy multi-model screening service.
Weights come from ``jiayifilter/`` and load strictly into a local inference-only
copy of the frozen V4 graph, so training dependencies are not required.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import types
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from filtering.features import build_event_features, empty_event_features
from filtering.jiayifilter_adapter import (
    CandidateAdaptationError,
    adapt_chemical_entity,
    adapt_event_backed_candidate,
)
from filtering.encoder_assets import validate_encoder_assets

from generation.modification_events import modification_event_from_operation
from smiles.compiler import CandidateStructureCompiler, StructureCompilationError
from single_agent.state import Candidate, CandidateStatus, DesignState
from single_agent.tools.jiayifilter_model import OursV8InferenceModel


TARGET_FAMILIES = (
    "Enterobacteriaceae",
    "Pseudomonadaceae",
    "Staphylococcaceae",
    "Enterococcaceae",
    "other Gram-negative",
    "other Gram-positive",
    "fungi",
)
MODEL_METHOD = "JIAYIFILTER_OURS_V8_TABLE_B_BINARY_5FOLD_SEED20260729"
PAIR_DIRECTIONS = ("improve", "neutral", "worsen")
PAIR_QUALIFICATION_RULE = "JIAYIFILTER_PAIR_ARGMAX_DIRECTION"
_PAIR_PROBABILITY_KEYS = tuple(
    f"pair_{direction}_probability" for direction in PAIR_DIRECTIONS
)


class JiayiFilterError(RuntimeError):
    """Base error for Jiayifilter integration failures."""


class JiayiFilterAssetError(JiayiFilterError):
    """Raised when the exact frozen-model assets are unavailable."""


class CandidateScreeningBackend(Protocol):
    """Evaluation boundary used by the native AMP tool and its tests."""

    def evaluate(
        self, state: DesignState, candidates: Sequence[Candidate]
    ) -> list[dict[str, Any]]: ...


@dataclass(frozen=True, slots=True)
class JiayiFilterConfig:
    """Locations and profile fixed by the shipped Jiayifilter model card."""

    repository_root: Path
    esm_model_path: Path
    peptideclm_model_path: Path
    seed: int = 20260729
    device: str = ""
    esm_batch_size: int = 8
    smiles_batch_size: int = 8

    @classmethod
    def from_environment(cls) -> "JiayiFilterConfig":
        project_root = Path(__file__).resolve().parents[2]
        repository_root = Path(
            os.environ.get("AMP_JIAYIFILTER_ROOT", project_root / "jiayifilter")
        ).expanduser()
        esm_default = project_root / ".screening-cache" / "pretrained" / "esm2_t33_650M_UR50D"
        peptide_default = project_root / ".screening-cache" / "pretrained" / "peptideclm-2-mlm-large"
        return cls(
            repository_root=repository_root,
            esm_model_path=Path(
                os.environ.get(
                    "AMP_JIAYIFILTER_ESM_MODEL",
                    str(esm_default),
                )
            ).expanduser(),
            peptideclm_model_path=Path(
                os.environ.get(
                    "AMP_JIAYIFILTER_PEPTIDECLM_MODEL",
                    peptide_default,
                )
            ).expanduser(),
            seed=int(os.environ.get("AMP_JIAYIFILTER_SEED", "20260729")),
            device=os.environ.get("AMP_JIAYIFILTER_DEVICE", ""),
            esm_batch_size=_positive_int("AMP_JIAYIFILTER_ESM_BATCH_SIZE", 8),
            smiles_batch_size=_positive_int("AMP_JIAYIFILTER_SMILES_BATCH_SIZE", 8),
        )

    @property
    def checkpoint_paths(self) -> tuple[Path, ...]:
        directory = self.repository_root / "checkpoints" / "Ours_v8" / f"seed{self.seed}" / "checkpoints"
        return tuple(directory / f"fold{fold}_seed{self.seed}.pt" for fold in range(5))

    def validate(self) -> None:
        if self.seed != 20260729:
            raise JiayiFilterAssetError(
                "single_agent is pinned to Jiayifilter Ours-v8 Table B primary seed 20260729"
            )
        if not self.repository_root.is_dir():
            raise JiayiFilterAssetError(
                f"Jiayifilter repository is missing: {self.repository_root}"
            )
        missing = [path for path in self.checkpoint_paths if not path.is_file()]
        if missing:
            raise JiayiFilterAssetError(
                "Jiayifilter Ours-v8 checkpoint files are missing: "
                + ", ".join(str(path) for path in missing)
            )
        pointers = [path for path in self.checkpoint_paths if _is_lfs_pointer(path)]
        if pointers:
            raise JiayiFilterAssetError(
                "Jiayifilter Ours-v8 checkpoint files are Git LFS pointers, not weights. "
                "Fetch the repository's LFS assets before running screening: "
                + ", ".join(str(path) for path in pointers)
            )
        missing_dirs = [
            path
            for path in (self.esm_model_path, self.peptideclm_model_path)
            if not path.is_dir()
        ]
        if missing_dirs:
            raise JiayiFilterAssetError(
                "Jiayifilter encoder assets are missing: "
                + ", ".join(str(path) for path in missing_dirs)
            )
        try:
            validate_encoder_assets(self.esm_model_path)
            validate_encoder_assets(self.peptideclm_model_path, safetensors_only=True)
        except (OSError, ValueError) as exc:
            raise JiayiFilterAssetError(str(exc)) from exc


@dataclass(frozen=True, slots=True)
class _Entity:
    candidate_id: str | None
    sequence: str
    parent_sequence: str
    smiles: str
    event: Mapping[str, Any]


class JiayiFilterScreeningBackend:
    """Run the documented Ours-v8 five-fold frozen Jiayifilter ensemble."""

    def __init__(self, config: JiayiFilterConfig | None = None) -> None:
        self.config = config or JiayiFilterConfig.from_environment()

    def evaluate(
        self, state: DesignState, candidates: Sequence[Candidate]
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        if any(op["type"] == "CANONICAL_RESIDUE_SUBSTITUTION" for c in candidates for op in c.operations):
            raise JiayiFilterError("Canonical substitutions require the calibrated Aurein evaluator; default backend is incompatible")
        self.config.validate()
        if state.task.target_family not in TARGET_FAMILIES:
            raise JiayiFilterError(
                f"unsupported Jiayifilter target family: {state.task.target_family!r}"
            )
        if state.task.objective.property.casefold() not in {
            "antimicrobial_activity",
            "activity",
            "mic_activity",
        }:
            raise JiayiFilterError(
                "Jiayifilter Ours-v8 currently supports antimicrobial activity as the primary objective"
            )

        entities, parent_indices, modified_indices = _prepare_entities(state, candidates)
        sequence_values, smiles_values = _encode_entities(entities, self.config)
        event_rows = [entity.event for entity in entities]
        predictions = [
            _predict_checkpoint(
                checkpoint,
                sequence_values,
                smiles_values,
                event_rows,
                parent_indices,
                modified_indices,
                TARGET_FAMILIES.index(state.task.target_family),
                self.config,
            )
            for checkpoint in self.config.checkpoint_paths
        ]
        return _reduce_predictions(state, candidates, predictions)


def _prepare_entities(
    state: DesignState, candidates: Sequence[Candidate]
) -> tuple[list[_Entity], list[int], list[int]]:
    parent = state.task.source_sequence
    compiler = CandidateStructureCompiler()
    parent_context = state.task.parent_chemical_context
    adapted_parent = None
    try:
        if parent_context is None:
            parent_smiles = compiler.compile_parent(parent).isomeric_smiles
            parent_event_features = empty_event_features()
        else:
            adapted_parent = adapt_chemical_entity(
                parent_sequence=parent,
                isomeric_smiles=parent_context.isomeric_smiles,
                modification_events=parent_context.modification_events,
            )
            compiler.validate_parent_chemical_context(parent, parent_context.to_dict())
            parent_smiles = adapted_parent.isomeric_smiles
            parent_event_features = adapted_parent.event_features
    except (CandidateAdaptationError, StructureCompilationError) as exc:
        raise JiayiFilterError(
            f"task parent cannot be adapted for Ours-v8: {type(exc).__name__}: {exc}"
        ) from exc

    entities = [
        _Entity(
            candidate_id=None,
            sequence=parent,
            parent_sequence=parent,
            smiles=parent_smiles,
            event=parent_event_features,
        )
    ]
    parent_indices: list[int] = []
    modified_indices: list[int] = []
    for candidate in candidates:
        if candidate.parent != parent:
            raise JiayiFilterError(f"candidate {candidate.id} does not belong to the task parent")
        try:
            if candidate.event_backed_input is not None:
                raw = dict(candidate.event_backed_input)
                raw["candidate_id"] = candidate.id
                raw.setdefault("display_sequence", candidate.sequence)
                if adapted_parent is not None:
                    delta_events = raw.get("modification_events")
                    if not isinstance(delta_events, list):
                        raise CandidateAdaptationError(
                            "INVALID_MODIFICATION_EVENTS",
                            "candidate modification_events must be an array",
                        )
                    raw["modification_events"] = [
                        *adapted_parent.modification_events,
                        *delta_events,
                    ]
                adapted_candidate = adapt_event_backed_candidate(raw, parent)
                candidate_smiles = adapted_candidate.candidate["isomeric_smiles"]
                candidate_event_features = adapted_candidate.event_features
            else:
                operations = list(candidate.operations)
                compiled = compiler.compile_with_parent_context(
                    parent,
                    operations,
                    parent_context.to_dict() if parent_context is not None else None,
                )
                candidate_smiles = compiled.isomeric_smiles
                if adapted_parent is None:
                    candidate_event_features = build_event_features(parent, operations)
                else:
                    complete_events = [
                        *adapted_parent.modification_events,
                        *(modification_event_from_operation(operation) for operation in operations),
                    ]
                    candidate_event_features = adapt_chemical_entity(
                        parent_sequence=parent,
                        isomeric_smiles=candidate_smiles,
                        modification_events=complete_events,
                    ).event_features
        except (CandidateAdaptationError, StructureCompilationError, KeyError, TypeError, ValueError) as exc:
            raise JiayiFilterError(
                f"candidate {candidate.id} cannot be adapted for Ours-v8: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        parent_indices.append(0)
        modified_indices.append(len(entities))
        entities.append(
            _Entity(
                candidate_id=candidate.id,
                sequence=candidate.sequence,
                parent_sequence=parent,
                smiles=candidate_smiles,
                event=candidate_event_features,
            )
        )
    return entities, parent_indices, modified_indices


def _encode_entities(
    entities: Sequence[_Entity], config: JiayiFilterConfig
) -> tuple[Any, Any]:
    try:
        import numpy as np
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise JiayiFilterAssetError(
            "Jiayifilter inference requires numpy, torch, and transformers in the ampmodify environment"
        ) from exc

    device = _torch_device(torch, config.device)
    sequence_values = _encode_sequences(entities, config, AutoModel, AutoTokenizer, np, torch, device)
    _release_cuda(torch, device)
    smiles_values = _encode_smiles(entities, config, AutoModel, AutoTokenizer, np, torch, device)
    _release_cuda(torch, device)
    return sequence_values, smiles_values


def _encode_sequences(entities, config, AutoModel, AutoTokenizer, np, torch, device):
    tokenizer = AutoTokenizer.from_pretrained(str(config.esm_model_path), local_files_only=True)
    model = AutoModel.from_pretrained(
        str(config.esm_model_path), local_files_only=True, add_pooling_layer=False
    ).eval().to(device)
    unique = list(dict.fromkeys(
        value for entity in entities for value in (entity.sequence, entity.parent_sequence)
    ))
    vectors: dict[str, Any] = {}
    for offset in range(0, len(unique), config.esm_batch_size):
        batch = unique[offset : offset + config.esm_batch_size]
        inputs = tokenizer(
            batch,
            padding=True,
            add_special_tokens=True,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        special = inputs.pop("special_tokens_mask")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            hidden = model(**inputs).last_hidden_state.float()
        mask = inputs["attention_mask"].bool() & ~special.to(device).bool()
        weights = mask.unsqueeze(-1).to(dtype=hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        for sequence, vector in zip(batch, pooled.cpu().numpy().astype("float32"), strict=True):
            vectors[sequence] = vector
    output = np.vstack(
        [np.concatenate((vectors[entity.sequence], vectors[entity.parent_sequence])) for entity in entities]
    ).astype("float32")
    del model, tokenizer
    return output


def _encode_smiles(entities, config, AutoModel, AutoTokenizer, np, torch, device):
    _install_torchtune_rope_compat(torch)
    tokenizer = AutoTokenizer.from_pretrained(
        str(config.peptideclm_model_path), trust_remote_code=True, local_files_only=True
    )
    model = AutoModel.from_pretrained(
        str(config.peptideclm_model_path),
        trust_remote_code=True,
        local_files_only=True,
        use_safetensors=True,
    ).eval().to(device)
    smiles = [entity.smiles for entity in entities]
    output = np.zeros((len(smiles), int(model.config.embed_dim)), dtype="float32")
    lengths: list[int] = []
    for offset in range(0, len(smiles), 512):
        tokenized = tokenizer(smiles[offset : offset + 512], add_special_tokens=True, truncation=False, return_length=True)
        lengths.extend(int(value) for value in tokenized["length"])
    order = np.argsort(np.asarray(lengths, dtype="int32"), kind="stable")
    for offset in range(0, len(order), config.smiles_batch_size):
        indices = order[offset : offset + config.smiles_batch_size]
        batch = [smiles[int(index)] for index in indices]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=2048, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            model_output = model(**inputs)
        pooled = (
            model_output.get("mean_pool")
            if isinstance(model_output, Mapping)
            else getattr(model_output, "mean_pool", None)
        )
        if pooled is None:
            hidden = (
                model_output.get("last_layer")
                if isinstance(model_output, Mapping)
                else model_output.last_hidden_state
            )
            weights = inputs["attention_mask"].unsqueeze(-1).to(dtype=hidden.dtype)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        output[indices] = pooled.detach().float().cpu().numpy()
    if not np.isfinite(output).all():
        raise JiayiFilterError("Jiayifilter PeptideCLM-2 encoder returned non-finite embeddings")
    del model, tokenizer
    return output


def _predict_checkpoint(
    checkpoint: Path,
    sequence_values,
    smiles_values,
    event_rows: Sequence[Mapping[str, Any]],
    parent_indices: Sequence[int],
    modified_indices: Sequence[int],
    target_head_index: int,
    config: JiayiFilterConfig,
) -> dict[str, Any]:
    try:
        import numpy as np
        import torch
    except ImportError as exc:
        raise JiayiFilterAssetError("Jiayifilter inference requires numpy and torch") from exc
    device = _torch_device(torch, config.device)
    artifact = torch.load(checkpoint, map_location="cpu", weights_only=False)
    _validate_artifact(artifact, checkpoint)
    metadata = artifact["input_metadata"]
    sequence = _standardize(sequence_values, metadata["sequence_embedding_metadata"], np)
    smiles = _standardize(smiles_values, metadata["smiles_embedding_metadata"], np)
    event = _event_matrix(event_rows, metadata["event_metadata"], np)
    model = _instantiate_model(
        artifact,
        sequence.shape[1],
        smiles.shape[1],
        event.shape[1],
        device,
    )
    parent = torch.as_tensor(parent_indices, device=device, dtype=torch.long)
    modified = torch.as_tensor(modified_indices, device=device, dtype=torch.long)
    heads = torch.full((len(parent_indices),), target_head_index, dtype=torch.long, device=device)
    with torch.inference_mode():
        representation, mic_logits = model.forward_with_representation(
            torch.as_tensor(sequence, device=device),
            torch.as_tensor(smiles, device=device),
            torch.as_tensor(event, device=device),
        )
        pair_output = model.pair_output(
            representation[parent],
            representation[modified],
            heads,
            None,
            mic_logits[parent],
            mic_logits[modified],
        )
        mic_active = torch.sigmoid(mic_logits[..., 0]).detach().float().cpu().numpy()
        pair = _pair_probabilities(pair_output, str(artifact["model_config"].get("pair_loss_mode", "ordinal")), torch)
        toxicities: dict[str, Any] = {}
        for task in ("hemolysis", "cytotoxicity"):
            try:
                toxicities[task] = torch.sigmoid(model.toxicity_output(representation, task)).detach().float().cpu().numpy()
            except ValueError:
                continue
    result = {
        "parent_active": mic_active[parent_indices, target_head_index],
        "modified_active": mic_active[modified_indices, target_head_index],
        "pair_probabilities": pair.detach().float().cpu().numpy(),
        "toxicity": {
            task: values[modified_indices] for task, values in toxicities.items()
        },
    }
    del model
    _release_cuda(torch, device)
    return result


def _reduce_predictions(
    state: DesignState,
    candidates: Sequence[Candidate],
    predictions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    try:
        import numpy as np
    except ImportError as exc:
        raise JiayiFilterAssetError("Jiayifilter inference requires numpy") from exc
    if len(predictions) != 5:
        raise JiayiFilterError("Ours-v8 Table B requires exactly five frozen fold predictions")
    parent_active = np.stack([item["parent_active"] for item in predictions])
    modified_active = np.stack([item["modified_active"] for item in predictions])
    pair = np.mean(np.stack([item["pair_probabilities"] for item in predictions]), axis=0)
    results: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        score = float(np.mean(modified_active[:, index]))
        baseline = float(np.mean(parent_active[:, index]))
        # Active-probability delta cannot rank a neutral objective: use the
        # frozen pair head's neutral probability as its search score instead.
        delta = (float(pair[index, 1]) if state.task.objective.direction.value == "neutral"
                 else state.task.objective.directional_delta(baseline, score))
        effect_index = int(np.argmax(pair[index]))
        effect_direction = PAIR_DIRECTIONS[effect_index]
        support_index = PAIR_DIRECTIONS.index(state.task.objective.direction.value)
        support_probability = float(pair[index, support_index])
        qualified = effect_direction == state.task.objective.direction.value
        secondary_scores = {
            "parent_active_probability": baseline,
            "pair_improve_probability": float(pair[index, 0]),
            "pair_neutral_probability": float(pair[index, 1]),
            "pair_worsen_probability": float(pair[index, 2]),
        }
        for task, key in (
            ("hemolysis", "hemolysis_toxic_probability"),
            ("cytotoxicity", "cytotoxicity_toxic_probability"),
        ):
            available = [item["toxicity"][task][index] for item in predictions if task in item["toxicity"]]
            if available:
                secondary_scores[key] = float(np.mean(available))
        uncertainty = min(
            1.0,
            max(0.0, (1.0 - support_probability) + float(np.std(modified_active[:, index]))),
        )
        results.append(
            {
                "candidate_id": candidate.id,
                "target_score": score,
                "objective_delta": float(delta),
                "secondary_scores": secondary_scores,
                "uncertainty": uncertainty,
                "qualified": qualified,
                "effect_direction": effect_direction,
                "qualification_rule": PAIR_QUALIFICATION_RULE,
                "screening_method": MODEL_METHOD,
                "model_profile": {
                    "name": "Jiayifilter Ours-v8",
                    "protocol": "Table B binary",
                    "seed": 20260729,
                    "fold_count": 5,
                    "target_family": state.task.target_family,
                    "toxicity_policy": "soft_warning_only",
                },
                "limitations": [
                    "Frozen-model prediction, not an experimental MIC, HC50, or IC50 measurement.",
                    "Jiayifilter toxicity heads are retained as soft warnings rather than hard exclusion rules.",
                ],
            }
        )
    return results


def pair_effect_direction(secondary_scores: Mapping[str, float]) -> str:
    """Return the frozen pair head's deterministic three-class argmax label."""

    probabilities: list[float] = []
    for key in _PAIR_PROBABILITY_KEYS:
        if key not in secondary_scores:
            raise JiayiFilterError(f"stored evaluation is missing {key}")
        value = float(secondary_scores[key])
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise JiayiFilterError(f"stored evaluation has invalid {key}: {value}")
        probabilities.append(value)
    return PAIR_DIRECTIONS[max(range(len(probabilities)), key=probabilities.__getitem__)]


def requalify_stored_state(state: DesignState) -> tuple[DesignState, dict[str, Any]]:
    """Reapply pair-argmax qualification to stored full-probability evaluations."""

    expected_direction = state.task.objective.direction.value
    legacy_target_delta = state.task.objective.target_delta
    candidates: list[Candidate] = []
    evaluated_count = 0
    changed_count = 0
    for candidate in state.candidates.candidates:
        external = candidate.external_evaluation
        if external is None:
            candidates.append(candidate)
            continue
        evaluated_count += 1
        effect_direction = pair_effect_direction(external.secondary_scores)
        qualified = candidate.constraint_check.passed and effect_direction == expected_direction
        if qualified != external.qualified:
            changed_count += 1
        screening = candidate.tool_predictions.get("screening", {})
        if not isinstance(screening, Mapping):
            screening = {}
        updated_screening = {
            **screening,
            "effect_direction": effect_direction,
            "qualification_rule": PAIR_QUALIFICATION_RULE,
            "qualified": qualified,
        }
        candidates.append(
            replace(
                candidate,
                tool_predictions={
                    **candidate.tool_predictions,
                    "screening": updated_screening,
                },
                external_evaluation=replace(external, qualified=qualified),
                status=(
                    CandidateStatus.INVALID
                    if not candidate.constraint_check.passed
                    else CandidateStatus.SELECTED
                    if qualified
                    else CandidateStatus.EVALUATED
                ),
            )
        )
    updated = state.with_candidates(
        candidates,
        diversity=state.search.candidate_statistics.diversity,
        uncertainty=state.search.candidate_statistics.uncertainty,
    )
    updated = replace(
        updated,
        task=replace(
            updated.task,
            objective=replace(updated.task.objective, target_delta=None),
        ),
    )
    summary = {
        "qualification_rule": PAIR_QUALIFICATION_RULE,
        "objective_direction": expected_direction,
        "legacy_target_delta_removed": legacy_target_delta is not None,
        "evaluated_candidate_count": evaluated_count,
        "changed_qualification_count": changed_count,
        "qualified_candidate_count": updated.search.candidate_statistics.num_qualified,
    }
    return updated.record_decision(
        {"action": "REQUALIFY_STORED_EVALUATIONS", **summary}
    ), summary


def _instantiate_model(artifact, sequence_dim, smiles_dim, event_dim, device):
    config = artifact["model_config"]
    model = OursV8InferenceModel(
        sequence_input_dim=sequence_dim,
        smiles_input_dim=smiles_dim,
        event_dim=event_dim,
        config=config,
    ).to(device)
    model.load_state_dict(artifact["state_dict"], strict=True)
    return model.eval()


def _validate_artifact(artifact: Any, checkpoint: Path) -> None:
    if not isinstance(artifact, Mapping):
        raise JiayiFilterAssetError(f"Jiayifilter checkpoint root is not an object: {checkpoint}")
    required = {"state_dict", "model_config", "input_metadata", "main_heads"}
    missing = sorted(required - set(artifact))
    if missing:
        raise JiayiFilterAssetError(f"Jiayifilter checkpoint is missing fields {missing}: {checkpoint}")
    if tuple(artifact["main_heads"]) != TARGET_FAMILIES:
        raise JiayiFilterAssetError(f"Jiayifilter target-family order differs from the native tool: {checkpoint}")
    config = artifact["model_config"]
    if config.get("mic_loss_mode") != "binary" or config.get("tox_loss_mode") != "binary":
        raise JiayiFilterAssetError(
            f"Jiayifilter checkpoint is not the required Ours-v8 Table B binary profile: {checkpoint}"
        )


def _pair_probabilities(output, mode: str, torch):
    if mode == "ordinal":
        thresholds = torch.sigmoid(output).cummin(dim=-1).values
        return torch.cat(
            (1.0 - thresholds[..., :1], thresholds[..., :-1] - thresholds[..., 1:], thresholds[..., -1:]),
            dim=-1,
        )
    if mode == "classification":
        return torch.softmax(output, dim=-1)
    delta = torch.tanh(output.squeeze(-1))
    return torch.stack(
        ((-delta).clamp(0.0, 1.0), (1.0 - delta.abs()).clamp(0.0, 1.0), delta.clamp(0.0, 1.0)),
        dim=-1,
    )


def _standardize(values, metadata: Mapping[str, Any], np):
    columns = list(metadata["embedding_columns"])
    if values.shape[1] != len(columns):
        raise JiayiFilterError(
            f"Jiayifilter embedding dimension mismatch: got {values.shape[1]}, expected {len(columns)}"
        )
    means = np.asarray([float(metadata["numeric_means"].get(column, 0.0)) for column in columns], dtype="float32")
    stds = np.asarray([float(metadata["numeric_stds"].get(column, 1.0)) or 1.0 for column in columns], dtype="float32")
    return ((np.nan_to_num(values, nan=0.0) - means) / stds).astype("float32")


def _event_matrix(rows: Sequence[Mapping[str, Any]], metadata: Mapping[str, Any], np):
    numeric_columns = list(metadata["numeric_columns"])
    numeric = np.asarray(
        [[float(row.get(column, math.nan)) for column in numeric_columns] for row in rows],
        dtype="float32",
    )
    means = np.asarray([float(metadata["numeric_means"].get(column, 0.0)) for column in numeric_columns], dtype="float32")
    stds = np.asarray([float(metadata["numeric_stds"].get(column, 1.0)) or 1.0 for column in numeric_columns], dtype="float32")
    parts = [(np.nan_to_num(numeric, nan=0.0) - means) / stds]
    missing_columns = list(metadata.get("missing_flag_columns") or [])
    if missing_columns:
        indices = [numeric_columns.index(column) for column in missing_columns]
        parts.append(np.isnan(numeric[:, indices]).astype("float32"))
    for column in metadata.get("categorical_columns") or []:
        levels = [str(level) for level in metadata["category_levels"][column]]
        index = {level: position for position, level in enumerate(levels)}
        one_hot = np.zeros((len(rows), len(levels)), dtype="float32")
        for row_index, row in enumerate(rows):
            value = str(row.get(column, "")).strip() or "__missing__"
            value = value if value in index else "__other__"
            if value not in index:
                raise JiayiFilterAssetError(
                    f"Jiayifilter event metadata lacks fallback category for {column!r}"
                )
            one_hot[row_index, index[value]] = 1.0
        parts.append(one_hot)
    return np.concatenate(parts, axis=1).astype("float32")


def _torch_device(torch, configured: str):
    return torch.device(configured or ("cuda" if torch.cuda.is_available() else "cpu"))


def _release_cuda(torch, device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _is_lfs_pointer(path: Path) -> bool:
    try:
        return path.read_bytes()[:64].startswith(b"version https://git-lfs.github.com/spec/v1")
    except OSError:
        return False


def _positive_int(name: str, default: int) -> int:
    value = int(os.environ.get(name, str(default)))
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _install_torchtune_rope_compat(torch) -> None:
    if "torchtune" in sys.modules:
        return
    try:
        import importlib.util

        if importlib.util.find_spec("torchtune") is not None:
            return
    except (ImportError, ModuleNotFoundError):
        pass
    nn = torch.nn

    class RotaryPositionalEmbeddings(nn.Module):
        def __init__(self, dim: int, max_seq_len: int = 4096, base: int = 10_000) -> None:
            super().__init__()
            self.dim = dim
            self.base = base
            self.max_seq_len = max_seq_len
            self.rope_init()

        def rope_init(self) -> None:
            theta = 1.0 / (self.base ** (torch.arange(0, self.dim, 2)[: self.dim // 2].float() / self.dim))
            self.register_buffer("theta", theta, persistent=False)
            sequence = torch.arange(self.max_seq_len, dtype=theta.dtype, device=theta.device)
            angle = torch.einsum("i,j->ij", sequence, theta).float()
            self.register_buffer("cache", torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1), persistent=False)

        def forward(self, values, *, input_pos=None):
            sequence_length = values.size(1)
            cache = self.cache[:sequence_length] if input_pos is None else self.cache[input_pos]
            shaped = values.float().reshape(*values.shape[:-1], -1, 2)
            cache = cache.view(-1, shaped.size(1), 1, shaped.size(3), 2)
            output = torch.stack(
                (
                    shaped[..., 0] * cache[..., 0] - shaped[..., 1] * cache[..., 1],
                    shaped[..., 1] * cache[..., 0] + shaped[..., 0] * cache[..., 1],
                ),
                -1,
            )
            return output.flatten(3).type_as(values)

    package = types.ModuleType("torchtune")
    package.__path__ = []
    modules = types.ModuleType("torchtune.modules")
    modules.RotaryPositionalEmbeddings = RotaryPositionalEmbeddings
    package.modules = modules
    sys.modules["torchtune"] = package
    sys.modules["torchtune.modules"] = modules
