"""End-to-end frozen-model screening service."""

from __future__ import annotations

import copy
import json
import math
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from filtering.config import (
    C_MLP_CHECKPOINT,
    DIRECTION_LABELS,
    LABEL_ORDER,
    M2_CHECKPOINTS,
    MAIN_HEADS,
    REFERENCE_COMMIT,
    REFERENCE_REPOSITORY,
    V8_CHECKPOINT,
    ScreeningPaths,
    normalize_target_family,
)
from filtering.encoders import FrozenEmbeddingEncoder, ScreeningEntity
from filtering.features import (
    build_event_features,
    empty_event_features,
    event_matrix_from_metadata,
    standardize_embedding,
)
from filtering.jiayifilter_adapter import (
    CandidateAdaptationError,
    AdaptedChemicalEntity,
    adapt_chemical_entity,
    adapt_event_backed_candidate,
    is_event_backed_candidate,
)
from filtering.model import (
    Artifact,
    instantiate_model,
    load_artifact,
    ordinal_probabilities,
    pair_probabilities,
    to_numpy,
)
from generation.combiner import (
    CombinationValidationError,
    candidate_id as expected_candidate_id,
    normalize_operations,
)
from generation.modification_events import modification_event_from_operation
from generation.validator import LocalSchemaValidator
from smiles.compiler import CandidateStructureCompiler, StructureCompilationError


SCHEMA_VERSION = "1.0"
OUTPUT_SCHEMA = Path(__file__).resolve().parent / "schemas" / "screening-response.schema.json"


@dataclass(frozen=True)
class PreparedBatch:
    candidates: list[dict[str, Any]]
    entities: list[ScreeningEntity]
    parent_indices: np.ndarray
    modified_indices: np.ndarray
    skipped: list[dict[str, str]]


@dataclass(frozen=True)
class ArtifactPrediction:
    mic_probabilities: np.ndarray
    pair_probabilities: np.ndarray
    toxicity: Mapping[str, np.ndarray]


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(
                value,
                handle,
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _candidate_operations(candidate: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    if isinstance(candidate.get("operations"), list):
        operations = candidate["operations"]
    elif isinstance(candidate.get("operation"), Mapping):
        operations = [candidate["operation"]]
    else:
        raise ValueError("candidate has neither operation nor operations")
    if not operations or not all(isinstance(item, Mapping) for item in operations):
        raise ValueError("candidate operations must be a non-empty object array")
    return list(operations)


def prepare_document(
    document: Mapping[str, Any], *, include_structure_duplicates: bool = False
) -> PreparedBatch:
    raw_candidates = document.get("candidates")
    if not isinstance(raw_candidates, list):
        raise ValueError("screening input must contain a candidates array")
    compiler = CandidateStructureCompiler()
    root_parent = document.get("parent_sequence")
    root_parent_context = document.get("parent_chemical_context")
    parent_entity_index: dict[tuple[str, str], int] = {}
    entities: list[ScreeningEntity] = []
    candidates: list[dict[str, Any]] = []
    parent_indices: list[int] = []
    modified_indices: list[int] = []
    skipped: list[dict[str, str]] = []
    first_candidate_by_structure: dict[str, str] = {}

    for raw in raw_candidates:
        if not isinstance(raw, Mapping):
            raise ValueError("each screening candidate must be an object")
        candidate_id = str(raw.get("candidate_id", ""))
        candidate = copy.deepcopy(dict(raw))
        parent_sequence = raw.get("parent_sequence", root_parent)
        display_sequence = raw.get("display_sequence")
        if not isinstance(parent_sequence, str) or not parent_sequence:
            skipped.append({"candidate_id": candidate_id, "reason": "MISSING_REQUIRED_FIELD"})
            continue
        candidate["parent_sequence"] = parent_sequence
        parent_context = raw.get("parent_chemical_context", root_parent_context)
        adapted_parent: AdaptedChemicalEntity | None = None
        parent_structure_key: str | None = None
        if parent_context is not None:
            if not isinstance(parent_context, Mapping):
                skipped.append({"candidate_id": candidate_id, "reason": "INVALID_PARENT_CONTEXT"})
                continue
            try:
                events = parent_context.get("modification_events")
                if not isinstance(events, list):
                    raise CandidateAdaptationError(
                        "INVALID_MODIFICATION_EVENTS",
                        "parent modification_events must be an array",
                    )
                adapted_parent = adapt_chemical_entity(
                    parent_sequence=parent_sequence,
                    isomeric_smiles=parent_context.get("isomeric_smiles"),
                    modification_events=events,
                )
                compiler.validate_parent_chemical_context(parent_sequence, parent_context)
                parent_structure_key = adapted_parent.structure_key
            except (CandidateAdaptationError, StructureCompilationError):
                skipped.append({"candidate_id": candidate_id, "reason": "INVALID_PARENT_CONTEXT"})
                continue
        event_features: dict[str, Any]
        if is_event_backed_candidate(raw):
            try:
                event_backed = copy.deepcopy(dict(raw))
                if adapted_parent is not None:
                    delta_events = event_backed.get("modification_events")
                    if not isinstance(delta_events, list):
                        raise CandidateAdaptationError(
                            "INVALID_MODIFICATION_EVENTS",
                            "candidate modification_events must be an array",
                        )
                    event_backed["modification_events"] = [
                        *adapted_parent.modification_events,
                        *delta_events,
                    ]
                adapted = adapt_event_backed_candidate(event_backed, parent_sequence)
            except CandidateAdaptationError as exc:
                skipped.append(
                    {
                        "candidate_id": candidate_id,
                        "reason": f"CUSTOM_ADAPTER_FAILED:{exc.code}",
                    }
                )
                continue
            candidate = adapted.candidate
            candidate_id = candidate["candidate_id"]
            display_sequence = candidate["display_sequence"]
            smiles = candidate["isomeric_smiles"]
            structure_key = candidate["structure_key"]
            event_features = adapted.event_features
        else:
            if not isinstance(candidate_id, str) or not candidate_id or not isinstance(
                display_sequence, str
            ) or not display_sequence:
                skipped.append({"candidate_id": candidate_id, "reason": "MISSING_REQUIRED_FIELD"})
                continue
            try:
                operations = _candidate_operations(raw)
            except ValueError:
                skipped.append({"candidate_id": candidate_id, "reason": "MISSING_OPERATIONS"})
                continue
            try:
                normalized_operations = normalize_operations(
                    compiler.validator,
                    parent_sequence,
                    list(operations),
                    min_operations=1,
                )
            except (CombinationValidationError, KeyError, TypeError, ValueError):
                skipped.append({"candidate_id": candidate_id, "reason": "INVALID_OPERATIONS"})
                continue
            identity: Any = (
                normalized_operations
                if isinstance(raw.get("operations"), list)
                else normalized_operations[0]
            )
            if candidate_id != expected_candidate_id(
                parent_sequence,
                identity,
                parent_structure_key=parent_structure_key,
            ):
                skipped.append({"candidate_id": candidate_id, "reason": "CANDIDATE_ID_MISMATCH"})
                continue
            operations = normalized_operations
            if isinstance(raw.get("operations"), list):
                candidate["operations"] = normalized_operations
            else:
                candidate["operation"] = normalized_operations[0]

            structure_status = raw.get("structure_status")
            if structure_status is not None and structure_status != "SUCCESS":
                skipped.append({"candidate_id": candidate_id, "reason": "STRUCTURE_NOT_SUCCESS"})
                continue
            smiles = raw.get("isomeric_smiles")
            structure_key = raw.get("structure_key")
            compiled = None
            reconstruction = (
                parent_context.get("reconstruction_operations")
                if isinstance(parent_context, Mapping)
                else []
            )
            if parent_context is None or reconstruction is not None:
                try:
                    compiled = compiler.compile_with_parent_context(
                        parent_sequence,
                        list(operations),
                        parent_context,
                    )
                except (StructureCompilationError, KeyError, TypeError, ValueError) as exc:
                    skipped.append(
                        {
                            "candidate_id": candidate_id,
                            "reason": f"STRUCTURE_COMPILATION_FAILED:{type(exc).__name__}",
                        }
                    )
                    continue
            if structure_status is None:
                if compiled is None:
                    skipped.append(
                        {
                            "candidate_id": candidate_id,
                            "reason": "PARENT_NOT_AUTOMATICALLY_EXTENDABLE",
                        }
                    )
                    continue
                smiles = compiled.isomeric_smiles
                structure_key = compiled.structure_key
                candidate["structure_status"] = "SUCCESS"
                candidate["isomeric_smiles"] = smiles
                candidate["structure_key"] = structure_key
            else:
                try:
                    declared = compiler.canonicalize_isomeric_smiles(smiles)
                except StructureCompilationError:
                    skipped.append(
                        {"candidate_id": candidate_id, "reason": "INVALID_ISOMERIC_SMILES"}
                    )
                    continue
                if isinstance(structure_key, str) and structure_key != declared.structure_key:
                    skipped.append(
                        {"candidate_id": candidate_id, "reason": "STRUCTURE_KEY_MISMATCH"}
                    )
                    continue
                if compiled is not None and compiled.structure_key != declared.structure_key:
                    skipped.append(
                        {
                            "candidate_id": candidate_id,
                            "reason": "OPERATION_STRUCTURE_MISMATCH",
                        }
                    )
                    continue
                smiles = declared.isomeric_smiles
                structure_key = declared.structure_key
                candidate["isomeric_smiles"] = smiles
                candidate["structure_key"] = structure_key
            if adapted_parent is None:
                event_features = build_event_features(parent_sequence, operations)
            else:
                complete_events = [
                    *adapted_parent.modification_events,
                    *(modification_event_from_operation(item) for item in operations),
                ]
                try:
                    adapted_modified = adapt_chemical_entity(
                        parent_sequence=parent_sequence,
                        isomeric_smiles=smiles,
                        modification_events=complete_events,
                    )
                except CandidateAdaptationError:
                    skipped.append(
                        {"candidate_id": candidate_id, "reason": "INVALID_COMBINED_EVENTS"}
                    )
                    continue
                event_features = adapted_modified.event_features

        duplicate_of = raw.get("structure_duplicate_of")
        if isinstance(structure_key, str) and structure_key:
            duplicate_of = duplicate_of or first_candidate_by_structure.get(structure_key)
            first_candidate_by_structure.setdefault(structure_key, candidate_id)
        if duplicate_of:
            candidate["structure_duplicate_of"] = duplicate_of
            if not include_structure_duplicates:
                skipped.append({"candidate_id": candidate_id, "reason": "STRUCTURE_DUPLICATE"})
                continue
        if adapted_parent is None:
            parent_smiles = compiler.compile_parent(parent_sequence).isomeric_smiles
            parent_key = f"sequence:{parent_sequence}"
            parent_event_features = empty_event_features()
        else:
            parent_smiles = adapted_parent.isomeric_smiles
            parent_key = adapted_parent.structure_key
            parent_event_features = adapted_parent.event_features
        parent_identity = (parent_sequence, parent_key)
        if parent_identity not in parent_entity_index:
            parent_entity_index[parent_identity] = len(entities)
            entities.append(
                ScreeningEntity(
                    key=f"parent:{parent_key}",
                    display_sequence=parent_sequence,
                    parent_sequence=parent_sequence,
                    isomeric_smiles=parent_smiles,
                    event_features=parent_event_features,
                )
            )
        parent_indices.append(parent_entity_index[parent_identity])
        modified_indices.append(len(entities))
        entities.append(
            ScreeningEntity(
                key=f"candidate:{candidate_id}",
                display_sequence=display_sequence,
                parent_sequence=parent_sequence,
                isomeric_smiles=smiles,
                event_features=event_features,
            )
        )
        candidates.append(candidate)

    if not candidates:
        raise ValueError("No structure-success candidates remain after input filtering")
    return PreparedBatch(
        candidates=candidates,
        entities=entities,
        parent_indices=np.asarray(parent_indices, dtype=np.int64),
        modified_indices=np.asarray(modified_indices, dtype=np.int64),
        skipped=skipped,
    )


def _predict_artifact(
    artifact: Artifact,
    sequence_raw: np.ndarray,
    smiles_raw: np.ndarray,
    event_rows: Sequence[Mapping[str, Any]],
    parent_indices: np.ndarray,
    modified_indices: np.ndarray,
    target_head_index: int,
    device: torch.device,
) -> ArtifactPrediction:
    metadata = artifact.input_metadata
    sequence = standardize_embedding(
        sequence_raw, metadata["sequence_embedding_metadata"]
    )
    smiles = standardize_embedding(
        smiles_raw, metadata["smiles_embedding_metadata"]
    )
    event = event_matrix_from_metadata(event_rows, metadata["event_metadata"])
    model = instantiate_model(artifact, device)
    with torch.inference_mode():
        representation = model.encode(
            torch.as_tensor(sequence, device=device),
            torch.as_tensor(smiles, device=device),
            torch.as_tensor(event, device=device),
        )
        mic = ordinal_probabilities(model.mic_logits(representation))
        head_indices = torch.full(
            (len(parent_indices),), target_head_index, dtype=torch.long, device=device
        )
        pair_output = model.pair_output(
            representation[torch.as_tensor(parent_indices, device=device)],
            representation[torch.as_tensor(modified_indices, device=device)],
            head_indices,
        )
        pair = pair_probabilities(pair_output, model.pair_loss_mode)
        toxicity: dict[str, np.ndarray] = {}
        for task, head in (
            ("hemolysis", model.hemolysis_head),
            ("cytotoxicity", model.cytotoxicity_head),
        ):
            target_metadata = artifact.payload["toxicity_metadata"].get(task)
            if head is None or not target_metadata:
                continue
            scaled = head(representation).squeeze(1)
            toxicity[task] = (
                to_numpy(scaled) * float(target_metadata["train_std"])
                + float(target_metadata["train_mean"])
            )
    result = ArtifactPrediction(
        mic_probabilities=to_numpy(mic),
        pair_probabilities=to_numpy(pair),
        toxicity=toxicity,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def _expected_code(probabilities: np.ndarray) -> np.ndarray:
    return probabilities @ np.arange(len(LABEL_ORDER), dtype=np.float32)


def _direction(delta: float) -> str:
    if delta <= -1.0:
        return "improve"
    if delta >= 1.0:
        return "worsen"
    return "neutral"


def _zscore(values: np.ndarray) -> np.ndarray:
    std = float(np.std(values))
    if not np.isfinite(std) or std < 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - float(np.mean(values))) / std).astype(np.float32)


def _modification_group(candidate: Mapping[str, Any]) -> tuple[str, bool]:
    try:
        kinds = [str(operation["type"]) for operation in _candidate_operations(candidate)]
    except ValueError:
        events = candidate.get("modification_events")
        if not isinstance(events, list):
            return "CUSTOM:UNKNOWN_OR_UNRESOLVED", True
        macros = [str(event.get("macro_category", "UNKNOWN_OR_UNRESOLVED")) for event in events]
        group = "+".join(f"CUSTOM:{macro}" for macro in macros)
        high_risk = (
            len(events) > 1
            or any(
                macro
                in {
                    "PENDANT_GROUP",
                    "TOPOLOGY",
                    "BACKBONE_AND_SCAFFOLD",
                    "UNKNOWN_OR_UNRESOLVED",
                }
                for macro in macros
            )
        )
        return group, high_risk
    high_risk = any(
        kind
        in {
            "LIPIDATION",
            "DISULFIDE_BOND",
            "HEAD_TO_TAIL_CYCLIZATION",
            "HYDROCARBON_STAPLE",
            "NONCANONICAL_RESIDUE_SUBSTITUTION",
            "PEGYLATION",
            "GLYCOSYLATION",
            "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION",
            "BRANCHED_LIPIDATION",
        }
        for kind in kinds
    ) or len(kinds) > 1
    return "+".join(kinds), high_risk


def _guidance(
    *,
    activity_rank: int,
    candidate_count: int,
    raw_delta: float,
    pair_direction: str,
    pair_confidence: float,
    direction_agreement: float,
    signal_agreement: bool,
    near_threshold: bool,
    safety_warning: bool,
    high_risk_group: bool,
) -> dict[str, Any]:
    reasons: list[str] = []
    activity_top = activity_rank <= max(1, math.ceil(candidate_count * 0.25))
    if safety_warning:
        reasons.append("predicted HC50/IC50 deterioration reached the soft-warning threshold")
    if high_risk_group:
        reasons.append("reference guidance marks this modification group as low-support or reversal-prone")
    if not signal_agreement:
        reasons.append("MIC-delta and pair-head directions disagree")
    if direction_agreement < 0.6:
        reasons.append("seed direction agreement is below 0.60")
    if near_threshold:
        reasons.append("MIC delta is close to the +/-1 decision threshold")

    if raw_delta >= 1.0 or (
        pair_direction == "worsen" and pair_confidence >= 0.70
    ) or safety_warning:
        label = "flagged"
    elif (
        raw_delta <= -1.0
        and pair_direction == "improve"
        and pair_confidence >= 0.55
        and direction_agreement >= 0.6
        and not high_risk_group
        and not near_threshold
    ):
        label = "likely_improvement"
    elif activity_top:
        label = "activity_first"
    else:
        label = "uncertain"

    if label != "strong_improvement":
        reasons.append(
            "strong guidance is disabled because the frozen delivery omits the v9 reliability map"
        )
    return {
        "label": label,
        "rationale": {
            "activity_top_quartile": activity_top,
            "signal_agreement": signal_agreement,
            "seed_direction_agreement": direction_agreement,
            "high_risk_group": high_risk_group,
        },
        "abstain_reason": "; ".join(dict.fromkeys(reasons)) or None,
    }


class ScreeningService:
    def __init__(
        self,
        *,
        paths: ScreeningPaths | None = None,
        device: str = "",
        encoder: FrozenEmbeddingEncoder | None = None,
    ) -> None:
        self.paths = paths or ScreeningPaths.from_environment()
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.encoder = encoder or FrozenEmbeddingEncoder(
            esm_model_path=self.paths.esm_dir,
            peptideclm_model_path=self.paths.peptideclm_dir,
            device=str(self.device),
        )

    def screen_document(
        self,
        document: Mapping[str, Any],
        *,
        target_family: str,
        input_path: Path,
        include_structure_duplicates: bool = False,
    ) -> dict[str, Any]:
        self.paths.validate()
        target = normalize_target_family(target_family)
        head_index = MAIN_HEADS.index(target)
        batch = prepare_document(
            document, include_structure_duplicates=include_structure_duplicates
        )
        sequence_raw, smiles_raw = self.encoder.encode(batch.entities)
        event_rows = [entity.event_features for entity in batch.entities]

        m2_predictions: list[ArtifactPrediction] = []
        for filename in M2_CHECKPOINTS:
            artifact = load_artifact(self.paths.checkpoint_dir / filename)
            m2_predictions.append(
                _predict_artifact(
                    artifact,
                    sequence_raw,
                    smiles_raw,
                    event_rows,
                    batch.parent_indices,
                    batch.modified_indices,
                    head_index,
                    self.device,
                )
            )
        c_mlp = _predict_artifact(
            load_artifact(self.paths.checkpoint_dir / C_MLP_CHECKPOINT),
            sequence_raw,
            smiles_raw,
            event_rows,
            batch.parent_indices,
            batch.modified_indices,
            head_index,
            self.device,
        )
        v8 = _predict_artifact(
            load_artifact(self.paths.checkpoint_dir / V8_CHECKPOINT),
            sequence_raw,
            smiles_raw,
            event_rows,
            batch.parent_indices,
            batch.modified_indices,
            head_index,
            self.device,
        )
        return self._build_report(
            batch=batch,
            target=target,
            input_path=input_path,
            head_index=head_index,
            m2=m2_predictions,
            c_mlp=c_mlp,
            v8=v8,
        )

    @staticmethod
    def _build_report(
        *,
        batch: PreparedBatch,
        target: str,
        input_path: Path,
        head_index: int,
        m2: Sequence[ArtifactPrediction],
        c_mlp: ArtifactPrediction,
        v8: ArtifactPrediction,
    ) -> dict[str, Any]:
        parent = batch.parent_indices
        modified = batch.modified_indices
        m2_mic = np.stack([prediction.mic_probabilities for prediction in m2])
        m2_pair = np.stack([prediction.pair_probabilities for prediction in m2])
        ensemble_mic = np.mean(m2_mic, axis=0)
        ensemble_pair = np.mean(m2_pair, axis=0)
        parent_expected_by_seed = np.stack(
            [
                _expected_code(prediction.mic_probabilities[parent, head_index, :])
                for prediction in m2
            ]
        )
        modified_expected_by_seed = np.stack(
            [
                _expected_code(prediction.mic_probabilities[modified, head_index, :])
                for prediction in m2
            ]
        )
        delta_by_seed = modified_expected_by_seed - parent_expected_by_seed
        parent_expected = _expected_code(ensemble_mic[parent, head_index, :])
        modified_expected = _expected_code(ensemble_mic[modified, head_index, :])
        raw_delta = modified_expected - parent_expected
        pair = ensemble_pair
        pair_codes = np.argmax(pair, axis=1)
        pair_directions = [DIRECTION_LABELS[int(code)] for code in pair_codes]
        pair_confidence = np.max(pair, axis=1)
        seed_pair_codes = np.argmax(m2_pair, axis=2)
        seed_agreement = np.mean(seed_pair_codes == pair_codes[None, :], axis=0)
        c_mlp_expected = np.mean(
            _expected_code(c_mlp.mic_probabilities[modified, :, :]), axis=1
        )
        v8_improve = v8.pair_probabilities[:, 0]

        tox_parent: dict[str, np.ndarray] = {}
        tox_modified: dict[str, np.ndarray] = {}
        for task in ("hemolysis", "cytotoxicity"):
            available = [prediction.toxicity[task] for prediction in m2 if task in prediction.toxicity]
            if available:
                ensemble_tox = np.mean(np.stack(available), axis=0)
                tox_parent[task] = ensemble_tox[parent]
                tox_modified[task] = ensemble_tox[modified]
        if tox_modified:
            safety_axis = np.mean(np.stack(list(tox_modified.values())), axis=0)
        else:
            safety_axis = np.zeros(len(batch.candidates), dtype=np.float32)

        jury_score = (
            0.55 * _zscore(pair[:, 0])
            + 0.15 * _zscore(v8_improve)
            + 0.20 * _zscore(-c_mlp_expected)
            + 0.10 * _zscore(safety_axis)
        )
        activity_order = np.argsort(modified_expected, kind="stable")
        activity_rank = np.empty(len(activity_order), dtype=np.int64)
        activity_rank[activity_order] = np.arange(1, len(activity_order) + 1)

        rows: list[dict[str, Any]] = []
        for index, candidate in enumerate(batch.candidates):
            mic_direction = _direction(float(raw_delta[index]))
            signal_agreement = mic_direction == pair_directions[index]
            near_threshold = abs(abs(float(raw_delta[index])) - 1.0) <= 0.25
            safety: dict[str, Any] = {"confidence": "low_soft_warning_only"}
            safety_warning = False
            for task, endpoint in (("hemolysis", "HC50"), ("cytotoxicity", "IC50")):
                if task not in tox_modified:
                    continue
                change = float(tox_modified[task][index] - tox_parent[task][index])
                warning = change <= -1.0
                safety_warning = safety_warning or warning
                safety[endpoint] = {
                    "parent_pred_log2_uM": float(tox_parent[task][index]),
                    "modified_pred_log2_uM": float(tox_modified[task][index]),
                    "delta_log2_uM": change,
                    "warning": warning,
                }
            modification_group, high_risk = _modification_group(candidate)
            guidance = _guidance(
                activity_rank=int(activity_rank[index]),
                candidate_count=len(batch.candidates),
                raw_delta=float(raw_delta[index]),
                pair_direction=pair_directions[index],
                pair_confidence=float(pair_confidence[index]),
                direction_agreement=float(seed_agreement[index]),
                signal_agreement=signal_agreement,
                near_threshold=near_threshold,
                safety_warning=safety_warning,
                high_risk_group=high_risk,
            )
            rows.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "parent_sequence": candidate["parent_sequence"],
                    "display_sequence": candidate["display_sequence"],
                    "isomeric_smiles": candidate["isomeric_smiles"],
                    "structure_key": candidate["structure_key"],
                    "structure_status": candidate["structure_status"],
                    "operation": candidate.get("operation"),
                    "operations": candidate.get("operations"),
                    "modification_events": candidate.get("modification_events"),
                    "input_adapter": candidate.get("input_adapter"),
                    "modification_group": modification_group,
                    "activity": {
                        "parent_raw_expected_code": float(parent_expected[index]),
                        "modified_raw_expected_code": float(modified_expected[index]),
                        "c_mlp_family_mean_expected_code": float(c_mlp_expected[index]),
                        "activity_rank": int(activity_rank[index]),
                        "label_order": list(LABEL_ORDER),
                    },
                    "effect": {
                        "raw_delta": float(raw_delta[index]),
                        "mic_delta_direction": mic_direction,
                        "pair_head_direction": pair_directions[index],
                        "pair_head_confidence": float(pair_confidence[index]),
                        "pair_probabilities": {
                            label: float(pair[index, label_index])
                            for label_index, label in enumerate(DIRECTION_LABELS)
                        },
                        "seed_delta_mean": float(np.mean(delta_by_seed[:, index])),
                        "seed_delta_sd": float(np.std(delta_by_seed[:, index])),
                        "seed_direction_agreement": float(seed_agreement[index]),
                        "signal_agreement": signal_agreement,
                        "near_threshold": near_threshold,
                    },
                    "jury": {
                        "score_pair_first": float(jury_score[index]),
                        "m2_pair_p_improve": float(pair[index, 0]),
                        "v8_pair_p_improve": float(v8_improve[index]),
                        "c_mlp_family_mean_expected_code": float(c_mlp_expected[index]),
                    },
                    "support": {
                        "reliability_map_available": False,
                        "source_context": "generated_candidate",
                        "high_risk_group_from_reference_guidance": high_risk,
                    },
                    "safety": safety,
                    "guidance": guidance,
                }
            )

        rows.sort(key=lambda row: (-row["jury"]["score_pair_first"], row["candidate_id"]))
        for rank, row in enumerate(rows, start=1):
            row["jury"]["rank"] = rank
        label_counts: dict[str, int] = {}
        for row in rows:
            label = row["guidance"]["label"]
            label_counts[label] = label_counts.get(label, 0) + 1
        report = {
            "schema_version": SCHEMA_VERSION,
            "status": "SUCCESS",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": {"input_path": str(input_path.resolve())},
            "target_family_head": target,
            "model": {
                "primary": "Ours-M2-rev-ens",
                "shortlist": "Ours-screen-pairFirst",
                "reference_repository": REFERENCE_REPOSITORY,
                "reference_commit": REFERENCE_COMMIT,
                "m2_seed_count": len(m2),
                "toxicity_policy": "soft_warning_only",
                "strong_guidance_enabled": False,
            },
            "summary": {
                "input_candidate_count": len(batch.candidates) + len(batch.skipped),
                "screened_candidate_count": len(batch.candidates),
                "skipped_candidate_count": len(batch.skipped),
                "guidance_label_counts": label_counts,
            },
            "skipped_candidates": batch.skipped,
            "candidates": rows,
        }
        LocalSchemaValidator().assert_valid(report, OUTPUT_SCHEMA)
        return report

    def screen_file(
        self,
        input_path: Path,
        output_path: Path,
        *,
        target_family: str,
        include_structure_duplicates: bool = False,
    ) -> dict[str, Any]:
        with input_path.open("r", encoding="utf-8") as handle:
            document = json.load(handle)
        if not isinstance(document, Mapping):
            raise ValueError("screening input JSON root must be an object")
        report = self.screen_document(
            document,
            target_family=target_family,
            input_path=input_path,
            include_structure_duplicates=include_structure_duplicates,
        )
        _atomic_write_json(output_path, report)
        return report
