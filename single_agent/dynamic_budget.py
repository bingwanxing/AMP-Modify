"""Dynamic proposal-slot allocation for the single-agent search.

The allocator is deliberately deterministic.  The reasoning layer may suggest a
mechanism and local region, while this module owns phase detection, slot quotas,
coverage gates, and the per-operation concentration bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from math import sqrt
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from generation.combiner import operation_semantic_fingerprint
from generation.modification_events import MODIFICATION_METADATA
from generation.validator import canonical_json
from single_agent.modification_space import (
    ModificationSpaceError,
    compile_generation_constraints,
    enumerate_operations,
    expand_modification_terms,
)

_RESIDUE_CHARGE = {
    "K": 1.0,
    "R": 1.0,
    "H": 0.1,
    "D": -1.0,
    "E": -1.0,
}
_RESIDUE_SIDECHAIN_HEAVY = {
    "G": 0,
    "A": 1,
    "S": 2,
    "C": 2,
    "T": 3,
    "V": 3,
    "P": 3,
    "D": 4,
    "N": 4,
    "I": 4,
    "L": 4,
    "M": 4,
    "E": 5,
    "Q": 5,
    "K": 5,
    "H": 6,
    "F": 7,
    "R": 7,
    "Y": 8,
    "W": 10,
}
_HYDROPHOBIC_CORE_RESIDUES = frozenset("LIVFWY")
_REAGENT_COMPLEXITY_CACHE: dict[tuple[str, str, str], tuple[int, int, int, str]] = {}


PHASE_COVERAGE = "coverage"
PHASE_CALIBRATION = "calibration"
PHASE_OPTIMIZATION = "optimization"
BUCKET_COVERAGE = "coverage"
BUCKET_EXPLORATION = "exploration"
BUCKET_OPTIMIZATION = "optimization"
BUCKET_COMBINATION = "combination"
BUCKETS = (BUCKET_COVERAGE, BUCKET_EXPLORATION, BUCKET_OPTIMIZATION, BUCKET_COMBINATION)


@dataclass(frozen=True, slots=True)
class DynamicBudgetConfig:
    slot_budget: int = 100
    minimum_type_coverage: int = 6
    minimum_macro_coverage: int = 4
    minimum_evaluated_per_type: int = 3
    minimum_comparable_types: int = 2
    max_type_share: float = 0.50
    max_batch_size: int = 20
    parsimony_mode: bool = False
    single_edit_min_slots: int = 70
    edit_complexity_penalty: float = 0.08

    def __post_init__(self) -> None:
        if self.slot_budget < 1:
            raise ValueError("slot_budget must be positive")
        if self.minimum_type_coverage < 1 or self.minimum_macro_coverage < 1:
            raise ValueError("coverage minima must be positive")
        if self.minimum_evaluated_per_type < 1:
            raise ValueError("minimum_evaluated_per_type must be positive")
        if self.minimum_comparable_types < 1:
            raise ValueError("minimum_comparable_types must be positive")
        if not 0 < self.max_type_share <= 1:
            raise ValueError("max_type_share must be in (0, 1]")
        if self.max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        if self.single_edit_min_slots < 0:
            raise ValueError("single_edit_min_slots must be >= 0")
        if self.edit_complexity_penalty < 0:
            raise ValueError("edit_complexity_penalty must be >= 0")


@dataclass(frozen=True, slots=True)
class DynamicBudgetAllocation:
    phase: str
    slot_budget: int
    consumed_slots: int
    remaining_slots: int
    requested_slots: int
    bucket_quotas: Mapping[str, int]
    type_quotas: Mapping[str, int]
    type_order: tuple[str, ...]
    preferred_types: tuple[str, ...]
    available_types: tuple[str, ...]
    available_macros: tuple[str, ...]
    covered_types: tuple[str, ...]
    covered_macros: tuple[str, ...]
    type_sample_counts: Mapping[str, int]
    type_scores: Mapping[str, float]
    combination_sample_counts: Mapping[str, int]
    combination_scores: Mapping[str, float]
    max_type_slots: int
    exceptions: tuple[str, ...] = ()
    parsimony_mode: bool = False
    single_edit_min_slots: int = 70
    edit_complexity_penalty: float = 0.08

    @property
    def coverage_enforced(self) -> bool:
        return self.phase == PHASE_COVERAGE and not self.exceptions

    @property
    def active_quota(self) -> int:
        return sum(self.type_quotas.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "slot_budget": self.slot_budget,
            "consumed_slots": self.consumed_slots,
            "remaining_slots": self.remaining_slots,
            "requested_slots": self.requested_slots,
            "bucket_quotas": dict(self.bucket_quotas),
            "type_quotas": dict(self.type_quotas),
            "type_order": list(self.type_order),
            "preferred_types": list(self.preferred_types),
            "available_types": list(self.available_types),
            "available_macros": list(self.available_macros),
            "covered_types": list(self.covered_types),
            "covered_macros": list(self.covered_macros),
            "type_sample_counts": dict(self.type_sample_counts),
            "type_scores": dict(self.type_scores),
            "combination_sample_counts": dict(self.combination_sample_counts),
            "combination_scores": dict(self.combination_scores),
            "max_type_slots": self.max_type_slots,
            "exceptions": list(self.exceptions),
            "parsimony_mode": self.parsimony_mode,
            "single_edit_min_slots": self.single_edit_min_slots,
            "edit_complexity_penalty": self.edit_complexity_penalty,
        }


class DynamicBudgetAllocator:
    """Allocate a bounded request from the current candidate/evidence state."""

    def __init__(self, config: DynamicBudgetConfig | None = None) -> None:
        self.config = config or DynamicBudgetConfig()

    def allocate(
        self,
        state: Any,
        *,
        requested_slots: int,
        action: str = "GENERATE",
        strategy: Any | None = None,
        source_candidate: Any | None = None,
        respect_strategy: bool = False,
    ) -> DynamicBudgetAllocation:
        if isinstance(requested_slots, bool) or requested_slots < 1:
            raise ValueError("requested_slots must be a positive integer")
        constraints = self.generation_constraints(state, strategy, respect_strategy=respect_strategy)
        operations = enumerate_operations(constraints)
        available_types = tuple(constraints.modification_types)
        available_macros = tuple(
            dict.fromkeys(str(MODIFICATION_METADATA[item]["macro_category"]) for item in available_types)
        )
        preferred_types = self._preferred_types(strategy, available_types)
        existing = {
            operation_semantic_fingerprint(candidate.operations)
            for candidate in state.candidates.candidates
            if candidate.operations
        }
        remaining_by_type = {item: 0 for item in available_types}
        for operation in operations:
            if operation_semantic_fingerprint((operation,)) not in existing:
                remaining_by_type[str(operation["type"])] += 1

        evaluated = [
            candidate
            for candidate in state.candidates.candidates
            if candidate.external_evaluation is not None and candidate.constraint_check.passed
        ]
        (
            samples,
            scores,
            combination_samples,
            combination_scores,
        ) = self._evidence_scores(evaluated, available_types)

        if self.config.parsimony_mode:
            structural_single_counts = {item: 0 for item in available_types}
            for candidate in state.candidates.candidates:
                if (
                    candidate.constraint_check.passed
                    and len(getattr(candidate, "operations", ())) == 1
                ):
                    item = str(candidate.operations[0].get("type"))
                    if item in structural_single_counts:
                        structural_single_counts[item] += 1
            samples = {
                item: max(samples[item], structural_single_counts[item])
                for item in available_types
            }

        covered_types = tuple(item for item in available_types if samples[item] > 0)
        covered_macros = tuple(
            macro
            for macro in available_macros
            if any(
                macro == str(MODIFICATION_METADATA[item]["macro_category"])
                for item in covered_types
            )
        )
        minimum_types = min(self.config.minimum_type_coverage, len(available_types))
        minimum_macros = min(self.config.minimum_macro_coverage, len(available_macros))
        coverage_met = len(covered_types) >= minimum_types and len(covered_macros) >= minimum_macros
        comparable_types = tuple(
            item
            for item in available_types
            if samples[item] >= self.config.minimum_evaluated_per_type
        )
        stable = len(comparable_types) >= min(
            self.config.minimum_comparable_types,
            len(available_types),
        )
        phase = (
            PHASE_COVERAGE
            if not coverage_met
            else PHASE_OPTIMIZATION
            if stable
            else PHASE_CALIBRATION
        )

        consumed = self._consumed_slots(state)
        remaining_slots = max(0, self.config.slot_budget - consumed)
        batch = min(requested_slots, remaining_slots, self.config.max_batch_size)
        bucket_quotas = self._bucket_quotas(batch, phase, action, bool(source_candidate))
        exceptions: list[str] = []
        hard_terms = tuple(state.task.hard_constraints.allowed_edit_types)
        try:
            hard_types = expand_modification_terms(hard_terms)
        except ModificationSpaceError:
            hard_types = available_types
        if len(hard_types) <= 1:
            exceptions.append("user_type_constraint")
        if sum(remaining_by_type.values()) <= batch:
            exceptions.append("legal_space_exhausted")
        if available_types and sum(remaining_by_type.values()) == remaining_by_type.get(available_types[0], 0):
            exceptions.append("other_types_exhausted")
        max_type_slots = max(1, int(self.config.slot_budget * self.config.max_type_share))
        type_quotas = self._type_quotas(
            state,
            available_types,
            available_macros,
            covered_macros,
            samples,
            scores,
            combination_scores,
            preferred_types,
            remaining_by_type,
            batch,
            phase,
            bucket_quotas,
            max_type_slots=max_type_slots,
            exceptions=exceptions,
        )
        order = tuple(item for item, _ in sorted(type_quotas.items(), key=lambda pair: (-pair[1], available_types.index(pair[0]))))
        return DynamicBudgetAllocation(
            phase=phase,
            slot_budget=self.config.slot_budget,
            consumed_slots=consumed,
            remaining_slots=remaining_slots,
            requested_slots=batch,
            bucket_quotas=bucket_quotas,
            type_quotas=type_quotas,
            type_order=order,
            preferred_types=preferred_types,
            available_types=available_types,
            available_macros=available_macros,
            covered_types=covered_types,
            covered_macros=covered_macros,
            type_sample_counts=samples,
            type_scores={item: round(value, 8) for item, value in scores.items()},
            combination_sample_counts=combination_samples,
            combination_scores={
                item: round(value, 8) for item, value in combination_scores.items()
            },
            max_type_slots=max_type_slots,
            exceptions=tuple(dict.fromkeys(exceptions)),
            parsimony_mode=self.config.parsimony_mode,
            single_edit_min_slots=self.config.single_edit_min_slots,
            edit_complexity_penalty=self.config.edit_complexity_penalty,
        )

    def action_limit(self, allocation: DynamicBudgetAllocation, action: str, configured_cap: int) -> int:
        if self.config.parsimony_mode:
            if action in {"GENERATE", "DIVERSIFY"}:
                return min(configured_cap, self.config.max_batch_size, allocation.requested_slots)
            if action == "REFINE":
                refine_total_budget = max(1, self.config.slot_budget - self.config.single_edit_min_slots)
                return min(
                    configured_cap,
                    self.config.max_batch_size,
                    refine_total_budget,
                    allocation.requested_slots,
                )
        if action in {"GENERATE", "DIVERSIFY"}:
            relevant = allocation.bucket_quotas[BUCKET_COVERAGE] + allocation.bucket_quotas[BUCKET_EXPLORATION]
        elif action == "REFINE":
            relevant = allocation.bucket_quotas[BUCKET_OPTIMIZATION] + allocation.bucket_quotas[BUCKET_COMBINATION]
        else:
            relevant = allocation.requested_slots
        return min(configured_cap, self.config.max_batch_size, relevant or allocation.requested_slots)

    @staticmethod
    def _score_observations(
        observations: Mapping[str, Sequence[tuple[float, float | None]]],
    ) -> tuple[dict[str, int], dict[str, float]]:
        """Return repeatability- and uncertainty-adjusted scores by type."""

        counts: dict[str, int] = {}
        scores: dict[str, float] = {}
        for item, values in observations.items():
            counts[item] = len(values)
            if not values:
                scores[item] = 0.0
                continue
            deltas = [item_value[0] for item_value in values]
            mean = sum(deltas) / len(deltas)
            consistency = sum(value > 0 for value in deltas) / len(deltas)
            uncertainties = [value for _, value in values if value is not None]
            mean_uncertainty = sum(uncertainties) / len(uncertainties) if uncertainties else 1.0
            scores[item] = (
                max(0.0, mean)
                * (0.5 + 0.5 * consistency)
                * (1.0 - min(mean_uncertainty, 1.0))
            )
        return counts, scores

    def _evidence_scores(
        self,
        evaluated: Sequence[Any],
        available_types: Sequence[str],
    ) -> tuple[dict[str, int], dict[str, float], dict[str, int], dict[str, float]]:
        """Separate attributable type evidence from raw combination outcomes."""

        type_observations = {item: [] for item in available_types}
        combination_observations = {item: [] for item in available_types}
        by_signature = {
            operation_semantic_fingerprint(candidate.operations): candidate
            for candidate in evaluated
            if candidate.operations
        }
        for candidate in evaluated:
            operations = tuple(candidate.operations)
            if not operations:
                continue
            delta = float(candidate.objective_delta or 0.0)
            uncertainty = candidate.external_evaluation.uncertainty
            candidate_types = self._candidate_types(candidate)
            if len(operations) == 1:
                item = str(operations[0].get("type"))
                if item in type_observations:
                    type_observations[item].append((delta, uncertainty))
                continue

            # A raw combination only informs interaction/refine ranking.  It
            # becomes type evidence only when its exact background was tested.
            complexity_penalty = (
                self.config.edit_complexity_penalty * (len(operations) - 1)
                if self.config.parsimony_mode
                else 0.0
            )
            for item in candidate_types:
                if item in combination_observations:
                    combination_observations[item].append((delta - complexity_penalty, uncertainty))

            for index, operation in enumerate(operations):
                item = str(operation.get("type"))
                if item not in type_observations:
                    continue
                if sum(str(other.get("type")) == item for other in operations) != 1:
                    continue
                background_operations = (*operations[:index], *operations[index + 1 :])
                background = by_signature.get(
                    operation_semantic_fingerprint(background_operations)
                )
                if background is None:
                    continue
                background_uncertainty = background.external_evaluation.uncertainty
                if uncertainty is None or background_uncertainty is None:
                    paired_uncertainty = None
                else:
                    paired_uncertainty = min(
                        1.0,
                        sqrt(float(uncertainty) ** 2 + float(background_uncertainty) ** 2),
                    )
                type_observations[item].append(
                    (delta - float(background.objective_delta or 0.0), paired_uncertainty)
                )

        counts, scores = self._score_observations(type_observations)
        combination_counts, combination_scores = self._score_observations(
            combination_observations
        )
        return counts, scores, combination_counts, combination_scores

    def order_operations_within_type(
        self,
        state: Any,
        operations: Sequence[Mapping[str, Any]],
        type_order: Sequence[str],
    ) -> list[dict[str, Any]]:
        """Interleave structural strata inside each type before quota truncation."""

        grouped: dict[str, list[dict[str, Any]]] = {}
        for operation in operations:
            grouped.setdefault(str(operation["type"]), []).append(dict(operation))
        known_order = {item: index for index, item in enumerate(type_order)}
        ordered_types = sorted(grouped, key=lambda item: (known_order.get(item, len(known_order)), item))
        sequence = str(state.task.source_sequence)
        ordered: list[dict[str, Any]] = []
        for operation_type in ordered_types:
            if self.config.parsimony_mode:
                ordered.extend(
                    self._parsimony_order_within_type(
                        state,
                        grouped[operation_type],
                        operation_type,
                    )
                )
                continue
            positive_positions = self._positive_signal_positions(state, operation_type)
            profiles = [
                (operation, self._operation_sampling_profile(operation, sequence, positive_positions))
                for operation in grouped[operation_type]
            ]
            ordered.extend(self._balanced_type_order(profiles))
        return ordered

    def _parsimony_order_within_type(
        self,
        state: Any,
        operations: Sequence[dict[str, Any]],
        operation_type: str,
    ) -> list[dict[str, Any]]:
        """Order operations by synthetic accessibility, biophysical parsimony, and site balance."""
        objective_direction = str(getattr(getattr(state.task, "objective", None), "direction", None) or "")
        if hasattr(state.task.objective.direction, "value"):
            objective_direction = state.task.objective.direction.value
        queues: dict[tuple[int, tuple[int, ...]], list[tuple[tuple[Any, ...], dict[str, Any]]]] = {}
        for operation in operations:
            positions = self._operation_positions(operation)
            site_tier = self._operation_site_tier(operation, operation_type, positions)
            reagent_key = self._operation_reagent_parsimony_key(
                operation,
                operation_type,
                positions,
                objective_direction=objective_direction,
            )
            site_key = (site_tier, positions)
            queues.setdefault(site_key, []).append(((site_tier, *reagent_key), operation))

        for items in queues.values():
            items.sort(key=lambda pair: pair[0])

        popped_counts = {site_key: 0 for site_key in queues}
        ordered: list[dict[str, Any]] = []
        while any(queues.values()):
            best_site = min(
                (site_key for site_key, items in queues.items() if items),
                key=lambda site_key: (
                    queues[site_key][0][0][0],  # site_tier
                    queues[site_key][0][0][1],  # bio_tier / extra_func tier
                    popped_counts[site_key],    # site balance
                    queues[site_key][0][0][2:], # synth_liability / heavy / span
                    site_key[1],                # positions tie-break
                ),
            )
            _, chosen = queues[best_site].pop(0)
            popped_counts[best_site] += 1
            ordered.append(chosen)
        return ordered

    @staticmethod
    def _operation_site_tier(
        operation: Mapping[str, Any],
        operation_type: str,
        positions: tuple[int, ...],
    ) -> int:
        site = operation.get("attachment_site")
        if isinstance(site, Mapping):
            if site.get("kind") == "N_TERMINUS":
                return 0
            return 2
        if operation_type in {"N_TERMINAL_ACETYLATION", "C_TERMINAL_AMIDATION"}:
            return 0
        if operation_type in {"GLYCOSYLATION"}:
            return 0
        if len(positions) == 1 and operation_type not in {
            "HEAD_TO_TAIL_CYCLIZATION",
            "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION",
        }:
            return 1
        return 3

    @classmethod
    def _operation_reagent_parsimony_key(
        cls,
        operation: Mapping[str, Any],
        operation_type: str,
        positions: tuple[int, ...],
        *,
        objective_direction: str,
    ) -> tuple[Any, ...]:
        if operation_type == "CANONICAL_RESIDUE_SUBSTITUTION":
            from_res = str(operation.get("from_residue", ""))
            to_res = str(operation.get("to_residue", ""))
            synth_liability = 2 if to_res in "CMP" else (1 if to_res == "G" else 0)
            if objective_direction == "improve":
                dq = _RESIDUE_CHARGE.get(to_res, 0.0) - _RESIDUE_CHARGE.get(from_res, 0.0)
                if dq < -0.5 or (from_res in _HYDROPHOBIC_CORE_RESIDUES and to_res not in _HYDROPHOBIC_CORE_RESIDUES):
                    bio_tier = 3
                elif dq > 0.5 and from_res not in _HYDROPHOBIC_CORE_RESIDUES:
                    bio_tier = 0
                elif {from_res, to_res} <= {"D", "E"}:
                    bio_tier = 2
                else:
                    bio_tier = 1
            else:
                bio_tier = 0
            heavy = _RESIDUE_SIDECHAIN_HEAVY.get(to_res, 20)
            return (bio_tier, synth_liability, heavy, to_res)

        if operation_type in {"LIPIDATION", "BRANCHED_LIPIDATION", "PEGYLATION", "GLYCOSYLATION"}:
            return cls._rdkit_pendant_parsimony_key(operation, operation_type)

        span = (max(positions) - min(positions)) if len(positions) >= 2 else 0
        return (0, 0, span, canonical_json(dict(operation)))

    @staticmethod
    def _rdkit_pendant_parsimony_key(
        operation: Mapping[str, Any],
        operation_type: str,
    ) -> tuple[int, int, int, str]:
        probe_op = dict(operation)
        if "attachment_site" in probe_op:
            probe_op["attachment_site"] = {"kind": "N_TERMINUS"}
        serialized = canonical_json(probe_op)
        cache_key = (
            os.environ.get("AMP_SMILES_TEMPLATE_PATH", ""),
            os.environ.get("AMP_GENERATION_ASSETS_ROOT", ""),
            serialized,
        )
        cached = _REAGENT_COMPLEXITY_CACHE.get(cache_key)
        if cached is not None:
            return cached
        try:
            from rdkit import Chem
            from smiles.compiler import CandidateStructureCompiler

            compiler = CandidateStructureCompiler()
            probe_seq = "AKAAA"
            base_mol = Chem.MolFromSmiles(compiler.compile_parent(probe_seq).isomeric_smiles)
            mod_mol = Chem.MolFromSmiles(
                compiler.compile_operations(probe_seq, [probe_op]).isomeric_smiles
            )
            if base_mol is None or mod_mol is None:
                raise ValueError("failed to parse probe SMILES")
            d_heavy = max(0, mod_mol.GetNumHeavyAtoms() - base_mol.GetNumHeavyAtoms())
            base_hetero = sum(1 for a in base_mol.GetAtoms() if a.GetAtomicNum() not in (1, 6))
            mod_hetero = sum(1 for a in mod_mol.GetAtoms() if a.GetAtomicNum() not in (1, 6))
            base_unsat = sum(1 for b in base_mol.GetBonds() if b.GetBondTypeAsDouble() > 1.0)
            mod_unsat = sum(1 for b in mod_mol.GetBonds() if b.GetBondTypeAsDouble() > 1.0)
            base_branch = sum(
                1 for a in base_mol.GetAtoms() if a.GetAtomicNum() == 6 and a.GetDegree() >= 3
            )
            mod_branch = sum(
                1 for a in mod_mol.GetAtoms() if a.GetAtomicNum() == 6 and a.GetDegree() >= 3
            )
            extra_hetero = max(0, (mod_hetero - base_hetero) - 1)
            extra_unsat = max(0, (mod_unsat - base_unsat) - 1)
            extra_branch = max(0, (mod_branch - base_branch) - 1)
            extra_func = extra_hetero + extra_unsat + extra_branch
            result = (int(extra_func > 0), extra_func, d_heavy, serialized)
        except Exception:
            result = (0, 0, 0, serialized)
        _REAGENT_COMPLEXITY_CACHE[cache_key] = result
        return result

    def _positive_signal_positions(self, state: Any, operation_type: str) -> tuple[int, ...]:
        positions: set[int] = set()
        for candidate in state.candidates.candidates:
            if (
                candidate.external_evaluation is None
                or float(candidate.objective_delta or 0.0) <= 0
                or len(candidate.operations) != 1
                or str(candidate.operations[0].get("type")) != operation_type
            ):
                continue
            positions.update(self._operation_positions(candidate.operations[0]))
        return tuple(sorted(positions))

    @staticmethod
    def _operation_positions(operation: Mapping[str, Any]) -> tuple[int, ...]:
        positions: set[int] = set()

        def collect(value: Any, key: str | None = None) -> None:
            if isinstance(value, Mapping):
                for child_key, child_value in value.items():
                    collect(child_value, str(child_key))
                return
            if isinstance(value, (list, tuple)):
                for item in value:
                    collect(item, key)
                return
            if key is not None and "position" in key.lower() and isinstance(value, int) and not isinstance(value, bool):
                if value > 0:
                    positions.add(value)

        collect(operation)
        return tuple(sorted(positions))

    @classmethod
    def _operation_sampling_profile(
        cls,
        operation: Mapping[str, Any],
        sequence: str,
        positive_positions: Sequence[int],
    ) -> tuple[str, str, str, str, str]:
        positions = cls._operation_positions(operation)
        if not positions:
            operation_type = str(operation["type"])
            if operation_type == "N_TERMINAL_ACETYLATION":
                positions = (1,)
            elif operation_type == "C_TERMINAL_AMIDATION":
                positions = (len(sequence),)
            elif operation_type == "HEAD_TO_TAIL_CYCLIZATION":
                positions = (1, len(sequence))
        arity = f"{len(positions)}_site" if positions else "global"
        regions = tuple(dict.fromkeys(cls._sequence_region(position, len(sequence)) for position in positions))
        region = "+".join(regions) if regions else "global"
        backgrounds = tuple(
            dict.fromkeys(cls._residue_background(sequence[position - 1]) for position in positions)
        )
        background = "+".join(backgrounds) if backgrounds else "global"
        near_signal = bool(positive_positions) and any(
            abs(position - signal_position) <= 2
            for position in positions
            for signal_position in positive_positions
        )
        signal = "positive_neighborhood" if near_signal else "control"
        serialized = json.dumps(operation, sort_keys=True, separators=(",", ":"))
        stable_tiebreak = sha256(serialized.encode("utf-8")).hexdigest()
        return arity, region, background, signal, stable_tiebreak

    @staticmethod
    def _sequence_region(position: int, sequence_length: int) -> str:
        third = max(1, (sequence_length + 2) // 3)
        if position <= third:
            return "N"
        if position > sequence_length - third:
            return "C"
        return "MIDDLE"

    @staticmethod
    def _residue_background(residue: str) -> str:
        if residue in "KRH":
            return "cationic"
        if residue in "DE":
            return "anionic"
        if residue in "STNQ":
            return "polar"
        if residue in "GP":
            return "structure_breaking"
        return "hydrophobic"

    @staticmethod
    def _balanced_type_order(
        profiles: Sequence[tuple[dict[str, Any], tuple[str, str, str, str, str]]],
    ) -> list[dict[str, Any]]:
        """Choose the least-covered strata before a stable operation tie-break."""

        remaining = list(profiles)
        counts = [dict[str, int]() for _ in range(4)]
        ordered: list[dict[str, Any]] = []
        while remaining:
            selected_index = min(
                range(len(remaining)),
                key=lambda index: (
                    tuple(
                        counts[dimension].get(remaining[index][1][dimension], 0)
                        for dimension in range(4)
                    )
                    + (remaining[index][1][4],)
                ),
            )
            operation, profile = remaining.pop(selected_index)
            ordered.append(operation)
            for index, value in enumerate(profile[:4]):
                counts[index][value] = counts[index].get(value, 0) + 1
        return ordered

    @staticmethod
    def _candidate_types(candidate: Any) -> tuple[str, ...]:
        operations = getattr(candidate, "operations", ())
        return tuple(dict.fromkeys(str(item.get("type")) for item in operations if item.get("type")))

    @staticmethod
    def _consumed_slots(state: Any) -> int:
        history_total = 0
        for observation in state.memory.tool_history:
            if observation.tool != "generate_candidates":
                continue
            value = observation.query.get("generation_budget")
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                history_total += value
        return max(history_total, int(state.search.candidate_statistics.num_generated))

    def _generated_type_counts(self, state: Any, types: Sequence[str]) -> dict[str, int]:
        candidate_counts = {item: 0 for item in types}
        for candidate in state.candidates.candidates:
            for item in self._candidate_types(candidate):
                if item in candidate_counts:
                    candidate_counts[item] += 1
        delivered_counts = {item: 0 for item in types}
        for observation in state.memory.tool_history:
            if observation.tool != "generate_candidates":
                continue
            delivery = observation.query.get("type_quota_delivery")
            if not isinstance(delivery, Mapping):
                continue
            for item, value in delivery.items():
                if item not in delivered_counts or not isinstance(value, int) or isinstance(value, bool):
                    continue
                delivered_counts[item] += max(0, value)
        return {item: max(candidate_counts[item], delivered_counts[item]) for item in types}

    @staticmethod
    def generation_constraints(state: Any, strategy: Any | None, *, respect_strategy: bool = False) -> Any:
        if strategy is None:
            strategy = SimpleNamespace(
                edit_types=state.task.hard_constraints.allowed_edit_types,
                regions=(),
                exclude_regions=(),
                protected_positions=(),
            )
        if respect_strategy and strategy is not None:
            return compile_generation_constraints(state, strategy)
        # Capacity and coverage are measured against the hard task space;
        # strategy regions remain active so local chemistry is still respected.
        broad = SimpleNamespace(
            edit_types=state.task.hard_constraints.allowed_edit_types,
            regions=getattr(strategy, "regions", ()),
            exclude_regions=getattr(strategy, "exclude_regions", ()),
            protected_positions=getattr(strategy, "protected_positions", ()),
        )
        try:
            return compile_generation_constraints(state, broad)
        except ModificationSpaceError:
            return compile_generation_constraints(state, strategy)

    @staticmethod
    def _preferred_types(strategy: Any | None, available_types: Sequence[str]) -> tuple[str, ...]:
        terms = tuple(getattr(strategy, "edit_types", ()))
        if not terms:
            return ()
        try:
            requested = set(expand_modification_terms(terms))
        except ModificationSpaceError:
            return ()
        return tuple(item for item in available_types if item in requested)

    def _bucket_quotas(self, batch: int, phase: str, action: str, has_source: bool) -> dict[str, int]:
        if phase == PHASE_COVERAGE:
            weights = [0.55, 0.30, 0.10, 0.05]
        elif phase == PHASE_CALIBRATION:
            weights = [0.10, 0.40, 0.35, 0.15]
        else:
            weights = [0.05, 0.15, 0.45, 0.35]
        if not has_source:
            weights[3] = 0.0
        if action in {"GENERATE", "DIVERSIFY"}:
            weights[2] *= 0.75
            weights[3] *= 0.50
        elif action == "REFINE":
            weights[0] *= 0.50
            weights[1] *= 0.75
        total = sum(weights)
        if total <= 0:
            weights = [1.0, 0.0, 0.0, 0.0]
            total = 1.0
        raw = [batch * weight / total for weight in weights]
        quotas = [int(value) for value in raw]
        for index in sorted(range(4), key=lambda item: (-(raw[item] - quotas[item]), item))[: batch - sum(quotas)]:
            quotas[index] += 1
        return dict(zip(BUCKETS, quotas))

    def _type_quotas(
        self,
        state: Any,
        types: Sequence[str],
        macros: Sequence[str],
        covered_macros: Sequence[str],
        samples: Mapping[str, int],
        scores: Mapping[str, float],
        combination_scores: Mapping[str, float],
        preferred_types: Sequence[str],
        capacity: Mapping[str, int],
        batch: int,
        phase: str,
        bucket_quotas: Mapping[str, int],
        *,
        max_type_slots: int,
        exceptions: Sequence[str],
    ) -> dict[str, int]:
        generated = self._generated_type_counts(state, types)
        limits = {
            item: max(0, min(capacity.get(item, 0), max_type_slots - generated[item]))
            for item in types
        }
        unrestricted = bool(set(exceptions) & {"user_type_constraint", "legal_space_exhausted", "other_types_exhausted"})
        if unrestricted:
            limits = {item: capacity.get(item, 0) for item in types}
        quotas = {item: 0 for item in types}
        if not types or batch <= 0:
            return quotas

        def rank(item: str, bucket: str) -> tuple[float, ...]:
            macro = str(MODIFICATION_METADATA[item]["macro_category"])
            preferred = float(item in preferred_types)
            strict_pref = (
                preferred
                if (self.config.parsimony_mode and phase != PHASE_COVERAGE and preferred_types)
                else 0.0
            )
            if bucket == BUCKET_COVERAGE:
                return (strict_pref, float(samples[item] == 0) + float(macro not in covered_macros) * 0.5, preferred, -samples[item], -types.index(item))
            if bucket == BUCKET_EXPLORATION:
                return (strict_pref, 1.0 / (1 + samples[item]), preferred, -scores[item], -types.index(item))
            if bucket == BUCKET_COMBINATION:
                return (strict_pref, combination_scores[item], preferred, -samples[item], -types.index(item))
            return (strict_pref, scores[item], preferred, -samples[item], -types.index(item))

        for bucket in BUCKETS:
            slots = bucket_quotas[bucket]
            if bucket == BUCKET_COMBINATION and not any(generated.values()):
                slots = 0
            ordered = sorted(types, key=lambda item: rank(item, bucket), reverse=True)
            for item in ordered:
                if slots <= 0:
                    break
                if limits[item] <= quotas[item]:
                    continue
                quotas[item] += 1
                slots -= 1
            while slots > 0:
                candidates = [item for item in ordered if quotas[item] < limits[item]]
                if not candidates:
                    break
                if self.config.parsimony_mode and phase != PHASE_COVERAGE and preferred_types:
                    item = max(
                        candidates,
                        key=lambda value: (
                            value in preferred_types,
                            scores.get(value, 0.0),
                            limits[value] - quotas[value],
                            -types.index(value),
                        ),
                    )
                else:
                    item = max(candidates, key=lambda value: (limits[value] - quotas[value], -types.index(value)))
                quotas[item] += 1
                slots -= 1
        return quotas
