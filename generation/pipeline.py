"""End-to-end AMP modification instruction-generation pipeline."""

from __future__ import annotations

import hashlib
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from fractions import Fraction
from typing import Any, Callable, Protocol

from generation.config import GenerationConfig
from generation.evidence_validation import (
    merge_instruction_metadata,
    validate_evidence_references,
)
from generation.model_client import (
    ModelCallError,
    ModelResult,
    load_structured_output_schema,
)
from generation.modification_events import modification_event_from_operation
from generation.prompts import (
    STAGE1_SYSTEM_PROMPT,
    STAGE2_SYSTEM_PROMPT,
    build_stage1_prompt,
    build_stage2_prompt,
)
from generation.renderer import render_display_sequence
from generation.validator import (
    STAGE1_SCHEMA,
    STAGE2_SCHEMAS,
    ContractError,
    GenerationRuleValidator,
    ASSETS_ROOT,
    canonical_json,
)
from generation.transport import create_model_client
from knowledge.evidence import EvidenceProvider, RulesOnlyEvidenceProvider
from knowledge.retrieval import SQLiteEvidenceProvider


OUTPUT_SCHEMA = ASSETS_ROOT / "schemas" / "instruction-generation-response.schema.json"


class JSONModelClient(Protocol):
    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        schema_name: str,
    ) -> ModelResult: ...


@dataclass
class Stage2Outcome:
    modification_type: str
    quota: int
    accepted: list[dict[str, Any]]
    attempts: int
    model_calls: int
    last_error_code: str | None = None
    last_error_message: str | None = None


def deterministic_stage1_plan(context: dict[str, Any]) -> dict[str, Any]:
    applicable = context["applicable_modifications"]
    type_order = {name: index for index, name in enumerate(applicable)}
    quotas = {modification_type: 1 for modification_type in applicable}
    extra_quotas = {modification_type: 0 for modification_type in applicable}
    remaining = context["target_candidate_count"] - len(quotas)
    while remaining:
        eligible = [
            modification_type
            for modification_type, details in applicable.items()
            if quotas[modification_type] < details["type_cap"]
        ]
        if not eligible:
            raise RuntimeError("candidate capacity is below the validated Stage 1 target")
        positively_relevant = [
            modification_type
            for modification_type in eligible
            if applicable[modification_type]["objective_relevance_score"] > 0
        ]
        allocation_pool = positively_relevant or eligible
        selected = min(
            allocation_pool,
            key=lambda modification_type: (
                Fraction(
                    extra_quotas[modification_type] + 1,
                    applicable[modification_type]["objective_relevance_score"] or 1,
                ),
                type_order[modification_type],
            ),
        )
        quotas[selected] += 1
        extra_quotas[selected] += 1
        remaining -= 1
    return {
        "tasks": [
            {"modification_type": modification_type, "candidate_quota": quota}
            for modification_type, quota in quotas.items()
        ]
    }


class CandidateGenerator:
    def __init__(
        self,
        config: GenerationConfig | None = None,
        *,
        validator: GenerationRuleValidator | None = None,
        model_client: JSONModelClient | None = None,
        evidence_provider: EvidenceProvider | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or GenerationConfig.from_env()
        self.config.validate()
        self.validator = validator or GenerationRuleValidator()
        self.model_client = model_client
        self.sleep_fn = sleep_fn
        self.evidence_provider = evidence_provider or self._create_evidence_provider()
        self._api_schemas = {
            "stage1": load_structured_output_schema(STAGE1_SCHEMA),
            **{
                modification_type: load_structured_output_schema(path)
                for modification_type, path in STAGE2_SCHEMAS.items()
            },
        }

    def _create_evidence_provider(self) -> EvidenceProvider:
        if not self.config.knowledge_database:
            return RulesOnlyEvidenceProvider()
        try:
            return SQLiteEvidenceProvider(Path(self.config.knowledge_database))
        except (OSError, ValueError, RuntimeError) as exc:
            if self.config.knowledge_required:
                raise RuntimeError(f"required knowledge store is unavailable: {exc}") from exc
            return RulesOnlyEvidenceProvider(
                status="KNOWLEDGE_UNAVAILABLE", limitation=f"{type(exc).__name__}: {exc}"
            )

    def generate(self, raw_request: dict[str, Any]) -> dict[str, Any]:
        request_id = str(uuid.uuid4())
        try:
            context = self.validator.analyze_request(raw_request)
        except ContractError as exc:
            result = {
                "status": "INVALID_REQUEST",
                "request_id": request_id,
                "errors": [
                    {
                        "stage": "INPUT",
                        "code": exc.code,
                        "message": issue.message,
                        "path": issue.path,
                        "attempts": 0,
                    }
                    for issue in exc.issues
                ],
            }
            self._assert_output(result)
            return result

        request = context["normalized_request"]
        stage1_tasks, stage1_calls, stage1_failure = self._run_stage1(request, context)
        if stage1_failure:
            result = self._generation_result(
                request_id=request_id,
                request=request,
                context=context,
                candidates=[],
                failures=[stage1_failure],
                model_calls=stage1_calls,
                completed_types=0,
            )
            self._assert_output(result)
            return result

        if self.model_client is None:
            self.model_client = create_model_client(self.config)

        outcomes: dict[str, Stage2Outcome] = {}
        max_parallel = self.validator.registry["generation"]["max_parallel_stage2"]
        with ThreadPoolExecutor(max_workers=max_parallel) as executor:
            futures = {
                executor.submit(
                    self._run_stage2_task,
                    request,
                    context,
                    task["modification_type"],
                    task["candidate_quota"],
                ): task["modification_type"]
                for task in stage1_tasks
            }
            for future in as_completed(futures):
                modification_type = futures[future]
                try:
                    outcomes[modification_type] = future.result()
                except Exception as exc:  # Preserve other completed types on an unexpected task failure.
                    outcomes[modification_type] = Stage2Outcome(
                        modification_type=modification_type,
                        quota=next(
                            task["candidate_quota"]
                            for task in stage1_tasks
                            if task["modification_type"] == modification_type
                        ),
                        accepted=[],
                        attempts=0,
                        model_calls=0,
                        last_error_code="MODEL_API_FAILED",
                        last_error_message=f"unexpected Stage 2 error: {type(exc).__name__}: {exc}",
                    )

        candidates: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        completed_types = 0
        seen_operations: set[str] = set()
        for modification_type in self.validator.modification_types:
            outcome = outcomes.get(modification_type)
            if outcome is None:
                continue
            if len(outcome.accepted) == outcome.quota:
                completed_types += 1
            else:
                failures.append(
                    {
                        "stage": "STAGE2",
                        "code": outcome.last_error_code or "STAGE2_INCOMPLETE",
                        "message": outcome.last_error_message
                        or "retry budget exhausted before the type quota was met",
                        "modification_type": modification_type,
                        "missing_count": outcome.quota - len(outcome.accepted),
                        "attempts": outcome.attempts,
                    }
                )
            for instruction in outcome.accepted:
                operation = instruction["operation"]
                identity = canonical_json(operation)
                if identity in seen_operations:
                    continue
                seen_operations.add(identity)
                digest = hashlib.sha256(
                    f"{request['parent_sequence']}\n{identity}".encode("ascii")
                ).hexdigest()
                candidates.append(
                    {
                        "candidate_id": digest,
                        "operation": operation,
                        "display_sequence": render_display_sequence(
                            request["parent_sequence"], operation
                        ),
                        "modification_event": modification_event_from_operation(operation),
                        "selection_trace": instruction["selection_trace"],
                    }
                )

        model_calls = stage1_calls + sum(outcome.model_calls for outcome in outcomes.values())
        result = self._generation_result(
            request_id=request_id,
            request=request,
            context=context,
            candidates=candidates,
            failures=failures,
            model_calls=model_calls,
            completed_types=completed_types,
        )
        self._assert_output(result)
        return result

    def _run_stage1(
        self, request: dict[str, Any], context: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], int, dict[str, Any] | None]:
        if self.config.stage1_mode == "deterministic":
            response = deterministic_stage1_plan(context)
            validated = self.validator.validate_stage1(request, response)
            return validated["tasks"], 0, None

        if self.model_client is None:
            self.model_client = create_model_client(self.config)
        max_attempts = self.validator.registry["generation"]["max_retries_after_initial"] + 1
        feedback: list[dict[str, Any]] = []
        last_code = "STAGE1_FAILED"
        last_message = "Stage 1 did not return a valid task plan"
        for attempt in range(1, max_attempts + 1):
            try:
                model_result = self.model_client.complete_json(
                    system_prompt=STAGE1_SYSTEM_PROMPT,
                    user_prompt=build_stage1_prompt(context, feedback),
                    schema=self._api_schemas["stage1"],
                    schema_name="amp_stage1_plan",
                )
                validated = self.validator.validate_stage1(request, model_result.payload)
                return validated["tasks"], attempt, None
            except ModelCallError as exc:
                last_code, last_message = exc.code, str(exc)
                feedback = [{"code": exc.code, "message": str(exc)}]
                if not exc.transient and exc.code in {"MODEL_API_FAILED", "MODEL_REFUSAL"}:
                    break
            except ContractError as exc:
                last_code, last_message = exc.code, str(exc)
                feedback = [issue.as_dict() for issue in exc.issues]
            if attempt < max_attempts:
                self.sleep_fn(2 ** (attempt - 1))
        return [], attempt, {
            "stage": "STAGE1",
            "code": last_code if last_code in {"MODEL_API_FAILED", "MODEL_RESPONSE_INVALID", "MODEL_REFUSAL"} else "STAGE1_FAILED",
            "message": last_message,
            "attempts": attempt,
        }

    def _run_stage2_task(
        self,
        request: dict[str, Any],
        context: dict[str, Any],
        modification_type: str,
        quota: int,
    ) -> Stage2Outcome:
        accepted: list[dict[str, Any]] = []
        feedback: list[dict[str, Any]] = []
        max_attempts = self.validator.registry["generation"]["max_retries_after_initial"] + 1
        last_code: str | None = None
        last_message: str | None = None
        calls = 0
        for attempt in range(1, max_attempts + 1):
            missing = quota - len(accepted)
            if missing == 0:
                break
            query = {
                "parent_sequence": request["parent_sequence"],
                "modification_type": modification_type,
                "target_family": request["design_objective"]["target_family"],
                "target_species": None,
                "assay_context": None,
                "legal_space": context["applicable_modifications"][modification_type],
                "objectives": request["design_objective"]["objectives"],
                "exclude_evidence_ids": sorted({
                    evidence_id
                    for instruction in accepted
                    for evidence_id in instruction["supporting_evidence_ids"]
                }),
                "knowledge_version": None,
            }
            try:
                evidence_bundle = self.evidence_provider.build_bundle(query)
            except (OSError, ValueError, RuntimeError) as exc:
                if self.config.knowledge_required:
                    return Stage2Outcome(
                        modification_type=modification_type,
                        quota=quota,
                        accepted=accepted,
                        attempts=attempt - 1,
                        model_calls=calls,
                        last_error_code="KNOWLEDGE_STORE_INVALID",
                        last_error_message=f"required knowledge retrieval failed: {type(exc).__name__}: {exc}",
                    )
                evidence_bundle = RulesOnlyEvidenceProvider(
                    status="KNOWLEDGE_UNAVAILABLE",
                    limitation=f"{type(exc).__name__}: {exc}",
                ).build_bundle(query)
            try:
                calls += 1
                model_result = self.model_client.complete_json(
                    system_prompt=STAGE2_SYSTEM_PROMPT,
                    user_prompt=build_stage2_prompt(
                        parent_sequence=request["parent_sequence"],
                        modification_type=modification_type,
                        requested_count=missing,
                        legal_space=context["applicable_modifications"][modification_type],
                        design_objective=request["design_objective"],
                        accepted=accepted,
                        evidence_bundle=evidence_bundle,
                        feedback=feedback,
                    ),
                    schema=self._api_schemas[modification_type],
                    schema_name=f"amp_stage2_{modification_type.lower()}",
                )
                self.validator.schema_validator.assert_valid(
                    model_result.payload, STAGE2_SCHEMAS[modification_type]
                )
                filtered, evidence_rejected, current_metadata = validate_evidence_references(
                    model_result.payload, evidence_bundle, modification_type
                )
                if not filtered["instructions"]:
                    feedback = evidence_rejected
                    last_code = "EVIDENCE_REFERENCE_INVALID"
                    last_message = "all returned instructions used invalid evidence references"
                    if attempt < max_attempts:
                        self.sleep_fn(2 ** (attempt - 1))
                    continue
                validation = self.validator.validate_stage2(
                    request,
                    modification_type,
                    quota,
                    filtered,
                    existing_accepted=accepted,
                )
                accepted = merge_instruction_metadata(
                    validation["accepted_total"], accepted, current_metadata
                )
                feedback = [
                    *evidence_rejected,
                    *validation["rejected"],
                    *validation["diversity_issues"],
                ]
                if validation["diversity_issues"] and len(accepted) == quota:
                    accepted = self._make_diversity_room(modification_type, accepted)
                if len(accepted) == quota and not validation["diversity_issues"]:
                    return Stage2Outcome(
                        modification_type, quota, accepted, attempt, calls
                    )
                last_code = "RULE_VALIDATION_FAILED"
                last_message = "some instructions were invalid, duplicated, missing, or insufficiently diverse"
            except ModelCallError as exc:
                last_code, last_message = exc.code, str(exc)
                feedback = [{"code": exc.code, "message": str(exc)}]
                if not exc.transient and exc.code in {"MODEL_API_FAILED", "MODEL_REFUSAL"}:
                    break
            except ContractError as exc:
                last_code, last_message = exc.code, str(exc)
                feedback = [issue.as_dict() for issue in exc.issues]
            except (KeyError, TypeError, ValueError) as exc:
                last_code = "MODEL_RESPONSE_INVALID"
                last_message = f"invalid Stage 2 evidence response: {type(exc).__name__}: {exc}"
                feedback = [{"code": last_code, "message": last_message}]
            if attempt < max_attempts:
                self.sleep_fn(2 ** (attempt - 1))

        return Stage2Outcome(
            modification_type=modification_type,
            quota=quota,
            accepted=accepted,
            attempts=attempt,
            model_calls=calls,
            last_error_code=last_code,
            last_error_message=last_message,
        )

    @staticmethod
    def _make_diversity_room(
        modification_type: str, accepted: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        kept = list(accepted)
        if modification_type == "D_AMINO_ACID_SUBSTITUTION":
            lengths = {len(item["operation"]["positions"]) for item in kept}
            if len(lengths) == 1:
                kept.pop()
        elif modification_type == "LIPIDATION":
            kinds = {item["operation"]["attachment_site"]["kind"] for item in kept}
            if len(kinds) == 1:
                kept.pop()
        return kept

    def _generation_result(
        self,
        *,
        request_id: str,
        request: dict[str, Any],
        context: dict[str, Any],
        candidates: list[dict[str, Any]],
        failures: list[dict[str, Any]],
        model_calls: int,
        completed_types: int,
    ) -> dict[str, Any]:
        generated_count = len(candidates)
        target = context["target_candidate_count"]
        if generated_count == target and not failures:
            status = "SPACE_EXHAUSTED" if context["space_exhausted"] else "SUCCESS"
        elif generated_count:
            status = "PARTIAL_SUCCESS"
        else:
            status = "GENERATION_FAILED"
        applicable_count = len(context["applicable_modifications"])
        return {
            "status": status,
            "request_id": request_id,
            "parent_sequence": request["parent_sequence"],
            "design_objective": request["design_objective"],
            "schema_version": "1.4",
            "rule_version": context["rule_version"],
            "model": {
                "model_id": self.config.model,
                "api_mode": self.config.api_mode,
                "stage1_mode": self.config.stage1_mode,
                "transport": self.config.transport,
            },
            "summary": {
                "candidate_budget": request["candidate_budget"],
                "target_candidate_count": target,
                "generated_count": generated_count,
                "applicable_modification_count": applicable_count,
                "completed_modification_count": completed_types,
                "failed_modification_count": applicable_count - completed_types,
                "space_exhausted": context["space_exhausted"],
                "model_call_count": model_calls,
            },
            "candidates": candidates,
            "generation_failures": failures,
        }

    def _assert_output(self, result: dict[str, Any]) -> None:
        issues = self.validator.schema_validator.validate(result, OUTPUT_SCHEMA)
        if issues:
            raise ContractError("SCHEMA_VALIDATION_FAILED", issues)
