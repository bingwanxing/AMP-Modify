"""CLI for building, validating, querying, and evaluating matched-pair knowledge."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from generation.validator import LocalSchemaValidator
from knowledge.builder import CARD_SCHEMA, build_knowledge_base
from knowledge.evaluation import DEFAULT_ROLES, evaluate_retrieval
from knowledge.retrieval import BUNDLE_SCHEMA, MatchedPairRetriever
from knowledge.store import KnowledgeStore


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCES = [
    ROOT / "amp_modification_train_v6.xlsx",
    ROOT / "amp_modification_validation_v6.xlsx",
    ROOT / "amp_modification_test_v6.xlsx",
]
DEFAULT_ARTIFACT = ROOT / "artifacts" / "knowledge" / "v1.0.0"


def _write_json(value: Any, output: Path | None = None) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if output is None:
        print(text, end="")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")


def validate_artifact(database: Path, manifest: Path | None = None) -> dict[str, Any]:
    store = KnowledgeStore(database, manifest)
    counts = store.manifest.get("counts", {})
    pair_auxiliary = counts.get("pair_auxiliary", {})
    supplement_mapping = counts.get("supplement_pair_mapping", {})
    supplement = counts.get("supplement", {})
    expected = {
        "pair_auxiliary_total": (pair_auxiliary.get("total"), 980),
        "pair_auxiliary_dbaasp": (pair_auxiliary.get("by_source", {}).get("dbaasp"), 562),
        "pair_auxiliary_supplement": (
            pair_auxiliary.get("by_source", {}).get("supplement_literature"), 418
        ),
        "supplement_pair_total": (sum(supplement_mapping.values()), 103),
        "supplement_normalized": (supplement_mapping.get("NORMALIZED"), 10),
        "supplement_normalized_with_limitations": (
            supplement_mapping.get("NORMALIZED_WITH_LIMITATIONS"), 9
        ),
        "supplement_quarantined": (supplement_mapping.get("QUARANTINED"), 15),
        "supplement_excluded": (supplement_mapping.get("EXCLUDED"), 69),
        "supplement_metric_total": (supplement.get("metrics"), 450),
        "supplement_mic_total": (supplement.get("endpoint_mic"), 418),
    }
    mismatches = {
        key: {"actual": actual, "expected": wanted}
        for key, (actual, wanted) in expected.items()
        if actual != wanted
    }
    schema_validator = LocalSchemaValidator()
    card_count = 0
    with store.connect() as connection:
        card_rows = connection.execute(
            """
            SELECT evidence_id, modification_type, card_json
            FROM evidence_cards
            WHERE runtime_eligible = 1
            ORDER BY evidence_id
            """
        ).fetchall()
    for row in card_rows:
        card_count += 1
        card = json.loads(row["card_json"])
        schema_issues = schema_validator.validate(card, CARD_SCHEMA)
        if schema_issues:
            mismatches[f"card_schema_{row['evidence_id']}"] = {
                "actual": [issue.as_dict() for issue in schema_issues],
                "expected": "valid evidence-card.schema.json",
            }
        if card.get("modification_type") != row["modification_type"]:
            mismatches[f"card_type_{row['evidence_id']}"] = {
                "actual": card.get("modification_type"), "expected": row["modification_type"]
            }
    manifest_card_count = counts.get("runtime", {}).get("evidence_card_count")
    if card_count != manifest_card_count:
        mismatches["runtime_card_count"] = {
            "actual": card_count, "expected": manifest_card_count
        }
    sample_type = next(
        (item for item in ("LIPIDATION", "D_AMINO_ACID_SUBSTITUTION", "C_TERMINAL_AMIDATION") if store.cards(item)),
        None,
    )
    deterministic_bundle = True
    if sample_type:
        card = store.cards(sample_type)[0]
        query = {
            "parent_sequence": card["parent_sequence"],
            "modification_type": sample_type,
            "target_family": card["target_family"],
            "target_species": None,
            "assay_context": None,
            "legal_space": {},
            "objectives": [],
            "exclude_evidence_ids": [],
            "knowledge_version": store.knowledge_version,
        }
        retriever = MatchedPairRetriever(store)
        first = retriever.build_bundle(query)
        second = retriever.build_bundle(query)
        deterministic_bundle = first == second
        schema_validator.assert_valid(first, BUNDLE_SCHEMA)
    if not deterministic_bundle:
        mismatches["bundle_determinism"] = {"actual": False, "expected": True}
    return {
        "valid": not mismatches,
        "knowledge_version": store.knowledge_version,
        "runtime_card_count": card_count,
        "checks": expected,
        "mismatches": mismatches,
        "deterministic_bundle": deterministic_bundle,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build")
    build.add_argument("--train", type=Path, default=DEFAULT_SOURCES[0])
    build.add_argument("--validation", type=Path, default=DEFAULT_SOURCES[1])
    build.add_argument("--test", type=Path, default=DEFAULT_SOURCES[2])
    build.add_argument("--output-dir", type=Path, default=DEFAULT_ARTIFACT)
    build.add_argument("--knowledge-version", default="1.0.0")
    build.add_argument("--allow-unfrozen-snapshot", action="store_true")
    validate = subparsers.add_parser("validate")
    validate.add_argument("--database", type=Path, default=DEFAULT_ARTIFACT / "amp_matched_pairs.sqlite")
    validate.add_argument("--manifest", type=Path, default=None)
    query = subparsers.add_parser("query")
    query.add_argument("query", type=Path)
    query.add_argument("--database", type=Path, default=DEFAULT_ARTIFACT / "amp_matched_pairs.sqlite")
    query.add_argument("--manifest", type=Path, default=None)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--database", type=Path, default=DEFAULT_ARTIFACT / "amp_matched_pairs.sqlite")
    evaluate.add_argument("--manifest", type=Path, default=None)
    evaluate.add_argument("--roles", nargs="+", default=list(DEFAULT_ROLES))
    evaluate.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "build":
            result = build_knowledge_base(
                [args.train, args.validation, args.test], args.output_dir,
                knowledge_version=args.knowledge_version,
                strict_snapshot=not args.allow_unfrozen_snapshot,
            )
            _write_json(
                {
                    "valid": True,
                    "database": str(result.database_path),
                    "manifest": str(result.manifest_path),
                    "coverage_report": str(result.coverage_report_path),
                    "leakage_report": str(result.leakage_report_path),
                    "build_report": str(result.build_report_path),
                    "counts": result.manifest["counts"],
                }
            )
            return 0
        if args.command == "validate":
            result = validate_artifact(args.database, args.manifest)
            _write_json(result)
            return 0 if result["valid"] else 1
        store = KnowledgeStore(args.database, args.manifest)
        if args.command == "query":
            query_value = json.loads(args.query.read_text(encoding="utf-8"))
            _write_json(MatchedPairRetriever(store).build_bundle(query_value))
            return 0
        result = evaluate_retrieval(store, roles=args.roles)
        _write_json(result, args.output)
        if args.output:
            _write_json({"valid": True, "output": str(args.output), "overall": result["overall"]})
        return 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        _write_json({"valid": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
