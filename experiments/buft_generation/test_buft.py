"""Regression coverage for the isolated multi-PEG catalog."""
import json
import os
from pathlib import Path
import subprocess
import sys

from experiments.buft_generation.assets import ROOT, build_assets


def test_default_and_buft_peg_catalogs(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    build_assets(assets)
    registry_path = Path("rules/modification_rules.v1.json")
    default = json.loads((ROOT / "generation" / registry_path).read_text(encoding="utf-8"))
    isolated = json.loads((assets / "generation" / registry_path).read_text(encoding="utf-8"))
    assert tuple(default["modifications"]) == tuple(isolated["modifications"])
    changed = {name for name in default["modifications"]
               if default["modifications"][name] != isolated["modifications"][name]}
    assert changed == {"LIPIDATION", "PEGYLATION"}

    for root in (None, assets):
        env = dict(os.environ)
        env.pop("AMP_GENERATION_ASSETS_ROOT", None)
        env.pop("AMP_SMILES_TEMPLATE_PATH", None)
        if root is not None:
            env["AMP_GENERATION_ASSETS_ROOT"] = str(root / "generation")
            env["AMP_SMILES_TEMPLATE_PATH"] = str(root / "structure_templates.json")
        code = """
import os

from experiments.extra11.run import make_initial_state
from generation.validator import GenerationRuleValidator, LocalSchemaValidator, OPERATION_SCHEMA
from single_agent.modification_space import compile_generation_constraints, enumerate_operations
from single_agent.planner import EditStrategy
from smiles.compiler import CandidateStructureCompiler

state = make_initial_state({
    "source_sequence": "AKAKAW",
    "target_family": "Enterobacteriaceae",
    "parent_amidated": True,
    "parent_acyl": None,
})
constraints = compile_generation_constraints(state, EditStrategy())
ops = [op for op in enumerate_operations(constraints) if op["type"] == "PEGYLATION"]
expected = ["MPEG6_ACETYL", "PEG5"] if "AMP_GENERATION_ASSETS_ROOT" in os.environ else ["MPEG6_ACETYL"]
assert [op["peg_id"] for op in ops] == expected
rule = GenerationRuleValidator()
assert rule._candidate_spaces(state.task.source_sequence, set())["PEGYLATION"]["unique_space_size"] == len(expected)
compiler = CandidateStructureCompiler()
parent = state.task.parent_chemical_context.to_dict()
keys = {compiler.compile_with_parent_context(state.task.source_sequence, [op], parent).structure_key for op in ops}
assert len(keys) == len(expected)
assert LocalSchemaValidator().validate({**ops[0], "peg_id": "UNKNOWN"}, OPERATION_SCHEMA)
"""
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=True)
