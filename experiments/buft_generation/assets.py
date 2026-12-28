"""Build the isolated BUFT chemistry assets from the default 20-type catalog."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
LIPID_ID = "TWO_ETHYLHEXANOYL_C8"
PEG_ID = "PEG5"


def build_assets(destination: Path) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        assets = Path(temporary) / "assets"
        generation = assets / "generation"
        for directory in ("rules", "schemas"):
            shutil.copytree(ROOT / "generation" / directory, generation / directory)
        templates_path = assets / "structure_templates.json"
        shutil.copyfile(ROOT / "smiles/templates/structure_templates.v1.json", templates_path)

        registry_path = generation / "rules/modification_rules.v1.json"
        schema_path = generation / "schemas/operation.schema.json"
        stage2_path = generation / "schemas/stage2/pegylation.response.schema.json"
        registry, schema, stage2, templates = (
            json.loads(path.read_text(encoding="utf-8"))
            for path in (registry_path, schema_path, stage2_path, templates_path)
        )

        registry["modifications"]["LIPIDATION"]["lipid_ids"].append(LIPID_ID)
        schema["$defs"]["lipidId"]["enum"].append(LIPID_ID)
        templates.setdefault("lipid_acyl_fragments", {})[LIPID_ID] = "[*:1]C(=O)C(CC)CCCC"

        peg_rule = registry["modifications"]["PEGYLATION"]
        peg_rule["peg_ids"].append(PEG_ID)
        peg_rule["candidate_cap"] = len(peg_rule["peg_ids"])
        peg_rule["deterministic"] = False
        schema["$defs"]["pegylation"]["properties"]["peg_id"] = {"enum": peg_rule["peg_ids"]}
        stage2["properties"]["instructions"]["maxItems"] = peg_rule["candidate_cap"]
        templates["attachment_fragments"][PEG_ID] = "[*:1]C(=O)CCCCOCCOCCOCCOCCOC"

        for path, value in zip(
            (registry_path, schema_path, stage2_path, templates_path),
            (registry, schema, stage2, templates),
        ):
            # Order is significant for registry consistency checks.
            path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        assets.rename(destination)


if __name__ == "__main__":
    build_assets(Path(sys.argv[1]))
