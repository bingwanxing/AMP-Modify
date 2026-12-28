"""Compile normalized AMP modification operations into RDKit structures."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import rdkit
from rdkit import Chem

from generation.combiner import (
    CombinationValidationError,
    candidate_id,
    normalize_operations,
    operation_sort_key,
)
from generation.validator import (
    ContractError,
    GenerationRuleValidator,
    LocalSchemaValidator,
    canonical_json,
)


ROOT = Path(__file__).resolve().parent
TEMPLATE_PATH = Path(os.environ.get("AMP_SMILES_TEMPLATE_PATH", ROOT / "templates" / "structure_templates.v1.json"))
OUTPUT_SCHEMA = ROOT / "schemas" / "compilation-response.schema.json"
COMPILATION_SCHEMA_VERSION = "2.0"


@dataclass(frozen=True)
class CompiledStructure:
    isomeric_smiles: str
    structure_key: str


class StructureCompilationError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _load_json_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


class CandidateStructureCompiler:
    """Apply normalized modification operations to a standard peptide."""

    def __init__(
        self,
        *,
        validator: GenerationRuleValidator | None = None,
        template_path: Path = TEMPLATE_PATH,
    ) -> None:
        self.validator = validator or GenerationRuleValidator()
        self.templates = _load_json_object(template_path)
        self._validate_templates()

    @property
    def metadata(self) -> dict[str, Any]:
        base = self.templates["base_peptide"]
        return {
            "template_version": self.templates["template_version"],
            "rdkit_version": rdkit.__version__,
            "representation": "CANONICAL_ISOMERIC_SMILES",
            "protonation_policy": base["protonation_policy"],
            "include_counterions": base["include_counterions"],
            "include_solvent": base["include_solvent"],
        }

    def compile_operation(
        self,
        parent_sequence: str,
        operation: dict[str, Any],
    ) -> CompiledStructure:
        return self.compile_operations(parent_sequence, [operation])

    def compile_parent(self, parent_sequence: str) -> CompiledStructure:
        """Build the unmodified parent with the same representation policy."""
        molecule = Chem.MolFromSequence(parent_sequence)
        if molecule is None:
            raise StructureCompilationError(
                "BASE_PEPTIDE_BUILD_FAILED",
                "RDKit MolFromSequence could not build the parent peptide",
            )
        return self._finalize_structure(molecule)

    @staticmethod
    def canonicalize_isomeric_smiles(value: Any) -> CompiledStructure:
        """Canonicalize one connected molecular graph under compiler policy."""
        if not isinstance(value, str) or not value.strip():
            raise StructureCompilationError(
                "MISSING_ISOMERIC_SMILES", "isomeric_smiles must be a non-empty string"
            )
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise StructureCompilationError(
                "INVALID_ISOMERIC_SMILES", "RDKit could not parse isomeric_smiles"
            )
        if len(Chem.GetMolFrags(molecule)) != 1:
            raise StructureCompilationError(
                "DISCONNECTED_STRUCTURE", "isomeric_smiles must contain one covalent graph"
            )
        return CandidateStructureCompiler._finalize_structure(molecule)

    def validate_parent_chemical_context(
        self,
        parent_sequence: str,
        context: Mapping[str, Any],
    ) -> tuple[CompiledStructure, list[dict[str, Any]] | None]:
        """Validate an exact parent graph and its optional reconstruction recipe."""
        declared = self.canonicalize_isomeric_smiles(context.get("isomeric_smiles"))
        raw_reconstruction = context.get("reconstruction_operations")
        if raw_reconstruction is None:
            return declared, None
        if not isinstance(raw_reconstruction, Sequence) or isinstance(
            raw_reconstruction, (str, bytes)
        ):
            raise StructureCompilationError(
                "INVALID_PARENT_RECONSTRUCTION",
                "reconstruction_operations must be an array or null",
            )
        operations = list(raw_reconstruction)
        if not all(isinstance(item, dict) for item in operations):
            raise StructureCompilationError(
                "INVALID_PARENT_RECONSTRUCTION",
                "reconstruction_operations must contain operation objects",
            )
        if operations:
            try:
                normalized = normalize_operations(
                    self.validator,
                    parent_sequence,
                    operations,
                    min_operations=1,
                    max_operations=max(len(operations), 1),
                )
            except CombinationValidationError as exc:
                raise StructureCompilationError(
                    "INVALID_PARENT_RECONSTRUCTION", str(exc)
                ) from exc
            reconstructed = self.compile_operations(
                parent_sequence,
                normalized,
                max_operations=max(len(normalized), 1),
            )
        else:
            normalized = []
            reconstructed = self.compile_parent(parent_sequence)
        if reconstructed.structure_key != declared.structure_key:
            raise StructureCompilationError(
                "PARENT_RECONSTRUCTION_MISMATCH",
                "reconstruction_operations do not reproduce the declared parent isomeric SMILES",
            )
        return declared, normalized

    def compile_with_parent_context(
        self,
        parent_sequence: str,
        operations: list[dict[str, Any]],
        context: Mapping[str, Any] | None,
    ) -> CompiledStructure:
        """Apply delta operations relative to an exact, optionally reconstructible parent."""
        if context is None:
            return self.compile_operations(parent_sequence, operations)
        _, inherited = self.validate_parent_chemical_context(parent_sequence, context)
        if inherited is None:
            raise StructureCompilationError(
                "PARENT_NOT_AUTOMATICALLY_EXTENDABLE",
                "the parent has no reconstruction_operations; supply the complete candidate structure",
            )
        try:
            normalized_delta = normalize_operations(
                self.validator,
                parent_sequence,
                operations,
                min_operations=1,
                max_operations=max(len(operations), 1),
            )
            # Repeating an inherited operation is not a new chemical edit.
            # Keep the existing semantics for transformations such as replacing
            # a terminal amide through head-to-tail cyclization.
            if any(operation in inherited for operation in normalized_delta):
                raise CombinationValidationError(
                    "INHERITED_OPERATION_REPEATED", "operation is already inherited by the parent"
                )
        except CombinationValidationError as exc:
            raise StructureCompilationError("INVALID_MODIFICATION_OPERATION", str(exc)) from exc
        if any(op["type"] == "CANONICAL_RESIDUE_SUBSTITUTION" for op in normalized_delta):
            changed = self.substituted_sequence(parent_sequence, normalized_delta)
            other = [op for op in normalized_delta if op["type"] != "CANONICAL_RESIDUE_SUBSTITUTION"]
            return self.compile_operations(changed, [*inherited, *other],
                                           max_operations=max(1, len(inherited) + len(other))) if inherited or other else self.compile_parent(changed)
        molecule = (
            self.build_operations(
                parent_sequence,
                inherited,
                max_operations=max(len(inherited), 1),
            )
            if inherited
            else Chem.MolFromSequence(parent_sequence)
        )
        if molecule is None:
            raise StructureCompilationError(
                "BASE_PEPTIDE_BUILD_FAILED",
                "RDKit MolFromSequence could not build the parent peptide",
            )
        molecule = self._apply_normalized_operations(
            molecule,
            parent_sequence,
            normalized_delta,
        )
        return self._finalize_structure(molecule)

    def compile_operations(
        self,
        parent_sequence: str,
        operations: list[dict[str, Any]],
        *,
        max_operations: int | None = None,
    ) -> CompiledStructure:
        molecule = self.build_operations(
            parent_sequence, operations, max_operations=max_operations
        )
        return self._finalize_structure(molecule)

    @staticmethod
    def _finalize_structure(molecule: Chem.Mol) -> CompiledStructure:
        smiles = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        round_trip = Chem.MolFromSmiles(smiles)
        if round_trip is None:
            raise StructureCompilationError(
                "SMILES_ROUND_TRIP_FAILED",
                "RDKit could not parse the generated isomeric SMILES",
            )
        round_trip_smiles = Chem.MolToSmiles(
            round_trip,
            canonical=True,
            isomericSmiles=True,
        )
        if round_trip_smiles != smiles:
            raise StructureCompilationError(
                "SMILES_ROUND_TRIP_MISMATCH",
                "canonical SMILES changed after an RDKit round trip",
            )
        return CompiledStructure(
            isomeric_smiles=smiles,
            structure_key=hashlib.sha256(smiles.encode("ascii")).hexdigest(),
        )

    def build_molecule(
        self,
        parent_sequence: str,
        operation: dict[str, Any],
    ) -> Chem.Mol:
        return self.build_operations(parent_sequence, [operation])

    def build_operations(
        self,
        parent_sequence: str,
        operations: list[dict[str, Any]],
        *,
        max_operations: int | None = None,
    ) -> Chem.Mol:
        try:
            normalized_operations = normalize_operations(
                self.validator,
                parent_sequence,
                operations,
                min_operations=1,
                max_operations=max_operations,
            )
        except CombinationValidationError as exc:
            code = (
                "INVALID_MODIFICATION_OPERATION"
                if len(operations) == 1
                else exc.code
            )
            raise StructureCompilationError(code, str(exc)) from exc
        parent_sequence = self.substituted_sequence(parent_sequence, normalized_operations)
        normalized_operations = [op for op in normalized_operations if op["type"] != "CANONICAL_RESIDUE_SUBSTITUTION"]
        molecule = Chem.MolFromSequence(parent_sequence)
        if molecule is None:
            raise StructureCompilationError(
                "BASE_PEPTIDE_BUILD_FAILED",
                "RDKit MolFromSequence could not build the parent peptide",
            )
        return self._apply_normalized_operations(
            molecule,
            parent_sequence,
            normalized_operations,
        )

    @staticmethod
    def substituted_sequence(parent_sequence, operations):
        residues = list(parent_sequence)
        for operation in operations:
            if operation["type"] == "CANONICAL_RESIDUE_SUBSTITUTION":
                residues[operation["position"] - 1] = operation["to_residue"]
        return "".join(residues)

    def _apply_normalized_operations(
        self,
        molecule: Chem.Mol,
        parent_sequence: str,
        operations: Sequence[dict[str, Any]],
    ) -> Chem.Mol:
        execution_operations = sorted(operations, key=self._execution_sort_key)
        for operation in execution_operations:
            atom_map = self._residue_atom_map(molecule, len(parent_sequence))
            editable = Chem.RWMol(molecule)
            try:
                self._apply_operation(
                    editable, atom_map, parent_sequence, operation
                )
                molecule = editable.GetMol()
                Chem.SanitizeMol(molecule)
                Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)
            except StructureCompilationError:
                raise
            except Exception as exc:
                raise StructureCompilationError(
                    "RDKIT_STRUCTURE_BUILD_FAILED",
                    f"{type(exc).__name__}: {exc}",
                ) from exc

        if len(Chem.GetMolFrags(molecule)) != 1:
            raise StructureCompilationError(
                "DISCONNECTED_STRUCTURE",
                "compiled candidate contains more than one covalent fragment",
            )
        return molecule

    def _apply_operation(
        self,
        editable: Chem.RWMol,
        atom_map: dict[tuple[int, str], int],
        parent_sequence: str,
        operation: dict[str, Any],
    ) -> None:
        modification_type = operation["type"]
        if modification_type == "C_TERMINAL_AMIDATION":
            self._c_terminal_amidation(editable, atom_map, len(parent_sequence))
        elif modification_type == "N_TERMINAL_ACETYLATION":
            self._add_acyl_group(editable, atom_map[(1, "N")], 2)
        elif modification_type == "D_AMINO_ACID_SUBSTITUTION":
            self._d_amino_acid_substitution(
                editable,
                atom_map,
                parent_sequence,
                operation["positions"],
            )
        elif modification_type == "LIPIDATION":
            self._lipidation(editable, atom_map, operation)
        elif modification_type == "DISULFIDE_BOND":
            first, second = operation["cysteine_positions"]
            editable.AddBond(
                atom_map[(first, "SG")],
                atom_map[(second, "SG")],
                Chem.BondType.SINGLE,
            )
        elif modification_type == "HEAD_TO_TAIL_CYCLIZATION":
            self._form_amide_bond(
                editable,
                atom_map[(1, "N")],
                atom_map[(len(parent_sequence), "C")],
            )
        elif modification_type == "LACTAM_BRIDGE":
            carboxyl_position = operation["carboxyl_position"]
            carboxyl_atom_name = (
                "CG" if parent_sequence[carboxyl_position - 1] == "D" else "CD"
            )
            self._form_amide_bond(
                editable,
                atom_map[(operation["amine_position"], "NZ")],
                atom_map[(carboxyl_position, carboxyl_atom_name)],
            )
        elif modification_type == "N_METHYLATION":
            self._add_methyl_group(
                editable,
                atom_map[(operation["position"], "N")],
            )
        elif modification_type in self.templates["noncanonical_residue_edits"]:
            self._noncanonical_residue_substitution(
                editable,
                atom_map,
                operation,
            )
        elif modification_type == "HYDROCARBON_STAPLE":
            self._hydrocarbon_staple(editable, atom_map, operation)
        elif modification_type == "NONCANONICAL_RESIDUE_SUBSTITUTION":
            self._backbone_residue_substitution(editable, atom_map, operation)
        elif modification_type == "PEGYLATION":
            self._attach_fragment(
                editable,
                atom_map[(1, "N")],
                self.templates["attachment_fragments"][operation["peg_id"]],
            )
        elif modification_type == "GLYCOSYLATION":
            self._attach_fragment(
                editable,
                atom_map[(1, "N")],
                self.templates["attachment_fragments"][operation["glycan_id"]],
            )
        elif modification_type == "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION":
            self._glutamate_sidechain_cyclization(
                editable,
                atom_map,
                len(parent_sequence),
                operation,
            )
        elif modification_type == "BRANCHED_LIPIDATION":
            self._attach_fragment(
                editable,
                atom_map[(1, "N")],
                self.templates["attachment_fragments"]["LYS_BIS_OCTANOYL"],
            )
        else:
            raise StructureCompilationError(
                "UNSUPPORTED_MODIFICATION_TYPE",
                f"unsupported modification type: {modification_type}",
            )

    def compile_document(
        self,
        document: dict[str, Any],
        *,
        input_path: Path,
    ) -> dict[str, Any]:
        raw_candidates = document.get("candidates")
        if not isinstance(raw_candidates, list):
            raise ValueError("input JSON must contain a candidates array")
        root_parent = document.get("parent_sequence")
        compiled_candidates: list[dict[str, Any]] = []
        first_candidate_by_structure: dict[str, str] = {}
        compiled_count = 0
        duplicate_count = 0

        for raw_candidate in raw_candidates:
            if not isinstance(raw_candidate, dict):
                raise ValueError("each candidate must be an object")
            candidate = copy.deepcopy(raw_candidate)
            parent_sequence = candidate.get("parent_sequence", root_parent)
            if not isinstance(parent_sequence, str):
                raise ValueError("candidate has no parent_sequence")
            candidate["parent_sequence"] = parent_sequence
            try:
                operations = self._normalize_candidate_identity(candidate)
                structure = self.compile_operations(parent_sequence, operations)
                candidate["structure_status"] = "SUCCESS"
                candidate["isomeric_smiles"] = structure.isomeric_smiles
                candidate["structure_key"] = structure.structure_key
                duplicate_of = first_candidate_by_structure.get(structure.structure_key)
                if duplicate_of is None:
                    first_candidate_by_structure[structure.structure_key] = candidate[
                        "candidate_id"
                    ]
                else:
                    candidate["structure_duplicate_of"] = duplicate_of
                    duplicate_count += 1
                compiled_count += 1
            except StructureCompilationError as exc:
                candidate["structure_status"] = "FAILED"
                candidate["compilation_error"] = {
                    "code": exc.code,
                    "message": str(exc),
                }
            except (KeyError, TypeError, ValueError) as exc:
                candidate["structure_status"] = "FAILED"
                candidate["compilation_error"] = {
                    "code": "INVALID_CANDIDATE_INPUT",
                    "message": f"{type(exc).__name__}: {exc}",
                }
            compiled_candidates.append(candidate)

        failed_count = len(compiled_candidates) - compiled_count
        if failed_count == 0:
            status = "SUCCESS"
        elif compiled_count:
            status = "PARTIAL_SUCCESS"
        else:
            status = "COMPILATION_FAILED"
        source = {
            "input_path": str(input_path.resolve()),
            "source_schema_version": str(document.get("schema_version", "")),
            "source_status": str(document.get("status", "")),
        }
        for field in ("batch_id", "request_id"):
            if isinstance(document.get(field), str):
                source[field] = document[field]
        result = {
            "schema_version": COMPILATION_SCHEMA_VERSION,
            "status": status,
            "compiler": self.metadata,
            "source": source,
            "summary": {
                "input_candidate_count": len(compiled_candidates),
                "compiled_count": compiled_count,
                "failed_count": failed_count,
                "unique_structure_count": len(first_candidate_by_structure),
                "structure_duplicate_count": duplicate_count,
            },
            "candidates": compiled_candidates,
        }
        LocalSchemaValidator().assert_valid(result, OUTPUT_SCHEMA)
        return result

    def compile_file(self, input_path: Path, output_path: Path) -> dict[str, Any]:
        result = self.compile_document(
            _load_json_object(input_path),
            input_path=input_path,
        )
        _write_json_atomic(output_path, result)
        return result

    def _normalize_candidate_identity(
        self, candidate: dict[str, Any]
    ) -> list[dict[str, Any]]:
        parent_sequence = candidate["parent_sequence"]
        if "operations" in candidate:
            raw_operations = candidate["operations"]
            if not isinstance(raw_operations, list):
                raise StructureCompilationError(
                    "INVALID_CANDIDATE_INPUT", "operations must be an array"
                )
            raw_sources = candidate.get("source_candidate_ids")
            try:
                normalized_in_input_order = [
                    self.validator.normalize_operation(parent_sequence, operation)
                    for operation in raw_operations
                ]
                normalized = normalize_operations(
                    self.validator,
                    parent_sequence,
                    raw_operations,
                    min_operations=2,
                )
            except (ContractError, CombinationValidationError) as exc:
                code = getattr(exc, "code", "INVALID_MODIFICATION_COMBINATION")
                raise StructureCompilationError(code, str(exc)) from exc
            if isinstance(raw_sources, list) and len(raw_sources) == len(raw_operations):
                operation_sources = list(zip(normalized_in_input_order, raw_sources))
                operation_sources.sort(
                    key=lambda item: operation_sort_key(self.validator, item[0])
                )
                candidate["source_candidate_ids"] = [
                    source_id for _, source_id in operation_sources
                ]
            candidate["operations"] = normalized
            identity_value: Any = normalized
        elif "operation" in candidate:
            try:
                operation = self.validator.normalize_operation(
                    parent_sequence, candidate["operation"]
                )
            except ContractError as exc:
                raise StructureCompilationError(
                    "INVALID_MODIFICATION_OPERATION", str(exc)
                ) from exc
            candidate["operation"] = operation
            normalized = [operation]
            identity_value = operation
        else:
            raise StructureCompilationError(
                "INVALID_CANDIDATE_INPUT",
                "candidate must contain operation or operations",
            )
        expected = candidate_id(parent_sequence, identity_value)
        if candidate.get("candidate_id") != expected:
            raise StructureCompilationError(
                "CANDIDATE_ID_MISMATCH",
                "candidate_id does not match parent_sequence and normalized operation",
            )
        return normalized

    @staticmethod
    def _execution_sort_key(operation: dict[str, Any]) -> tuple[int, str]:
        """Order graph edits independently from the canonical identity ordering."""
        priority = {
            "D_AMINO_ACID_SUBSTITUTION": 10,
            "ORNITHINE": 20,
            "D_ORNITHINE": 20,
            "DIAMINOBUTYRIC_ACID": 20,
            "D_DIAMINOBUTYRIC_ACID": 20,
            "DIAMINOPROPIONIC_ACID": 20,
            "NORLEUCINE": 20,
            "NONCANONICAL_RESIDUE_SUBSTITUTION": 20,
            "HYDROCARBON_STAPLE": 25,
            "N_METHYLATION": 30,
            "DISULFIDE_BOND": 40,
            "LACTAM_BRIDGE": 40,
            "HEAD_TO_TAIL_CYCLIZATION": 40,
            "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION": 40,
            "C_TERMINAL_AMIDATION": 50,
            "N_TERMINAL_ACETYLATION": 50,
            "LIPIDATION": 50,
            "PEGYLATION": 50,
            "GLYCOSYLATION": 50,
            "BRANCHED_LIPIDATION": 50,
        }
        return priority[operation["type"]], canonical_json(operation)

    @staticmethod
    def _residue_atom_map(molecule: Chem.Mol, sequence_length: int) -> dict[tuple[int, str], int]:
        atom_map: dict[tuple[int, str], int] = {}
        residue_numbers: set[int] = set()
        for atom in molecule.GetAtoms():
            info = atom.GetPDBResidueInfo()
            if info is None:
                continue
            residue_number = info.GetResidueNumber()
            atom_name = info.GetName().strip()
            key = (residue_number, atom_name)
            if key in atom_map:
                raise StructureCompilationError(
                    "AMBIGUOUS_RESIDUE_ATOM",
                    f"duplicate atom label at residue {residue_number}: {atom_name}",
                )
            atom_map[key] = atom.GetIdx()
            residue_numbers.add(residue_number)
        expected_numbers = set(range(1, sequence_length + 1))
        if residue_numbers != expected_numbers:
            raise StructureCompilationError(
                "RESIDUE_ANNOTATION_MISMATCH",
                "RDKit residue numbering does not match the parent sequence",
            )
        return atom_map

    def _c_terminal_amidation(
        self,
        editable: Chem.RWMol,
        atom_map: dict[tuple[int, str], int],
        sequence_length: int,
    ) -> None:
        atom_name = self.templates["atom_names"]["c_terminal_leaving_oxygen"]
        nitrogen = editable.GetAtomWithIdx(atom_map[(sequence_length, atom_name)])
        nitrogen.SetAtomicNum(7)
        nitrogen.SetFormalCharge(0)
        nitrogen.SetNumExplicitHs(0)
        nitrogen.SetNoImplicit(False)

    def _d_amino_acid_substitution(
        self,
        editable: Chem.RWMol,
        atom_map: dict[tuple[int, str], int],
        parent_sequence: str,
        positions: list[int],
    ) -> None:
        stereo_templates = self.templates["d_amino_acid_stereocenters"]
        for position in positions:
            residue = parent_sequence[position - 1]
            expected_atom_names = stereo_templates[residue]
            for atom_name in expected_atom_names:
                self._invert_tetrahedral_atom(
                    editable.GetAtomWithIdx(atom_map[(position, atom_name)]),
                    f"residue {residue}{position} atom {atom_name}",
                )

    @staticmethod
    def _invert_tetrahedral_atom(atom: Chem.Atom, label: str) -> None:
        tag = atom.GetChiralTag()
        if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
        else:
            raise StructureCompilationError(
                "STEREO_TEMPLATE_MISMATCH",
                f"{label} is not tetrahedral",
            )

    @staticmethod
    def _add_methyl_group(editable: Chem.RWMol, nitrogen_index: int) -> None:
        carbon_index = editable.AddAtom(Chem.Atom(6))
        editable.AddBond(nitrogen_index, carbon_index, Chem.BondType.SINGLE)

    def _noncanonical_residue_substitution(
        self,
        editable: Chem.RWMol,
        atom_map: dict[tuple[int, str], int],
        operation: dict[str, Any],
    ) -> None:
        template = self.templates["noncanonical_residue_edits"][operation["type"]]
        position = operation["position"]
        if "amine_atom" in template:
            amine = editable.GetAtomWithIdx(
                atom_map[(position, template["amine_atom"])]
            )
            amine.SetAtomicNum(7)
            amine.SetFormalCharge(0)
            amine.SetNumExplicitHs(0)
            amine.SetNoImplicit(False)
            removal_indices = sorted(
                (atom_map[(position, atom_name)] for atom_name in template["remove_atoms"]),
                reverse=True,
            )
            for atom_index in removal_indices:
                editable.RemoveAtom(atom_index)
        else:
            carbon = editable.GetAtomWithIdx(
                atom_map[(position, template["carbon_atom"])]
            )
            carbon.SetAtomicNum(6)
            carbon.SetFormalCharge(0)
            carbon.SetNumExplicitHs(0)
            carbon.SetNoImplicit(False)
        if template["invert_alpha_stereochemistry"]:
            self._invert_tetrahedral_atom(
                editable.GetAtomWithIdx(atom_map[(position, "CA")]),
                f"residue {position} alpha carbon",
            )

    def _hydrocarbon_staple(
        self,
        editable: Chem.RWMol,
        atom_map: dict[tuple[int, str], int],
        operation: dict[str, Any],
    ) -> None:
        template = self.templates["hydrocarbon_staples"][operation["staple_id"]]
        left, right = operation["positions"]
        endpoint_indices = [atom_map[(left, "CA")], atom_map[(right, "CA")]]
        removal_indices = sorted(
            {
                atom_index
                for (position, atom_name), atom_index in atom_map.items()
                if position in {left, right}
                and atom_name not in {"N", "CA", "C", "O", "OXT"}
            },
            reverse=True,
        )

        for endpoint in endpoint_indices:
            methyl = editable.AddAtom(Chem.Atom(6))
            editable.AddBond(endpoint, methyl, Chem.BondType.SINGLE)

        bridge: list[int] = []
        for _ in range(template["bridge_carbon_count"]):
            bridge.append(editable.AddAtom(Chem.Atom(6)))
        editable.AddBond(endpoint_indices[0], bridge[0], Chem.BondType.SINGLE)
        for index, (first, second) in enumerate(zip(bridge, bridge[1:]), start=1):
            bond_type = (
                Chem.BondType.DOUBLE
                if index == template["double_bond_after_carbon"]
                else Chem.BondType.SINGLE
            )
            editable.AddBond(first, second, bond_type)
        editable.AddBond(bridge[-1], endpoint_indices[1], Chem.BondType.SINGLE)
        for atom_index in removal_indices:
            editable.RemoveAtom(atom_index)

    def _backbone_residue_substitution(
        self,
        editable: Chem.RWMol,
        atom_map: dict[tuple[int, str], int],
        operation: dict[str, Any],
    ) -> None:
        template = self.templates["backbone_residue_templates"][operation["residue_id"]]
        position = operation["position"]
        nitrogen_index = atom_map[(position, "N")]
        carbonyl_index = atom_map[(position, "C")]
        previous = nitrogen_index
        for _ in range(template["backbone_methylene_count"]):
            carbon = editable.AddAtom(Chem.Atom(6))
            editable.AddBond(previous, carbon, Chem.BondType.SINGLE)
            previous = carbon
        editable.AddBond(previous, carbonyl_index, Chem.BondType.SINGLE)
        removal_indices = sorted(
            {
                atom_index
                for (residue_position, atom_name), atom_index in atom_map.items()
                if residue_position == position
                and atom_name not in {"N", "C", "O", "OXT"}
            },
            reverse=True,
        )
        for atom_index in removal_indices:
            editable.RemoveAtom(atom_index)

    def _glutamate_sidechain_cyclization(
        self,
        editable: Chem.RWMol,
        atom_map: dict[tuple[int, str], int],
        sequence_length: int,
        operation: dict[str, Any],
    ) -> None:
        n_terminus = atom_map[(1, "N")]
        terminal_carbonyl = atom_map[(sequence_length, "C")]
        leaving_group = self._single_bonded_terminal_hetero(
            editable,
            terminal_carbonyl,
        )
        editable.RemoveAtom(leaving_group)
        n_terminus = self._index_after_removal(n_terminus, leaving_group)
        terminal_carbonyl = self._index_after_removal(terminal_carbonyl, leaving_group)
        mapped = self._attach_fragment(
            editable,
            terminal_carbonyl,
            self.templates["cyclization_fragments"][operation["template_id"]],
        )
        self._form_amide_bond(editable, n_terminus, mapped[2])

    @staticmethod
    def _index_after_removal(index: int, removed: int) -> int:
        return index - 1 if removed < index else index

    @staticmethod
    def _attach_fragment(
        editable: Chem.RWMol,
        attachment_index: int,
        fragment_smiles: str,
    ) -> dict[int, int]:
        fragment = Chem.MolFromSmiles(fragment_smiles)
        if fragment is None:
            raise StructureCompilationError(
                "INVALID_STRUCTURE_TEMPLATE", "RDKit could not parse an attachment fragment"
            )
        dummies = [atom for atom in fragment.GetAtoms() if atom.GetAtomicNum() == 0]
        if len(dummies) != 1 or dummies[0].GetDegree() != 1:
            raise StructureCompilationError(
                "INVALID_STRUCTURE_TEMPLATE", "attachment fragment needs one degree-one dummy atom"
            )
        dummy_index = dummies[0].GetIdx()
        anchor_index = dummies[0].GetNeighbors()[0].GetIdx()
        copied_indices: dict[int, int] = {}
        mapped_atoms: dict[int, int] = {}
        for atom in fragment.GetAtoms():
            if atom.GetIdx() == dummy_index:
                continue
            copied = Chem.Atom(atom)
            atom_map_number = copied.GetAtomMapNum()
            copied.SetAtomMapNum(0)
            new_index = editable.AddAtom(copied)
            copied_indices[atom.GetIdx()] = new_index
            if atom_map_number:
                mapped_atoms[atom_map_number] = new_index
        stereo_bonds = []
        for bond in fragment.GetBonds():
            begin = bond.GetBeginAtomIdx()
            end = bond.GetEndAtomIdx()
            if dummy_index in {begin, end}:
                continue
            editable.AddBond(
                copied_indices[begin],
                copied_indices[end],
                bond.GetBondType(),
            )
            added = editable.GetBondBetweenAtoms(copied_indices[begin], copied_indices[end])
            added.SetBondDir(bond.GetBondDir())
            if bond.GetStereo() != Chem.BondStereo.STEREONONE:
                stereo_bonds.append((added, bond))
        for added, original in stereo_bonds:
            stereo_atoms = list(original.GetStereoAtoms())
            if len(stereo_atoms) == 2:
                added.SetStereoAtoms(*(copied_indices[index] for index in stereo_atoms))
            added.SetStereo(original.GetStereo())
        editable.AddBond(
            attachment_index,
            copied_indices[anchor_index],
            Chem.BondType.SINGLE,
        )
        return mapped_atoms

    def _lipidation(
        self,
        editable: Chem.RWMol,
        atom_map: dict[tuple[int, str], int],
        operation: dict[str, Any],
    ) -> None:
        site = operation["attachment_site"]
        if site["kind"] == "N_TERMINUS":
            nitrogen_index = atom_map[(1, "N")]
        else:
            nitrogen_index = atom_map[(site["position"], "NZ")]
        lipid_id = operation["lipid_id"]
        if lipid_id in self.templates.get("lipid_acyl_fragments", {}):
            self._attach_fragment(editable, nitrogen_index, self.templates["lipid_acyl_fragments"][lipid_id])
        else:
            carbon_count = self.templates["lipid_acyl_carbon_counts"][lipid_id]
            self._add_acyl_group(editable, nitrogen_index, carbon_count)

    @staticmethod
    def _add_acyl_group(
        editable: Chem.RWMol,
        nitrogen_index: int,
        carbon_count: int,
    ) -> None:
        carbonyl_index = editable.AddAtom(Chem.Atom(6))
        oxygen_index = editable.AddAtom(Chem.Atom(8))
        editable.AddBond(nitrogen_index, carbonyl_index, Chem.BondType.SINGLE)
        editable.AddBond(carbonyl_index, oxygen_index, Chem.BondType.DOUBLE)
        previous_index = carbonyl_index
        for _ in range(carbon_count - 1):
            carbon_index = editable.AddAtom(Chem.Atom(6))
            editable.AddBond(previous_index, carbon_index, Chem.BondType.SINGLE)
            previous_index = carbon_index

    def _form_amide_bond(
        self,
        editable: Chem.RWMol,
        nitrogen_index: int,
        carbonyl_index: int,
    ) -> None:
        leaving_oxygen_index = self._single_bonded_terminal_oxygen(
            editable,
            carbonyl_index,
        )
        editable.AddBond(nitrogen_index, carbonyl_index, Chem.BondType.SINGLE)
        editable.RemoveAtom(leaving_oxygen_index)

    @staticmethod
    def _single_bonded_terminal_oxygen(
        editable: Chem.RWMol,
        carbonyl_index: int,
    ) -> int:
        carbonyl = editable.GetAtomWithIdx(carbonyl_index)
        candidates: list[int] = []
        for bond in carbonyl.GetBonds():
            other = bond.GetOtherAtom(carbonyl)
            if (
                other.GetAtomicNum() == 8
                and other.GetDegree() == 1
                and bond.GetBondType() == Chem.BondType.SINGLE
            ):
                candidates.append(other.GetIdx())
        if len(candidates) != 1:
            raise StructureCompilationError(
                "CARBOXYL_LEAVING_GROUP_MISMATCH",
                f"expected one terminal single-bonded oxygen, found {len(candidates)}",
            )
        return candidates[0]

    @staticmethod
    def _single_bonded_terminal_hetero(
        editable: Chem.RWMol,
        carbonyl_index: int,
    ) -> int:
        carbonyl = editable.GetAtomWithIdx(carbonyl_index)
        candidates = [
            bond.GetOtherAtom(carbonyl).GetIdx()
            for bond in carbonyl.GetBonds()
            if bond.GetOtherAtom(carbonyl).GetAtomicNum() in {7, 8}
            and bond.GetOtherAtom(carbonyl).GetDegree() == 1
            and bond.GetBondType() == Chem.BondType.SINGLE
        ]
        if len(candidates) != 1:
            raise StructureCompilationError(
                "C_TERMINAL_GROUP_MISMATCH",
                f"expected one terminal amide/oxygen leaving group, found {len(candidates)}",
            )
        return candidates[0]

    def _validate_templates(self) -> None:
        if self.templates.get("registry_name") != "amp_structure_templates":
            raise ValueError("invalid structure template registry name")
        if self.templates.get("template_version") != "1.2.0":
            raise ValueError("unsupported structure template version")
        base = self.templates.get("base_peptide", {})
        expected_base = {
            "builder": "RDKIT_MOL_FROM_SEQUENCE",
            "protonation_policy": "RDKIT_NEUTRAL_PEPTIDE",
            "include_counterions": False,
            "include_solvent": False,
        }
        if base != expected_base:
            raise ValueError("unexpected base peptide structure policy")
        allowed_residues = set(self.validator.registry["sequence"]["allowed_residues"])
        stereo_residues = set(self.templates.get("d_amino_acid_stereocenters", {}))
        if stereo_residues != allowed_residues - {"G"}:
            raise ValueError("D-amino-acid stereo templates must cover every non-Gly residue")
        expected_lipids = self.validator.registry["modifications"]["LIPIDATION"][
            "lipid_ids"
        ]
        lipid_counts = self.templates.get("lipid_acyl_carbon_counts", {})
        lipid_fragments = self.templates.get("lipid_acyl_fragments", {})
        if list(lipid_counts) + list(lipid_fragments) != expected_lipids:
            raise ValueError("lipid structure templates and rule registry differ")
        for lipid_id, carbon_count in lipid_counts.items():
            suffix = int(lipid_id.rsplit("C", 1)[1])
            if carbon_count != suffix:
                raise ValueError(f"lipid carbon count mismatch: {lipid_id}")
        for lipid_id, smiles in lipid_fragments.items():
            fragment = Chem.MolFromSmiles(smiles)
            if fragment is None or len([atom for atom in fragment.GetAtoms() if atom.GetAtomicNum() == 0]) != 1:
                raise ValueError(f"invalid explicit lipid acyl fragment: {lipid_id}")
            dummy = next(atom for atom in fragment.GetAtoms() if atom.GetAtomicNum() == 0)
            if dummy.GetDegree() != 1 or dummy.GetNeighbors()[0].GetSymbol() != "C":
                raise ValueError(f"lipid fragment must attach at carbonyl carbon: {lipid_id}")
            carbonyl = dummy.GetNeighbors()[0]
            if not any(bond.GetBondType() == Chem.BondType.DOUBLE and bond.GetOtherAtom(carbonyl).GetSymbol() == "O" for bond in carbonyl.GetBonds()):
                raise ValueError(f"lipid fragment lacks a carbonyl: {lipid_id}")
        expected_edits = {
            "ORNITHINE",
            "D_ORNITHINE",
            "DIAMINOBUTYRIC_ACID",
            "D_DIAMINOBUTYRIC_ACID",
            "DIAMINOPROPIONIC_ACID",
            "NORLEUCINE",
        }
        edits = self.templates.get("noncanonical_residue_edits", {})
        if set(edits) != expected_edits:
            raise ValueError("noncanonical residue structure templates are incomplete")
        for modification_type, template in edits.items():
            rule = self.validator.registry["modifications"][modification_type]
            if template["source_residue"] != rule["source_residue"]:
                raise ValueError(
                    f"source residue mismatch for {modification_type}"
                )
            if template["invert_alpha_stereochemistry"] != (
                rule["product_stereochemistry"] == "D"
            ):
                raise ValueError(
                    f"stereochemistry mismatch for {modification_type}"
                )
        expected_staples = self.validator.registry["modifications"][
            "HYDROCARBON_STAPLE"
        ]["staple_ids"]
        if list(self.templates.get("hydrocarbon_staples", {})) != expected_staples:
            raise ValueError("hydrocarbon staple templates and rule registry differ")
        expected_residues = self.validator.registry["modifications"][
            "NONCANONICAL_RESIDUE_SUBSTITUTION"
        ]["residue_ids"]
        if list(self.templates.get("backbone_residue_templates", {})) != expected_residues:
            raise ValueError("backbone residue templates and rule registry differ")
        fragments = self.templates.get("attachment_fragments", {})
        expected_fragments = {
            *self.validator.registry["modifications"]["PEGYLATION"]["peg_ids"],
            self.validator.registry["modifications"]["GLYCOSYLATION"]["glycan_ids"][0],
            "LYS_BIS_OCTANOYL",
        }
        if set(fragments) != expected_fragments:
            raise ValueError("attachment fragment templates are incomplete")
        expected_cycles = self.validator.registry["modifications"][
            "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION"
        ]["template_ids"]
        if list(self.templates.get("cyclization_fragments", {})) != expected_cycles:
            raise ValueError("cyclization templates and rule registry differ")
        for fragment in [*fragments.values(), *self.templates["cyclization_fragments"].values()]:
            if Chem.MolFromSmiles(fragment) is None:
                raise ValueError("invalid fixed structure fragment template")
