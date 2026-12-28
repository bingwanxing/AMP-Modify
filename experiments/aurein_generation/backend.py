"""Aurein holdout inference from frozen weights and label-free feature caches.

The cache contains embeddings/features, never MIC, gold direction or pair scores.
Novel structures use the same local encoders with singleton SMILES batches.
"""
from dataclasses import replace
import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from filtering.features import build_event_features
from single_agent.tools.jiayifilter import (
    JiayiFilterConfig, _Entity, _encode_entities, _predict_checkpoint,
    _reduce_predictions,
)
from smiles.compiler import CandidateStructureCompiler

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path('/workspace/jiayi/projects/amp_modification/amp_filter/model_ready/repaired_v10')
FEATURE_TABLES = ('entity_modeling_table', 'modification_event_features',
                  'esm2_t33_650M_sequence_embeddings', 'peptideclm2_mlm_large_smiles_embeddings')


def prepare_cache(output):
    """Freeze only model inputs; no MIC, pair, direction or prediction columns."""
    target = output / 'features'
    if (target / 'manifest.json').exists():
        return
    target.mkdir(parents=True, exist_ok=True)
    entity = pd.read_parquet(DATA_ROOT / 'entity_modeling_table.parquet')
    entity = entity[['peptide_id', 'display_sequence', 'parent_sequence', 'representative_isomeric_smiles']]
    entity.to_parquet(target / 'entities.parquet', index=False)
    event = pd.read_parquet(DATA_ROOT / 'modification_event_features.parquet')
    # Retain only columns actually consumed by the frozen graph.
    import torch
    artifact = torch.load(ROOT / 'extra_data/aurein/checkpoints/Ours_v8/seed20260729/checkpoints/fold0_seed20260729.pt', map_location='cpu', weights_only=False)
    metadata = artifact['input_metadata']['event_metadata']
    event = event[['peptide_id', *metadata['numeric_columns'], *metadata['categorical_columns']]]
    event.to_parquet(target / 'events.parquet', index=False)
    for name, dest in [(FEATURE_TABLES[2], 'sequence'), (FEATURE_TABLES[3], 'smiles')]:
        pd.read_parquet(DATA_ROOT / f'{name}.parquet').to_parquet(target / f'{dest}.parquet', index=False)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in target.glob('*.parquet')}
    (target / 'manifest.json').write_text(json.dumps({'files': files, 'contents': 'label-free entity strings, event features and frozen embeddings; no MIC or pair scores'}, indent=2)+'\n')


class AureinBackend:
    def __init__(self, output, device='cuda:0'):
        self.output = Path(output)
        self.device = device
        self.config = replace(JiayiFilterConfig.from_environment(),
                              repository_root=ROOT / 'extra_data/aurein',
                              device=device, smiles_batch_size=1)
        self.loaded = False
        self.compiler = CandidateStructureCompiler()

    def _load(self):
        if self.loaded:
            return
        directory = self.output / 'features'
        manifest = json.loads((directory / 'manifest.json').read_text())
        for name, expected in manifest['files'].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Changed frozen feature cache: {name}')
        self.entities = pd.read_parquet(directory / 'entities.parquet').set_index('peptide_id')
        self.events = pd.read_parquet(directory / 'events.parquet').set_index('peptide_id')
        self.seq = pd.read_parquet(directory / 'sequence.parquet').set_index('peptide_id')
        self.smi = pd.read_parquet(directory / 'smiles.parquet').set_index('peptide_id')
        self.sequence_ids = {}
        self.smiles_ids = {}
        self.event_ids = {}
        # Preserve the dedicated case entity records used by the holdout probe.
        # Older aliases of the same molecule have different event annotations;
        # selecting the first SMILES alias silently changes model inputs.
        preferred = self.entities.index[(self.entities.index >= 900000000) & (self.entities.index <= 900000012)]
        order = [*preferred, *(pid for pid in self.entities.index if pid not in set(preferred))]
        for pid, row in self.entities.loc[order].iterrows():
            self.sequence_ids.setdefault((str(row.display_sequence), str(row.parent_sequence)), pid)
            if isinstance(row.representative_isomeric_smiles, str) and row.representative_isomeric_smiles:
                self.smiles_ids.setdefault(row.representative_isomeric_smiles, pid)
                self.event_ids.setdefault((str(row.display_sequence), str(row.parent_sequence), row.representative_isomeric_smiles), pid)
        self.loaded = True

    def _event(self, parent, operations):
        # Training entities record ordinary canonical substitutions in their
        # sequence/structure, not as an extra chemical modification event.
        chemical = [op for op in operations if op['type'] != 'CANONICAL_RESIDUE_SUBSTITUTION']
        if chemical == [{'type': 'C_TERMINAL_AMIDATION'}]:
            return self.events.loc[900000000].to_dict()
        row = build_event_features(parent, chemical)
        row['event_scope'] = 'modified' if chemical else 'unmodified'
        row['dominant_macro_category'] = row['dominant_macro_category'].lower()
        # Terminal events were unpositioned numerically in the training export.
        row['event_unpositioned_count'] += row['event_terminal_count']
        if row['event_positioned_count'] == 0:
            row['event_position_scope'] = 'unpositioned' if chemical else 'none'
        return row

    def _inputs(self, state, candidates):
        self._load()
        parent = state.task.source_sequence
        inherited = list(state.task.parent_chemical_context.reconstruction_operations)
        descriptions = [(None, parent, inherited)] + [(c.id, c.sequence, [*inherited, *c.operations]) for c in candidates]
        rows = []
        pending = []
        cache_directory = self.output / 'online-embeddings'
        cache_directory.mkdir(exist_ok=True)
        cache_paths = {}

        seq_values, smi_values = [None]*len(descriptions), [None]*len(descriptions)
        for index, (cid, sequence, operations) in enumerate(descriptions):
            # Reconstruct with the original parent so substitution positions and
            # inherited C-amidation retain their exact semantics.
            compiled = (self.compiler.canonicalize_isomeric_smiles(state.task.parent_chemical_context.isomeric_smiles)
                        if cid is None else self.compiler.compile_with_parent_context(
                            parent, operations[len(inherited):], state.task.parent_chemical_context.to_dict()))
            smiles = compiled.isomeric_smiles
            pid = self.event_ids.get((sequence, parent, smiles))
            event = self.events.loc[pid].to_dict() if pid in self.events.index else self._event(parent, operations)
            rows.append(event)
            sid = pid if pid in self.seq.index else self.sequence_ids.get((sequence, parent))
            mid = pid if pid in self.smi.index else self.smiles_ids.get(smiles)
            if sid in self.seq.index:
                seq_values[index] = self.seq.loc[sid].to_numpy(np.float32)
            if mid in self.smi.index:
                smi_values[index] = self.smi.loc[mid].to_numpy(np.float32)
            if seq_values[index] is None or smi_values[index] is None:
                cache_key = hashlib.sha256(json.dumps([sequence, parent, smiles], separators=(',', ':')).encode()).hexdigest()
                cache_path = cache_directory / f'{cache_key}.npz'
                cache_paths[index] = cache_path
                if cache_path.exists():
                    with np.load(cache_path, allow_pickle=False) as saved:
                        if seq_values[index] is None:
                            seq_values[index] = saved['sequence']
                        if smi_values[index] is None:
                            smi_values[index] = saved['smiles']
                else:
                    pending.append((index, _Entity(cid, sequence, parent, smiles, event)))
        if pending:
            # Fixed singleton batches remove dependence on other proposed graphs.
            seq_new, smi_new = _encode_entities([item for _, item in pending], self.config)
            for offset, (index, _) in enumerate(pending):
                if seq_values[index] is None:
                    seq_values[index] = seq_new[offset]
                if smi_values[index] is None:
                    smi_values[index] = smi_new[offset]
                with tempfile.NamedTemporaryFile(dir=cache_directory, suffix='.npz', delete=False) as temporary:
                    np.savez(temporary, sequence=seq_values[index], smiles=smi_values[index])
                    temporary_path = temporary.name
                os.replace(temporary_path, cache_paths[index])
        return np.stack(seq_values), np.stack(smi_values), rows

    def evaluate(self, state, candidates):
        if not candidates:
            return []
        locks = self.output / '.evaluator-locks'
        locks.mkdir(exist_ok=True)
        with (locks / f'{self.device.replace(":", "-")}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.config.validate()
            sequence, smiles, events = self._inputs(state, candidates)
            predictions = [_predict_checkpoint(path, sequence, smiles, events,
                           [0]*len(candidates), list(range(1, len(candidates)+1)),
                           0, self.config) for path in self.config.checkpoint_paths]
            results = _reduce_predictions(state, candidates, predictions)
            for result in results:
                result['screening_method'] = 'AUREIN_STAR_HOLDOUT_5FOLD_SEED20260729'
                result['model_profile']['feature_protocol'] = 'frozen_label_free_cache_or_singleton_online_v1'
            return results
