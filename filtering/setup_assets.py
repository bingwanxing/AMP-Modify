"""Install frozen screening checkpoints and pretrained encoder assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from filtering.config import (
    C_MLP_CHECKPOINT,
    ESM_REPOSITORY,
    ESM_REVISION,
    ENCODER_WEIGHT_SHA256,
    M2_CHECKPOINTS,
    PEPTIDECLM_REPOSITORY,
    PEPTIDECLM_REVISION,
    REFERENCE_COMMIT,
    REFERENCE_REPOSITORY,
    V8_CHECKPOINT,
    ScreeningPaths,
)


GIT_LFS_VERSION = "3.7.1"
GIT_LFS_LINUX_AMD64_SHA256 = (
    "1c0b6ee5200ca708c5cebebb18fdeb0e1c98f1af5c1a9cba205a4c0ab5a5ec08"
)
CHECKPOINT_SOURCES = {
    "m2_seed_20260729.pt": "checkpoints/M2_rev_ens/seed_20260729/checkpoints/final_refit_default_seed20260729_epoch37.pt",
    "m2_seed_20260730.pt": "checkpoints/M2_rev_ens/seed_20260730/checkpoints/final_refit_default_seed20260730_epoch39.pt",
    "m2_seed_20260731.pt": "checkpoints/M2_rev_ens/seed_20260731/checkpoints/final_refit_default_seed20260731_epoch34.pt",
    "m2_seed_20260733.pt": "checkpoints/M2_rev_ens/seed_20260733/checkpoints/final_refit_default_seed20260733_epoch36.pt",
    "m2_seed_20260802.pt": "checkpoints/M2_rev_ens/seed_20260802/checkpoints/final_refit_default_seed20260802_epoch38.pt",
    C_MLP_CHECKPOINT: "checkpoints/C_MLP/checkpoints/final_refit_default_seed20260729_epoch36.pt",
    V8_CHECKPOINT: "checkpoints/Ours_v8/checkpoints/final_refit_default_seed20260729_epoch36.pt",
}


def _run(command: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    subprocess.run(command, cwd=cwd, env=env, check=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_lfs(cache: Path) -> Path:
    installed = shutil.which("git-lfs")
    if installed:
        return Path(installed)
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "amd64"}:
        raise RuntimeError("git-lfs is required on non-Linux-x86_64 hosts")
    binary = cache / "bin" / "git-lfs"
    if binary.is_file():
        return binary
    downloads = cache / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    archive = downloads / f"git-lfs-linux-amd64-v{GIT_LFS_VERSION}.tar.gz"
    if not archive.is_file():
        url = (
            "https://github.com/git-lfs/git-lfs/releases/download/"
            f"v{GIT_LFS_VERSION}/git-lfs-linux-amd64-v{GIT_LFS_VERSION}.tar.gz"
        )
        urllib.request.urlretrieve(url, archive)
    if _sha256(archive) != GIT_LFS_LINUX_AMD64_SHA256:
        raise RuntimeError(f"git-lfs release archive failed SHA-256 verification: {archive}")
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        target = Path(temporary)
        with tarfile.open(archive, "r:gz") as bundle:
            members = bundle.getmembers()
            for member in members:
                resolved = (target / member.name).resolve()
                if target.resolve() not in resolved.parents and resolved != target.resolve():
                    raise RuntimeError("Unsafe path in git-lfs release archive")
            bundle.extractall(target, filter="data")
        candidates = list(target.rglob("git-lfs"))
        if len(candidates) != 1:
            raise RuntimeError("Could not locate git-lfs in release archive")
        binary.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidates[0], binary)
        binary.chmod(0o755)
    return binary


def _checkpoint_ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 1_000_000


def install_checkpoints(paths: ScreeningPaths) -> None:
    missing = [name for name in CHECKPOINT_SOURCES if not _checkpoint_ready(paths.checkpoint_dir / name)]
    if not missing:
        return
    if shutil.which("gh") is None:
        raise RuntimeError("GitHub CLI is required to download the private filter checkpoints")
    _run(["gh", "auth", "status"])
    lfs = _git_lfs(paths.cache_dir)
    paths.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths.cache_dir) as temporary:
        checkout = Path(temporary) / "reference"
        environment = os.environ.copy()
        environment["GIT_LFS_SKIP_SMUDGE"] = "1"
        _run(
            ["gh", "repo", "clone", REFERENCE_REPOSITORY, str(checkout), "--", "--no-tags"],
            env=environment,
        )
        _run(["git", "checkout", "--detach", REFERENCE_COMMIT], cwd=checkout, env=environment)
        lfs_env = environment.copy()
        lfs_env["PATH"] = f"{lfs.parent}:{lfs_env.get('PATH', '')}"
        _run([str(lfs), "install", "--local"], cwd=checkout, env=lfs_env)
        includes = ",".join(CHECKPOINT_SOURCES[name] for name in missing)
        _run([str(lfs), "pull", "--include", includes], cwd=checkout, env=lfs_env)
        for name in missing:
            source = checkout / CHECKPOINT_SOURCES[name]
            if not _checkpoint_ready(source):
                raise RuntimeError(f"Downloaded checkpoint is not a materialized LFS file: {source}")
            destination = paths.checkpoint_dir / name
            temporary_destination = destination.with_suffix(".tmp")
            shutil.copy2(source, temporary_destination)
            os.replace(temporary_destination, destination)


def install_encoders(paths: ScreeningPaths) -> Path:
    from huggingface_hub import snapshot_download
    records = []
    for label, repository, revision, destination in (
        ("esm", ESM_REPOSITORY, ESM_REVISION, paths.esm_dir),
        ("peptideclm", PEPTIDECLM_REPOSITORY, PEPTIDECLM_REVISION, paths.peptideclm_dir),
    ):
        snapshot_download(
            repo_id=repository, revision=revision, local_dir=destination,
            allow_patterns=["*.json", "*.txt", "*.py", "model.safetensors"],
            max_workers=3,
        )
        weight = destination / "model.safetensors"
        digest = _sha256(weight)
        if digest != ENCODER_WEIGHT_SHA256[label]:
            raise RuntimeError(f"Encoder SHA-256 verification failed: {weight}")
        records.append({
            "repository": repository, "revision": revision,
            "path": str(weight.resolve()), "bytes": weight.stat().st_size, "sha256": digest,
        })
    manifest = paths.cache_dir / "encoder_download_manifest.json"
    manifest.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def write_manifest(paths: ScreeningPaths) -> Path:
    peptideclm_files = [
        paths.peptideclm_dir / "model.safetensors",
        paths.peptideclm_dir / "tokenizer.json",
        paths.peptideclm_dir / "ChemPepMTR.py",
    ]
    manifest = {
        "reference_repository": REFERENCE_REPOSITORY,
        "reference_commit": REFERENCE_COMMIT,
        "peptideclm_repository": PEPTIDECLM_REPOSITORY,
        "peptideclm_revision": PEPTIDECLM_REVISION,
        "esm_model_path": str(paths.esm_dir.resolve()),
        "peptideclm_files": {
            path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in peptideclm_files
        },
        "checkpoints": {
            path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in paths.required_checkpoints()
        },
    }
    output = paths.cache_dir / "asset_manifest.json"
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoders-only", action="store_true")
    args = parser.parse_args()
    paths = ScreeningPaths.from_environment()
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    if not args.encoders_only:
        install_checkpoints(paths)
    output = install_encoders(paths)
    if not args.encoders_only:
        paths.validate()
        output = write_manifest(paths)
    print(json.dumps({"status": "SUCCESS", "manifest": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
