#!/usr/bin/env python3
"""Seed only the current job's ModelScope cache from read-only model volumes."""
import hashlib
import json
import os
import re
from pathlib import Path

from modelscope.hub.snapshot_download import get_modelscope_cache_dir, snapshot_download
from modelscope.hub.utils.caching import ModelFileSystemCache

base = Path("/opt/ci")
redirect = json.loads((base / "redirect.json").read_bytes())
manifest = json.loads((base / "models.json").read_bytes())
if set(redirect) != set(manifest):
    raise RuntimeError("Unexpected model list")
root = Path(get_modelscope_cache_dir()) / "models"
root.mkdir(parents=True, exist_ok=True)
if not root.resolve().is_relative_to(Path.home().resolve()):
    raise RuntimeError("Cache must be inside the isolated job home")
for repo, files in manifest.items():
    org, name = repo.split("/")
    source = Path(redirect[repo])
    if not source.resolve().is_relative_to("/opt/ascend-ci"):
        raise RuntimeError(repo)
    cache = ModelFileSystemCache(str(root), org, name.replace(".", "___"))
    if not any(f["Path"].endswith(".safetensors") for f in files):
        raise RuntimeError("No weights for " + repo)
    for entry in files:
        filename = entry["Path"]
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9._-]*\.(json|model|txt|safetensors)", filename):
            raise ValueError(filename)
        src = source / filename
        if not src.is_file() or src.is_symlink() or src.stat().st_size != entry["Size"]:
            raise RuntimeError(str(src))
        with src.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["Sha256"]:
                raise RuntimeError("Checksum mismatch " + str(src))
        if not cache.exists(entry):
            staged = root / ".stage"
            staged.symlink_to(src)
            cache.put_file(entry, str(staged))
        if not os.path.samefile(Path(cache.cache_root_location) / filename, src):
            raise RuntimeError(filename)
    local = Path(snapshot_download(repo, local_files_only=True, ignore_patterns="*"))
    if not os.path.samefile(local / "config.json", source / "config.json"):
        raise RuntimeError("Offline lookup failed for " + repo)
    print("Offline verified", repo, len(files), flush=True)
