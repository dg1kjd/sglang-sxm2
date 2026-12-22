#!/usr/bin/env python3
"""Download a checkpoint at the revision the V100 serve scripts are tested with.

    python -I scripts/fetch_weights_v100.py <model> <dir>          download into <dir>
    python -I scripts/fetch_weights_v100.py --check <model> <dir>  check an existing <dir>
    python -I scripts/fetch_weights_v100.py --list                 models, repos, sizes

<model> is a key of v100_weights.json (glm53, qwen38, dsv41, hy4, h3, sensenova, qwen4, qwen4-nvfp4, qwen4-dflash2,
glimmer15, glimmer15-dflash2, sophon, sophon-4bit, sophon-voice, sophon-dflash2,
sophon-asr).
The serve scripts run the download when SGLANG_V100_FETCH_WEIGHTS=1 and their
model directory does not exist; the Docker services set that by default.

A download never writes into an existing <dir>. It goes to <dir>.partial (a rerun
resumes there), and moves to <dir> only after every file has the size the
Hugging Face file list gives for that revision and every safetensors header
parses. Nothing from the download is imported or run here; run this with
`python -I` so the current directory is not on the import path.
"""

import argparse
import fnmatch
import json
import os
import shutil
import sys
from pathlib import Path

GIB = 2**30
MANIFEST = Path(__file__).resolve().with_name("v100_weights.json")


def die(msg: str) -> None:
    print(f"fetch_weights_v100: {msg}", file=sys.stderr)
    sys.exit(1)


def load_entry(model: str) -> dict:
    entries = json.loads(MANIFEST.read_text())
    if model not in entries or model.startswith("_"):
        known = ", ".join(k for k in entries if not k.startswith("_"))
        die(f"unknown model {model!r}; known: {known}")
    return entries[model]


def repo_files(entry: dict) -> dict:
    """path -> (size, blob_id) of every file at the pinned revision."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import (
        EntryNotFoundError,
        GatedRepoError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )
    from huggingface_hub.hf_api import RepoFile

    repo, rev = entry["repo"], entry["revision"]
    try:
        tree = HfApi().list_repo_tree(repo, revision=rev, recursive=True)
        return {f.path: (f.size, f.blob_id) for f in tree if isinstance(f, RepoFile)}
    except GatedRepoError:
        die(
            f"{repo} is gated: accept its terms on https://huggingface.co/{repo}, "
            "then set HF_TOKEN or run `hf auth login`"
        )
    except (RevisionNotFoundError, EntryNotFoundError):
        # After a history rewrite the hub answers "entry not found" for some old revisions.
        die(
            f"{repo} no longer has revision {rev}: its owner rewrote or removed it. "
            "A newer version of this repository may pin another one (git pull). "
            "Files you already have at that revision keep working."
        )
    except RepositoryNotFoundError:
        die(
            f"{repo} not found (a gated or private repo also needs HF_TOKEN or `hf auth login`)"
        )


def select(entry: dict, files: dict) -> tuple[dict, dict]:
    """Return (files to download, links to create) for an entry."""
    include = entry.get("include") or ["*"]
    exclude = entry.get("exclude") or []
    chosen = {
        p: v
        for p, v in files.items()
        if any(fnmatch.fnmatch(p, g) for g in include)
        and not any(fnmatch.fnmatch(p, g) for g in exclude)
    }
    links = {}
    for link, target in (entry.get("links") or {}).items():
        under_link = {
            p[len(link) + 1 :]: v[1]
            for p, v in files.items()
            if p.startswith(link + "/")
        }
        under_target = {
            p[len(target) + 1 :]: v[1]
            for p, v in files.items()
            if p.startswith(target + "/")
        }
        if under_link and under_link == under_target:
            links[link] = target
            chosen = {p: v for p, v in chosen.items() if not p.startswith(link + "/")}
        else:
            print(f"  {link} differs from {target} at this revision; downloading it")
    return chosen, links


def safetensors_problem(path: Path, size: int) -> str | None:
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8:
            return "shorter than a safetensors header"
        n = int.from_bytes(head, "little")
        if n <= 0 or n > 256 * 2**20 or 8 + n > size:
            return f"header length {n} does not fit the file"
        try:
            header = json.loads(f.read(n))
        except ValueError:
            return "header is not valid JSON"
    try:
        end = max(
            (v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"),
            default=0,
        )
    except (TypeError, KeyError, IndexError):
        return "header has no data_offsets"
    if 8 + n + end != size:
        return f"tensors end at byte {8 + n + end}, the file has {size}"
    return None


def verify(root: Path, chosen: dict, links: dict) -> list[str]:
    problems = []
    for link, target in links.items():
        p = root / link
        if not p.is_symlink() or p.resolve() != (root / target).resolve():
            problems.append(f"{link}: not a link to {target}")
    for rel, (size, _) in sorted(chosen.items()):
        p = root / rel
        if not p.is_file():
            problems.append(f"{rel}: missing")
            continue
        have = p.stat().st_size
        if have != size:
            problems.append(f"{rel}: {have} bytes, the revision has {size}")
        elif rel.endswith(".safetensors"):
            why = safetensors_problem(p, size)
            if why:
                problems.append(f"{rel}: {why}")
    return problems


def give_to_parent_owner(root: Path) -> None:
    """Under root (the Docker case), hand the new files to the models directory's owner."""
    if os.geteuid() != 0:
        return
    st = root.parent.stat()
    if st.st_uid == 0:
        return
    for dirpath, dirnames, filenames in os.walk(root):
        for name in [
            dirpath,
            *(os.path.join(dirpath, n) for n in dirnames + filenames),
        ]:
            os.chown(name, st.st_uid, st.st_gid, follow_symlinks=False)


def fetch(model: str, dest: Path) -> None:
    entry = load_entry(model)
    if dest.exists() or dest.is_symlink():
        print(f"{dest} exists; not touching it (--check {model} {dest} compares it)")
        return
    if not dest.parent.is_dir():
        die(f"{dest.parent} does not exist")
    if os.geteuid() == 0 and dest.parent.stat().st_uid == 0:
        print(
            f"note: {dest.parent} belongs to root. Docker under sudo mounts root's "
            "~/models unless MODELS_DIR comes after sudo (sudo MODELS_DIR=... docker compose ...)"
        )
    files = repo_files(entry)
    chosen, links = select(entry, files)
    partial = dest.with_name(dest.name + ".partial")
    total = sum(s for s, _ in chosen.values())
    have = sum(
        s
        for rel, (s, _) in chosen.items()
        if (partial / rel).is_file() and (partial / rel).stat().st_size == s
    )
    free = shutil.disk_usage(dest.parent).free
    need = total - have
    print(
        f"{entry['repo']} at {entry['revision'][:12]}: {len(chosen)} files, "
        f"{total / GIB:.1f} GiB ({need / GIB:.1f} GiB still to download); "
        f"{free / GIB:.1f} GiB free on {dest.parent}"
    )
    if need * 1.01 + GIB > free:
        die(f"not enough disk space: need {need / GIB:.1f} GiB plus 1 GiB to spare")

    from huggingface_hub import snapshot_download

    print(f"downloading into {partial}")
    snapshot_download(
        entry["repo"],
        revision=entry["revision"],
        local_dir=partial,
        allow_patterns=sorted(chosen),
    )
    for link, target in links.items():
        p = partial / link
        if not p.is_symlink():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.symlink_to(os.path.relpath(partial / target, p.parent))
    problems = verify(partial, chosen, links)
    if problems:
        for line in problems:
            print("  " + line, file=sys.stderr)
        die(
            f"{len(problems)} problem(s) in {partial}; delete the files named above "
            "and run again (it resumes)"
        )
    give_to_parent_owner(partial)
    if dest.exists() or dest.is_symlink():
        die(f"{dest} appeared during the download; the new copy stays in {partial}")
    partial.rename(dest)
    print(f"{dest}: {len(chosen)} files checked, ready")


def check(model: str, dest: Path) -> None:
    entry = load_entry(model)
    if not dest.is_dir():
        die(f"{dest} is not a directory")
    chosen, links = select(entry, repo_files(entry))
    problems = verify(dest, chosen, links)
    for line in problems:
        print("  " + line)
    if problems:
        die(
            f"{dest}: {len(problems)} problem(s) against {entry['repo']} at {entry['revision'][:12]}"
        )
    print(
        f"{dest}: all {len(chosen)} files match {entry['repo']} at {entry['revision'][:12]} (sizes, safetensors headers)"
    )


def list_models() -> None:
    for model, entry in json.loads(MANIFEST.read_text()).items():
        if model.startswith("_"):
            continue
        chosen, _ = select(entry, repo_files(entry))
        size = sum(s for s, _ in chosen.values()) / GIB
        print(
            f"{model:10s} {entry['repo']} --revision {entry['revision']}  {size:.1f} GiB"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="check an existing directory")
    ap.add_argument(
        "--list", action="store_true", help="list models with repo and size"
    )
    ap.add_argument("model", nargs="?")
    ap.add_argument("dir", nargs="?", type=Path)
    a = ap.parse_args()
    if a.list:
        return list_models()
    if not a.model or not a.dir:
        ap.error("need <model> and <dir>")
    dest = Path(os.path.abspath(os.path.expanduser(a.dir)))
    (check if a.check else fetch)(a.model, dest)


if __name__ == "__main__":
    main()
