"""Collect the third-party licence texts and indexes for /opt/sglang/LICENSES.

Runs in the builder stage of docker/v100.Dockerfile after every native build,
with the venv's python. Copies the texts of the sources the build compiled into
the image (TurboMind, CUTLASS, the Rust crates) and writes indexes of the Python
packages and Rust crates. The runtime stage adds the Debian package index.
A missing input fails the build, so a changed pin cannot drop a licence
silently.

Usage: python collect.py OUT_DIR
"""

import importlib.metadata
import re
import shutil
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
LICENCE_FILE = re.compile(
    r"^(licen[cs]e|copying|notice|copyright|unlicense)([-._].*)?$", re.I
)

# Sources present in the builder: (destination, source path).
BUILDER_TEXTS = [
    ("cutlass/LICENSE-da5e086d.txt", "/opt/deps/cutlass-turbomind/LICENSE.txt"),
    ("cutlass/LICENSE-v4.2.1.txt", "/opt/cutlass/LICENSE.txt"),
    ("1Cat-vLLM/LICENSE", "/opt/deps/turbomind-sm70-source/LICENSE"),
]
# Inputs the build fetched but did not keep (sglang-kernel's CMake downloads),
# and lmdeploy, whose code reaches the image through 1Cat-vLLM's csrc/.
VENDORED_TEXTS = [
    ("cutlass/LICENSE-57e3cfb4.txt", "texts/cutlass-57e3cfb4-LICENSE.txt"),
    ("fmt/LICENSE", "texts/fmt-553ec11e-LICENSE"),
    ("flashinfer/NOTICE-bc29697b", "texts/flashinfer-bc29697b-NOTICE"),
    ("lmdeploy/LICENSE", "texts/lmdeploy-LICENSE"),
]


def copy_texts(out: Path) -> None:
    for dest, src in BUILDER_TEXTS + [
        (d, HERE / s) for d, s in VENDORED_TEXTS
    ]:
        src = Path(src)
        if not src.is_file():
            sys.exit(f"collect.py: missing licence input {src}")
        target = out / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    shutil.copyfile(HERE / "README.md", out / "README.md")


def licence_files(directory: Path) -> list[Path]:
    return sorted(
        p for p in directory.iterdir() if p.is_file() and LICENCE_FILE.match(p.name)
    )


def rust_crates(out: Path, cargo_home: Path) -> int:
    """Every crate cargo downloaded for the image's Rust extensions.

    The builder starts with an empty cargo registry, so it holds what the
    build fetched: the extensions' dependencies, plus build-time crates and
    other platforms' crates that do not end up in the binaries.
    """
    crate_dirs = sorted(
        d
        for d in cargo_home.glob("registry/src/*/*")
        if (d / "Cargo.toml").is_file()
    )
    if not crate_dirs:
        sys.exit(f"collect.py: no crates under {cargo_home}/registry/src")
    rows = []
    for crate in crate_dirs:
        package = tomllib.loads((crate / "Cargo.toml").read_text())["package"]
        name, version = package["name"], package["version"]
        files = licence_files(crate)
        declared = package.get("license-file")
        if declared and (crate / declared).is_file():
            files.append(crate / declared)
        files = sorted(set(files))
        target = out / "rust-crates" / f"{name}-{version}"
        for f in files:
            target.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, target / f.name)
        rows.append(
            "\t".join(
                [
                    name,
                    version,
                    package.get("license", "") or f"see {declared}",
                    " ".join(f.name for f in files) or "(no licence file in the crate)",
                ]
            )
        )
    (out / "rust-crates" / "INDEX.tsv").write_text(
        "crate\tversion\tlicense\tfiles\n" + "\n".join(rows) + "\n"
    )
    return len(rows)


def python_packages(out: Path) -> int:
    rows = []
    for dist in importlib.metadata.distributions():
        meta = dist.metadata
        licence = meta.get("License-Expression") or ""
        if not licence:
            field = (meta.get("License") or "").strip().splitlines()
            licence = field[0][:80] if field else ""
        if not licence:
            licence = "; ".join(
                c.split("::")[-1].strip()
                for c in meta.get_all("Classifier") or []
                if c.startswith("License ::")
            )
        files = [
            str(f)
            for f in dist.files or []
            if ".dist-info/" in str(f)
            and "__pycache__" not in str(f)
            and (
                "/licenses/" in str(f) or LICENCE_FILE.match(Path(str(f)).name)
            )
        ]
        rows.append(
            "\t".join(
                [
                    meta["Name"],
                    dist.version,
                    licence or "(not stated)",
                    " ".join(files) or "(no licence file in the dist-info)",
                ]
            )
        )
    rows.sort(key=str.lower)
    (out / "python-packages.tsv").write_text(
        "package\tversion\tlicense\tfiles (relative to site-packages)\n"
        + "\n".join(rows)
        + "\n"
    )
    return len(rows)


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    copy_texts(out=out)
    crates = rust_crates(out=out, cargo_home=Path("/root/.cargo"))
    packages = python_packages(out=out)
    print(f"licences: {crates} Rust crates, {packages} Python packages -> {out}")


if __name__ == "__main__":
    main()
