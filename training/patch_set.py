"""Freeze working source with an ordered set of source patches."""

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import tempfile


def file_digest(path):
    content = (
        os.readlink(path).encode() if path.is_symlink() else path.read_bytes()
    )
    return hashlib.sha256(content).hexdigest()


def prepare(source, output, patches):
    source = pathlib.Path(source).resolve()
    output = pathlib.Path(output)
    output = output.parent.resolve() / output.name
    patches = [pathlib.Path(path).resolve() for path in patches]
    if output.exists() or output.is_symlink() or output.is_relative_to(source):
        raise ValueError("Output must be a new directory outside the source")
    paths = (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
            ],
            cwd=source,
        )
        .decode()
        .split("\0")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = pathlib.Path(temporary) / "source"
        staged.mkdir()
        original = {}
        for name in sorted(set(paths) - {""}):
            path = source / name
            if not path.exists() and not path.is_symlink():
                continue  # Tracked files can be deleted in the working tree.
            (staged / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, staged / name, follow_symlinks=False)
            original[name] = file_digest(staged / name)
        applied = []
        for patch in patches:
            content = patch.read_bytes()
            frozen_patch = pathlib.Path(temporary) / "selected.patch"
            frozen_patch.write_bytes(content)
            subprocess.run(
                ["git", "apply", "--check", str(frozen_patch)],
                cwd=staged,
                check=True,
                env={**os.environ, "GIT_CEILING_DIRECTORIES": temporary},
            )
            subprocess.run(
                ["git", "apply", str(frozen_patch)],
                cwd=staged,
                check=True,
                env={**os.environ, "GIT_CEILING_DIRECTORIES": temporary},
            )
            applied.append(
                {
                    "path": str(patch),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            )
        if (staged / "patch-set.json").exists() or (
            staged / "patch-set.json"
        ).is_symlink():
            raise ValueError(
                "patch-set.json is reserved for snapshot provenance"
            )
        (staged / "patch-set.json").write_text(
            json.dumps(
                {
                    "source": str(source),
                    "source_files_sha256": original,
                    "patches": applied,
                    "files_sha256": {
                        str(path.relative_to(staged)): file_digest(path)
                        for path in sorted(staged.rglob("*"))
                        if path.is_file() or path.is_symlink()
                    },
                },
                indent=2,
            )
            + "\n"
        )
        output.mkdir()  # Reserve the destination against concurrent writers.
        try:
            staged.replace(output)
        except OSError:
            output.rmdir()
            raise


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("patches", type=pathlib.Path, nargs="*")
    args = parser.parse_args()
    prepare(args.source, args.output, args.patches)


if __name__ == "__main__":
    run()
