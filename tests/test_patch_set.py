"""Ordered source variants publish complete snapshots or leave no output."""

import hashlib
import json
import subprocess

import pytest

from training import patch_set


def test_ordered_patches_freeze_working_source(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    source = tmp_path / "working"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    (source / ".gitignore").write_text("cache\n")
    (source / "cache").write_text("ignored")
    (source / "recipe.py").write_text("passes = 3\n")
    (source / "linked.py").symlink_to("recipe.py")
    (source / "missing.py").symlink_to("unavailable.py")
    (source / "deleted.py").write_text("old = True\n")
    subprocess.run(["git", "add", "."], cwd=source, check=True)
    (source / "deleted.py").unlink()
    (source / "recipe.py").write_text("passes = 5\n")
    patches = []
    for before, after in ((5, 2), (2, 1)):
        patch = tmp_path / f"passes-{after}.patch"
        patch.write_text(
            "--- a/recipe.py\n+++ b/recipe.py\n@@ -1 +1 @@\n"
            f"-passes = {before}\n+passes = {after}\n"
        )
        patches.append(patch)
    output = tmp_path / "frozen"
    patch_set.prepare(source, output, patches)
    assert (output / "recipe.py").read_text() == "passes = 1\n"
    assert (source / "recipe.py").read_text() == "passes = 5\n"
    assert not (output / "cache").exists()
    assert not (output / "deleted.py").exists()
    assert not (output / ".git").exists()
    assert (output / "linked.py").is_symlink()
    assert (output / "missing.py").is_symlink()
    receipt = json.loads((output / "patch-set.json").read_text())
    assert [item["path"] for item in receipt["patches"]] == [
        str(path) for path in patches
    ]
    assert (
        receipt["files_sha256"]["recipe.py"]
        == hashlib.sha256(b"passes = 1\n").hexdigest()
    )
    with pytest.raises(ValueError, match="new directory"):
        patch_set.prepare(source, output, [])
    assert (output / "recipe.py").read_text() == "passes = 1\n"
    with pytest.raises(subprocess.CalledProcessError):
        patch_set.prepare(source, tmp_path / "failed", patches[::-1])
    assert not (tmp_path / "failed").exists()
    (tmp_path / "linked-output").symlink_to("missing-output")
    with pytest.raises(ValueError, match="new directory"):
        patch_set.prepare(source, tmp_path / "linked-output", [])
    assert not (tmp_path / "missing-output").exists()
    assert (tmp_path / "linked-output").is_symlink()
    (source / "patch-set.json").write_text("{}\n")
    with pytest.raises(ValueError, match="reserved"):
        patch_set.prepare(source, tmp_path / "reserved", [])
    assert not (tmp_path / "reserved").exists()
