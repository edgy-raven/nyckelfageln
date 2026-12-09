"""Prepare the patched RiichiEnv source shared by the wheel and collector."""

import fcntl
import os
import pathlib
import subprocess
import tempfile

REVISION = "479c1faeb33d082965eef8198f63261a79c0fce3"
UPSTREAM = "https://github.com/smly/RiichiEnv.git"


def run():
    dataset = pathlib.Path(__file__).resolve().parent
    build = dataset.parent / ".build"
    engine = build / "riichienv"
    patch = dataset / "native_collection/riichienv.patch"
    build.mkdir(exist_ok=True)
    with (build / "riichienv.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (engine / ".git").exists():
            subprocess.run(["git", "init", "--quiet", engine], check=True)
        git = ["git", "-C", engine]
        if subprocess.run([*git, "cat-file", "-e", REVISION]).returncode:
            subprocess.run(
                [*git, "fetch", "--depth=1", UPSTREAM, REVISION], check=True
            )
        # Stage the complete patched tree before updating the build source.
        with tempfile.TemporaryDirectory(dir=build) as temporary:
            env = {
                **os.environ,
                "GIT_INDEX_FILE": str(pathlib.Path(temporary) / "index"),
            }
            subprocess.run([*git, "read-tree", REVISION], env=env, check=True)
            subprocess.run(
                [*git, "apply", "--cached", patch], env=env, check=True
            )
            tree = subprocess.check_output(
                [*git, "write-tree"], env=env, text=True
            ).strip()
        subprocess.run([*git, "read-tree", "--reset", "-u", tree], check=True)
        subprocess.run(
            [*git, "update-ref", "--no-deref", "HEAD", REVISION], check=True
        )


if __name__ == "__main__":
    run()
