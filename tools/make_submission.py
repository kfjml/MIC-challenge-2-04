"""Build the allowlisted submission from a Git commit or an explicitly marked local draft."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
LIST = "tools/submission_files.txt"
MANIFEST = "results/source_manifest.json"
PROJECT = "MIC-challenge-2-04"
VIDEO = f"{PROJECT}_Video.mp4"
REQUIRED = {LIST, MANIFEST, "README.md", f"{PROJECT}_Report.pdf", f"{PROJECT}_Video.srt", VIDEO,
            "solve.py", "round1b.pt"}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def validate_names(names):
    if not REQUIRED.issubset(names) or sorted(set(names)) != names:
        raise ValueError("Invalid submission file list or missing deliverable")
    for name in names:
        path = PurePosixPath(name)
        if (path.is_absolute() or str(path) != name or not path.parts or name.startswith("-")
                or any(part.startswith(".") or part in {"runs", "practice", "__pycache__"}
                       for part in path.parts) or path.name == "paired.csv"
                or path.name.casefold().startswith("review_notes")
                or path.suffix.lower() in {".pem", ".key", ".pyc"}
                or (path.suffix.lower() == ".mp4" and name != VIDEO)):
            raise ValueError(f"Unexpected path {name}")


def package(ref, dest):
    revision = None
    if ref is not None:
        revision = git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
        names = git("show", f"{revision}:{LIST}").decode().splitlines()
    else:
        names = (ROOT/LIST).read_text().splitlines()
    validate_names(names)
    dest = Path(dest).resolve()
    if dest.suffix != ".zip" or dest in {ROOT/name for name in names}:
        raise ValueError("Choose a .zip output outside the submission sources")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        archive = Path(tmp)/"source.zip"
        if revision:
            subprocess.run(["git", "archive", "--format=zip", f"--prefix={PROJECT}/",
                            f"--output={archive}", revision, "--", *names], check=True, cwd=ROOT)
        else:
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as draft:
                for name in names:
                    path = ROOT/name
                    if not path.is_file() or path.resolve() != path:
                        raise ValueError(f"Expected regular file {name}")
                    draft.write(path, f"{PROJECT}/{name}")
        # A Git commit cannot contain its own hash. Stamp only the archived manifest.
        target = Path(tmp)/"submission.zip"
        with zipfile.ZipFile(archive) as source, zipfile.ZipFile(target, "w") as out:
            files = [x for x in source.infolist() if not x.is_dir()]
            if sorted(x.filename for x in files) != [f"{PROJECT}/{n}" for n in names]:
                raise ValueError("Archive differs from the submission list")
            if any((x.external_attr >> 16) & 0o170000 == 0o120000 for x in files):
                raise ValueError("Symbolic links are not allowed")
            if revision and source.comment.decode() != revision:
                raise ValueError("Unexpected archive commit")
            out.comment = (revision or "local working tree").encode()
            manifest = source.getinfo(f"{PROJECT}/{MANIFEST}")
            proof = json.loads(source.read(manifest))
            hashes = {}
            for entry in files:
                if entry.filename == manifest.filename:
                    continue
                data = source.read(entry)
                hashes[entry.filename[len(PROJECT)+1:]] = hashlib.sha256(data).hexdigest()
                out.writestr(entry, data)
            proof["submission_commit"] = revision
            proof["submission_source"] = "commit" if revision else "uncommitted working tree"
            proof["submission_sha256"] = hashes
            out.writestr(manifest, json.dumps(proof, indent=2, sort_keys=True) + "\n")
        with zipfile.ZipFile(target) as z:
            proof = json.loads(z.read(f"{PROJECT}/{MANIFEST}"))
            if proof["submission_commit"] != revision or z.testzip() is not None:
                raise ValueError("Archive verification failed")
            for name,digest in proof["submission_sha256"].items():
                if hashlib.sha256(z.read(f"{PROJECT}/{name}")).hexdigest()!=digest:
                    raise ValueError(f"Checksum mismatch for {name}")
        target.replace(dest)
    print(f"{revision or 'Local draft'}  {len(hashes) + 1} files")
    print(hashlib.sha256(dest.read_bytes()).hexdigest(), dest.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ref", default="HEAD")
    source.add_argument("--working-tree", action="store_true", help="Mark archive as uncommitted")
    parser.add_argument("--out", type=Path, default=ROOT/"runs/package"/(PROJECT+"-code.zip"))
    args = parser.parse_args()
    package(None if args.working_tree else args.ref, args.out)
