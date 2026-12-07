"""Validate and extract a downloaded portable application update."""
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import zipfile

LIMIT = 160 * 1024 * 1024
REQUIRED = {"package.json", "main.js", "updates.js", "preload.js", "backend.py",
            "update_stage.py", "ui/index.html", "vidus3/__init__.py"}
PRIVATE = {".git", "settings.json", "roadmap.md", "local_models.json", "__pycache__"}
USER_ROOTS = {"models", "userdata", "outputs", "temp", "logs", "runtime"}


def extract(archive, dest, version, runtime):
    with zipfile.ZipFile(archive) as package:
        entries = package.infolist()
        if len(entries) > 1200 or sum(x.file_size for x in entries) > LIMIT:
            raise ValueError("Update archive is too large")
        seen = set()
        for info in entries:
            name = info.filename
            parts = PurePosixPath(name).parts
            if (not parts or parts[0].lower() in USER_ROOTS or name != "/".join(parts) or PurePosixPath(name).is_absolute()
                or any(not re.fullmatch(r"[\w .+()@-]+", p) or p.startswith(".") or p.endswith((" ", "."))
                       or p.lower() in PRIVATE
                       or re.match(r"(?i)^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", p)
                       for p in parts)
                or info.is_dir() or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG)
                or name.casefold() in seen):
                raise ValueError("Invalid path in update archive")
            seen.add(name.casefold())
        if not REQUIRED <= {x.filename for x in entries}:
            raise ValueError("Update is missing required application files")
        metadata = json.loads(package.read("package.json"))
        if (metadata.get("version"), metadata.get("viduRuntime"), metadata.get("main")) != (version, runtime, "entry.js"):
            raise ValueError("Application version or runtime does not match the manifest")
        dest.mkdir()
        for info in entries:
            file = dest.joinpath(*PurePosixPath(info.filename).parts)
            file.parent.mkdir(parents=True, exist_ok=True)
            with package.open(info) as src, file.open("xb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)


if __name__ == "__main__":
    archive, dest, version, runtime = sys.argv[1:]
    extract(Path(archive), Path(dest), version, runtime)
