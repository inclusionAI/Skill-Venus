"""Read individual released skills directly from their compressed tar shards."""
from contextlib import contextmanager
import gzip
import json
from pathlib import PurePosixPath, Path
import re
import shutil
import tarfile
import tempfile


class ArchiveStore:
    def __init__(self, root):
        self.root = root.resolve(strict=True)
        self.locations = {}
        with gzip.open(self.root / "index.jsonl.gz", "rt", encoding="utf-8") as index:
            for line in index:
                row = json.loads(line)
                skill_id, archive = row["skill_id"], row["archive"]
                if (
                    not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", skill_id)
                    or not re.fullmatch(r"archives/skills-[0-9a-f]{2}\.tar\.zst", archive)
                    or row["directory"] != f"skills/{skill_id}"
                    or skill_id in self.locations
                ):
                    raise ValueError("Invalid or duplicate skill package index entry")
                self.locations[skill_id] = archive

    @contextmanager
    def materialize(self, skill_id, max_files, max_bytes, max_file_bytes):
        import zstandard

        archive = self.locations.get(skill_id)
        if archive is None:
            raise FileNotFoundError("Skill package not found in the archive index")
        shard = self.root / archive
        if not shard.is_file():
            raise FileNotFoundError(f"Download the required package shard: {archive}")
        prefix = f"skills/{skill_id}/"
        with tempfile.TemporaryDirectory(prefix="venus-skill-") as temp:
            root = Path(temp).resolve()
            seen = set()
            total = 0
            with shard.open("rb") as source, zstandard.ZstdDecompressor().stream_reader(source) as stream:
                with tarfile.open(fileobj=stream, mode="r|") as tar:
                    for member in tar:
                        if not member.name.startswith(prefix) or member.isdir():
                            continue
                        relative = member.name.removeprefix(prefix)
                        path = PurePosixPath(relative)
                        if (
                            not relative or path.is_absolute() or ".." in path.parts
                            or path.as_posix() != relative or "\\" in relative
                            or relative in seen or not member.isfile()
                        ):
                            raise ValueError("Skill archive contains an invalid file")
                        total += member.size
                        if len(seen) >= max_files - 1 or member.size > max_file_bytes or total > max_bytes:
                            raise ValueError("Skill archive exceeds the bundle limits")
                        seen.add(relative)
                        target = root / skill_id / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with tar.extractfile(member) as contents, target.open("xb") as output:
                            shutil.copyfileobj(contents, output)
                        target.chmod(0o755 if member.mode & 0o111 else 0o644)
            yield root
