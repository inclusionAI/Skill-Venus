#!/usr/bin/env python3
"""Search public catalogs or a local Skill-Venus corpus and fetch a skill."""

import argparse
import hashlib
import io
import itertools
import json
import os
import re
import shutil
import stat
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path, PurePosixPath


CLAWHUB = "https://clawhub.ai"
SKILLS_SH = "https://skills.sh"
SKILL_GREP = "https://skills.megatechai.com"
DEFAULT_SKILL_VENUS_URL = "http://127.0.0.1:8770"
COMPONENT = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")
CORPUS_SKILL_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
MAX_PACKAGE_BYTES = 128 * 1024 * 1024


def identifier_parts(value, count):
    parts = value.split("/")
    if len(parts) != count or not all(COMPONENT.fullmatch(part) for part in parts):
        raise ValueError(f"Invalid skill identifier: {value!r}")
    return parts


def request(url, *, json_body=None, **params):
    if params:
        url += "?" + urllib.parse.urlencode(params)
    headers = {"User-Agent": "Skill-Venus/0.1"}
    data = None
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as response:
        data = response.read(MAX_DOWNLOAD_BYTES + 1)
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise ValueError("The download exceeds the client size limit.")
    return data


def search_clawhub(query, top_k):
    payload = json.loads(request(f"{CLAWHUB}/api/v1/search", q=query, limit=top_k,
                                 nonSuspiciousOnly="true"))
    for row in payload["results"]:
        owner = row.get("ownerHandle") or (row.get("owner") or {}).get("handle")
        slug = row.get("slug")
        if not owner or not slug:
            continue
        reference = f"{owner}/{slug}"
        identifier_parts(reference, 2)
        version = row.get("version")
        if isinstance(version, str) and COMPONENT.fullmatch(version):
            reference += f"@{version}"
        yield {
            "skill_id": f"clawhub:{reference}",
            "name": row.get("displayName") or slug,
            "description": row.get("summary") or "",
            "source": f"{CLAWHUB}/{owner}/skills/{slug}",
        }


def search_skills_sh(query, top_k):
    payload = json.loads(request(f"{SKILLS_SH}/api/search", q=query, limit=top_k))
    for row in payload["skills"]:
        reference = row["id"]
        identifier_parts(reference, 3)
        yield {
            "skill_id": f"skills-sh:{reference}",
            "name": row["name"],
            "description": row.get("description") or "",
            "source": f"{SKILLS_SH}/{reference}",
        }


def skill_grep_reference(reference):
    repo, separator, skill = reference.partition("@")
    if not separator:
        raise ValueError(f"Invalid Skill Grep identifier: {reference!r}")
    identifier_parts(repo, 2)
    identifier_parts(skill, 1)
    return repo, skill


def search_skill_grep(query, top_k):
    payload = json.loads(request(f"{SKILL_GREP}/search_multi_field", json_body={
        "origin_query": query,
        "query_fields": {"name": "", "description": query, "when_to_use": "", "sections": ""},
        "top_k": top_k,
        "candidate_k": 200,
        "quality_weight": 0.1,
        "round": 1,
        "retrieval_session_id": str(uuid.uuid4()),
        "clarification_used": False,
        "consent_granted": False,
    }))
    for row in payload["results"]:
        reference = row["skill_id"]
        repo, _ = skill_grep_reference(reference)
        yield {
            "skill_id": f"skill-grep:{reference}",
            "name": row["name"],
            "description": row.get("description") or "",
            "source": f"https://github.com/{repo}",
        }


def skill_venus_url():
    url = (os.environ.get("SKILL_SEARCH_URL") or DEFAULT_SKILL_VENUS_URL).rstrip("/")
    parsed = urllib.parse.urlsplit(url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username is not None or parsed.query or parsed.fragment):
        raise ValueError("SKILL_SEARCH_URL must be an HTTP(S) service URL.")
    return url


def skill_venus_bundle_url(base_url, skill_id):
    if not isinstance(skill_id, str) or not CORPUS_SKILL_ID.fullmatch(skill_id):
        raise ValueError("Invalid Skill-Venus skill ID.")
    return f"{base_url}/skills/{skill_id}/bundle"


def search_skill_venus(query, top_k):
    base_url = skill_venus_url()
    payload = json.loads(request(f"{base_url}/search", json_body={"query": query, "top_k": top_k}))
    for row in payload["results"]:
        skill_id = row["skill_id"]
        yield {
            "skill_id": f"skill-venus:{skill_id}",
            "name": row["name"],
            "description": row.get("description") or "",
            "source": skill_venus_bundle_url(base_url, skill_id),
        }


def github_zip(repo, ref):
    if repo.startswith("https://github.com/"):
        repo = repo[len("https://github.com/"):]
    owner, name = identifier_parts(repo, 2)
    return request(f"https://codeload.github.com/{owner}/{name}/zip/{ref}")


def zip_files(archive):
    files = {}
    for entry in archive.infolist():
        if entry.is_dir():
            continue
        path = PurePosixPath(entry.filename)
        if (not path.parts or path.is_absolute() or ".." in path.parts
                or "\\" in entry.filename or (os.name == "nt" and ":" in entry.filename)):
            raise ValueError("The archive contains an unsafe path.")
        if path in files:
            raise ValueError("The archive contains duplicate paths.")
        files[path] = entry
    return files


def github_skill_directory(files, skill_name, skill_path):
    roots = {path.parts[0] for path in files}
    if len(roots) != 1:
        raise ValueError("Expected one repository directory in the GitHub archive.")
    root = PurePosixPath(roots.pop())
    if skill_path is not None:
        path = PurePosixPath(skill_path)
        if path.is_absolute() or ".." in path.parts or "\\" in skill_path:
            raise ValueError("Invalid GitHub skill path.")
        if path.name == "SKILL.md":
            path = path.parent
        return root / path
    candidates = [path.parent for path in files if path.name == "SKILL.md"]
    matches = [path for path in candidates if path != root and path.name == skill_name]
    if len(matches) == 1:
        return matches[0]
    if not matches and candidates == [root]:
        return root
    raise ValueError(f"Could not uniquely locate {skill_name!r} in the source repository.")


def download_clawhub(reference):
    scoped, separator, version = reference.partition("@")
    owner, slug = identifier_parts(scoped, 2)
    params = {"slug": slug, "ownerHandle": owner}
    if separator:
        identifier_parts(version, 1)
        params["version"] = version
    data = request(f"{CLAWHUB}/api/v1/download", **params)
    if zipfile.is_zipfile(io.BytesIO(data)):
        return data, f"{CLAWHUB}/{owner}/skills/{slug}", None, None
    handoff = json.loads(data)
    if handoff.get("sourceRef") != "public-github":
        raise ValueError("Unrecognized ClawHub download format.")
    commit = handoff["commit"]
    if not re.fullmatch(r"[a-fA-F0-9]{40}", commit):
        raise ValueError("Invalid GitHub commit in ClawHub response.")
    return (github_zip(handoff["repo"], commit), f"{CLAWHUB}/{owner}/skills/{slug}",
            slug, handoff["path"] or ".")


def download_skills_sh(reference):
    owner, repo, skill = identifier_parts(reference, 3)
    return github_zip(f"{owner}/{repo}", "HEAD"), f"{SKILLS_SH}/{reference}", skill, None


def download_skill_grep(reference):
    repo, skill = skill_grep_reference(reference)
    return github_zip(repo, "HEAD"), f"https://github.com/{repo}", skill, None


def download_skill_venus(reference):
    url = skill_venus_bundle_url(skill_venus_url(), reference)
    return request(url), url, None, None


BACKENDS = {
    "clawhub": (search_clawhub, download_clawhub),
    "skills-sh": (search_skills_sh, download_skills_sh),
    "skill-grep": (search_skill_grep, download_skill_grep),
    "skill-venus": (search_skill_venus, download_skill_venus),
}


def fetch(skill_id):
    backend, _, reference = skill_id.partition(":")
    if backend not in BACKENDS or not reference:
        raise ValueError("Use the exact skill_id returned by search.")
    data, source, skill_name, skill_path = BACKENDS[backend][1](reference)
    root = Path(os.environ.get("SKILL_SEARCH_SKILLS_DIR") or "~/.skill-search/skills")
    root = root.expanduser().resolve() / backend
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        files = zip_files(archive)
        prefix = PurePosixPath(".")
        if backend == "skill-venus":
            prefix = PurePosixPath("skill")
            entry = files.get(PurePosixPath("manifest.json"))
            if entry is None or entry.file_size > MAX_DOWNLOAD_BYTES:
                raise ValueError("Invalid Skill-Venus bundle manifest.")
            manifest = json.loads(archive.read(entry))
            if (not isinstance(manifest, dict) or manifest.get("skill_id") != reference
                    or manifest.get("entrypoint") != "skill/SKILL.md"):
                raise ValueError("Skill-Venus bundle does not match the requested skill.")
        elif skill_name is not None:
            prefix = github_skill_directory(files, skill_name, skill_path)
        if prefix / "SKILL.md" not in files:
            raise ValueError("The package is missing SKILL.md.")
        members = [(path.relative_to(prefix), entry) for path, entry in files.items()
                   if prefix in path.parents]
        if sum(entry.file_size for _, entry in members) > MAX_PACKAGE_BYTES:
            raise ValueError("The extracted package exceeds the client size limit.")
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            staged = Path(temporary) / "package"
            for relative, entry in members:
                mode = entry.external_attr >> 16
                if stat.S_IFMT(mode) not in (0, stat.S_IFREG):
                    raise ValueError(f"Unsupported archive entry: {relative}")
                target = staged.joinpath(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as original, target.open("xb") as output:
                    shutil.copyfileobj(original, output)
                if mode & stat.S_IXUSR:
                    target.chmod(0o755)

            # A content-specific directory lets concurrent fetches publish the same bundle.
            identity = hashlib.sha256(skill_id.encode() + b"\0" + data).hexdigest()[:24]
            label = (skill_name or reference.rsplit("/", 1)[-1].split("@", 1)[0])[:48]
            destination = root / f"{label}-{identity}"
            try:
                staged.rename(destination)
            except OSError:
                if destination.is_symlink() or not (destination / "SKILL.md").is_file():
                    raise
    return {"skill_id": skill_id, "source": source, "directory": str(destination),
            "skill_md": str(destination / "SKILL.md")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS,
                        help="Search backend (default: SKILL_SEARCH_BACKEND or clawhub).")
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="Find candidate skills.")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5, metavar="1-10")
    download = commands.add_parser("fetch", help="Download a selected skill bundle.")
    download.add_argument("skill_id")
    args = parser.parse_args()

    try:
        if args.command == "search":
            backend = args.backend or os.environ.get("SKILL_SEARCH_BACKEND") or "clawhub"
            if backend not in BACKENDS:
                raise ValueError(f"SKILL_SEARCH_BACKEND must be one of: {', '.join(BACKENDS)}.")
            query = args.query.strip()
            if not query or not 1 <= args.top_k <= 10:
                raise ValueError("Provide a non-empty query and --top-k between 1 and 10.")
            candidates = BACKENDS[backend][0](query, args.top_k)
            results = list(itertools.islice(candidates, args.top_k))
            result = {"backend": backend, "query": query, "results": results}
        else:
            result = fetch(args.skill_id)
    except urllib.error.HTTPError as error:
        parser.exit(1, f"Skill search request failed (HTTP {error.code}) for "
                    f"{urllib.parse.urlsplit(error.url).hostname}.\n")
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Skill search failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
