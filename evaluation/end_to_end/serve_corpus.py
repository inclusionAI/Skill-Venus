"""Index a Skill-Venus corpus and serve the benchmark's search and fetch API."""

import argparse
from contextlib import closing
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
from importlib import import_module
import json
from pathlib import Path
import re
import sqlite3
import stat
from urllib.parse import unquote, urlsplit
import zipfile

SKILL_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
TERMS = re.compile(r"[^\W_]+")
MAX_FILES = 2048
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
MAX_BYTES = 128 * 1024 * 1024
MAX_FILE_BYTES = 64 * 1024 * 1024


def rows(corpus):
    with corpus.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            skill_id, name, description = (row[key] for key in ("skill_id", "name", "description"))
            if not SKILL_ID.fullmatch(skill_id) or not name.strip():
                raise ValueError(f"Invalid skill ID or empty name on line {number}")
            yield skill_id, name, description


def build_index(corpus, index):
    with index.open("xb"):
        pass
    try:
        with closing(sqlite3.connect(index)) as db, db:
            db.execute("CREATE TABLE skills (skill_id TEXT PRIMARY KEY, name TEXT, description TEXT)")
            db.execute("CREATE VIRTUAL TABLE search_index USING fts5("
                       "name, description, content='skills', content_rowid='rowid')")
            db.executemany("INSERT INTO skills VALUES (?, ?, ?)", rows(corpus))
            db.execute("CREATE TABLE corpus_fingerprint (sha256 TEXT)")
            with corpus.open("rb") as stream:
                db.execute("INSERT INTO corpus_fingerprint VALUES (?)",
                           (hashlib.file_digest(stream, "sha256").hexdigest(),))
            db.execute("INSERT INTO search_index(search_index) VALUES ('rebuild')")
            print(f"Indexed {db.execute('SELECT count(*) FROM skills').fetchone()[0]:,} skills")
    except BaseException:
        index.unlink(missing_ok=True)
        raise


def search(db, query, limit):
    terms = list(dict.fromkeys(TERMS.findall(query)))[:64]
    if not terms:
        return []
    match = " OR ".join(f'"{term}"' for term in terms)
    return [dict(zip(("skill_id", "name", "description"), row)) for row in db.execute(
        "SELECT s.skill_id, s.name, s.description FROM search_index "
        "JOIN skills s ON s.rowid = search_index.rowid WHERE search_index MATCH ? "
        "ORDER BY bm25(search_index), s.skill_id LIMIT ?", (match, limit)
    )]


def bundle(root, skill_id):
    directory = root / skill_id
    if directory.is_symlink():
        raise ValueError("Skill package directory is a symlink")
    if not (directory / "SKILL.md").is_file():
        raise FileNotFoundError("Extract the skill archive containing this skill")
    files = []
    total = 0
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_symlink() or not path.resolve().is_relative_to(directory):
                raise ValueError("Skill package contains an unsafe path")
            if path.is_dir():
                continue
            relative = path.relative_to(directory).as_posix()
            if "\\" in relative or not path.is_file():
                raise ValueError("Skill package contains an unsupported file")
            with path.open("rb") as source:
                payload = source.read(MAX_FILE_BYTES + 1)
            total += len(payload)
            if len(payload) > MAX_FILE_BYTES or total > MAX_BYTES or len(files) == MAX_FILES:
                raise ValueError("Skill package exceeds the bundle limits")
            mode = path.stat().st_mode
            files.append({"path": relative, "size": len(payload),
                          "sha256": hashlib.sha256(payload).hexdigest(),
                          "executable": bool(mode & 0o111)})
            member = zipfile.ZipInfo("skill/" + relative)
            member.create_system = 3
            member.external_attr = (stat.S_IFREG | (mode & 0o777)) << 16
            archive.writestr(member, payload, compress_type=zipfile.ZIP_DEFLATED)
        manifest = {"skill_id": skill_id, "entrypoint": "skill/SKILL.md", "files": files}
        manifest["content_sha256"] = hashlib.sha256(
            json.dumps(files, sort_keys=True).encode()
        ).hexdigest()
        archive.writestr("manifest.json", json.dumps(manifest).encode())
    if buffer.tell() > MAX_DOWNLOAD_BYTES:
        raise ValueError("Compressed skill bundle exceeds the download limit")
    return buffer.getvalue()


def custom_search(db, rank, query, limit):
    skill_ids = list(rank(query, limit))
    if len(skill_ids) > limit or not all(isinstance(key, str) for key in skill_ids):
        raise ValueError("Ranker must return at most top_k skill ID strings")
    if len(skill_ids) != len(set(skill_ids)):
        raise ValueError("Ranker returned duplicate skill IDs")
    results = []
    for skill_id in skill_ids:
        row = db.execute(
            "SELECT skill_id, name, description FROM skills WHERE skill_id=?", (skill_id,)
        ).fetchone()
        if row is None:
            raise ValueError("Ranker returned a skill ID outside the corpus")
        results.append(dict(zip(("skill_id", "name", "description"), row)))
    return results


def load_ranker(spec):
    module, separator, function = spec.partition(":")
    if not separator or not module or not function:
        raise ValueError("Use --ranker module:function")
    ranker = getattr(import_module(module), function)
    if not callable(ranker):
        raise ValueError("The ranker must be callable")
    return ranker


def serve(index, skills_dir, host, port, ranker=None, archive_dir=None):
    uri = index.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("SELECT rowid FROM search_index LIMIT 1").fetchone()
        if hasattr(ranker, "corpus_sha256"):
            actual = db.execute("SELECT sha256 FROM corpus_fingerprint").fetchone()[0]
            if actual != ranker.corpus_sha256:
                raise ValueError("Dense index and search database use different corpus files")
    if archive_dir:
        from archive_store import ArchiveStore
        store = ArchiveStore(archive_dir)
    else:
        root = skills_dir.resolve(strict=True)
        if not root.is_dir():
            raise ValueError("--skills-dir must be an extracted skills/ directory")
        store = None

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, content_type="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if content_type == "application/zip":
                self.send_header("X-Skill-Bundle-SHA256", hashlib.sha256(body).hexdigest())
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if urlsplit(self.path).path != "/search":
                return self.reply(HTTPStatus.NOT_FOUND, {"error": "Unknown route"})
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 16384:
                    raise ValueError
                data = json.loads(self.rfile.read(length))
                query, limit = data["query"], data["top_k"]
                if not isinstance(query, str) or not query.strip() or type(limit) is not int or not 1 <= limit <= 10:
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                return self.reply(HTTPStatus.BAD_REQUEST, {"error": "Expected query and top_k (1–10)"})
            try:
                with closing(sqlite3.connect(uri, uri=True)) as db:
                    results = (search(db, query, limit) if ranker is None
                               else custom_search(db, ranker, query, limit))
            except Exception as error:
                self.log_error("Ranker failure: %s", type(error).__name__)
                return self.reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Retriever failed"})
            self.reply(HTTPStatus.OK, {"results": results})

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/health":
                return self.reply(HTTPStatus.OK, {"status": "ok"})
            match = re.fullmatch(r"/skills/([^/]+)/bundle", path)
            skill_id = unquote(match.group(1)) if match else ""
            if not SKILL_ID.fullmatch(skill_id):
                return self.reply(HTTPStatus.NOT_FOUND, {"error": "Unknown route or skill ID"})
            with closing(sqlite3.connect(uri, uri=True)) as db:
                if db.execute("SELECT 1 FROM skills WHERE skill_id=?", (skill_id,)).fetchone() is None:
                    return self.reply(HTTPStatus.NOT_FOUND, {"error": "Skill is not in this corpus"})
            try:
                if store is None:
                    payload = bundle(root, skill_id)
                else:
                    with store.materialize(skill_id, MAX_FILES, MAX_BYTES, MAX_FILE_BYTES) as extracted:
                        payload = bundle(extracted, skill_id)
            except FileNotFoundError as error:
                return self.reply(HTTPStatus.NOT_FOUND, {"error": str(error)})
            except ValueError as error:
                return self.reply(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(error)})
            self.reply(HTTPStatus.OK, payload, "application/zip")

    with ThreadingHTTPServer((host, port), Handler) as server:
        print(f"Listening on {host}:{port}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("index", help="Build a name-and-description BM25 index")
    build.add_argument("--corpus", required=True, type=Path)
    build.add_argument("--index", required=True, type=Path)
    run = commands.add_parser("serve", help="Serve an index and extracted skill packages")
    run.add_argument("--index", required=True, type=Path)
    packages = run.add_mutually_exclusive_group(required=True)
    packages.add_argument("--skills-dir", type=Path)
    packages.add_argument("--skill-archives", type=Path,
                          help="Directory containing index.jsonl.gz and archives/")
    run.add_argument("--host", default="127.0.0.1")
    run.add_argument("--port", type=int, default=8768)
    run.add_argument("--ranker", help="Optional Python callable as module:function")
    run.add_argument("--qwen3-model", type=Path)
    run.add_argument("--qwen3-index", type=Path)
    run.add_argument("--skill-venus-model", type=Path)
    run.add_argument("--skill-venus-index", type=Path)
    run.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.command == "index":
        build_index(args.corpus, args.index)
    else:
        if bool(args.qwen3_model) != bool(args.qwen3_index):
            parser.error("--qwen3-model and --qwen3-index must be used together")
        if bool(args.skill_venus_model) != bool(args.skill_venus_index):
            parser.error("--skill-venus-model and --skill-venus-index must be used together")
        if sum(map(bool, (args.ranker, args.qwen3_model, args.skill_venus_model))) > 1:
            parser.error("Choose one retriever: --ranker, --qwen3-model, or --skill-venus-model")
        if args.qwen3_model:
            from retriever import Qwen3Ranker
            ranker = Qwen3Ranker(args.qwen3_model, args.qwen3_index, args.device)
        elif args.skill_venus_model:
            from retriever import SkillVenusRanker
            ranker = SkillVenusRanker(args.skill_venus_model, args.skill_venus_index, args.device)
        else:
            ranker = load_ranker(args.ranker) if args.ranker else None
        serve(args.index, args.skills_dir, args.host, args.port, ranker, args.skill_archives)


if __name__ == "__main__":
    main()
