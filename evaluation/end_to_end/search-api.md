# Skill search API

The agent calls the server at `--search-url` to find and fetch skills. Use the same corpus IDs for both endpoints.

## Search

`POST /search` takes a JSON object with `query` and `top_k` (1 to 10). Return results in rank order:

```json
{"results": [{"skill_id": "skill-id", "name": "Skill name", "description": "What it does"}]}
```

## Fetch

`GET /skills/<skill_id>/bundle` returns a ZIP with `manifest.json` and the package under `skill/`. The manifest contains `skill_id`, `entrypoint` set to `skill/SKILL.md`, `content_sha256`, and a `files` array. Each file entry specifies its relative `path`, byte `size`, and `sha256`. Set `executable` for files that need it. The optional `X-Skill-Bundle-SHA256` response header verifies the ZIP bytes.

See [the reference server](serve_corpus.py) for a complete implementation. Its BM25 index uses SQLite FTS5 over names and descriptions. To rebuild it, run `serve_corpus.py index --corpus /path/to/skills.jsonl --index /path/to/index.sqlite3`. To serve extracted packages, use `--skills-dir` in place of `--skill-archives`.
