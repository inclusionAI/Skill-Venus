# Skill Search

Skill Search finds and downloads agent skills from public catalogs or a local Skill-Venus service. This folder is self-contained. [SKILL.md](SKILL.md) tells your agent when to search and how to use a fetched skill. `cli/` contains the command-line tool.

## Install

You need Python 3.9 or later and internet access. Open a terminal in the `skill-search/` folder and run the following command with [pipx](https://pipx.pypa.io/stable/).

```bash
pipx install ./cli
```

If you already use a Python virtual environment, you can run `python -m pip install ./cli` there. Check the installation with `skill-search --help`.

To use Skill Search with an agent, place the entire `skill-search/` folder in the agent's skills directory and make sure the agent can run `skill-search` from its shell. If the pipx-installed command is missing from your PATH, run `pipx ensurepath` and reopen the shell.

## Search and fetch

```bash
skill-search search "extract tables from PDF"
```

Search returns up to five candidates in the JSON `results` list. Each has a `skill_id`, a name, a source link, and a description when available. Use `--top-k` (1–10) to change the limit. Copy the `skill_id` of the candidate you want, including its catalog prefix.

```bash
skill-search fetch 'clawhub:awspace/pdf'
```

Replace the example ID with the one from your search. Fetch uses the catalog in the ID and prints the downloaded `directory` and `skill_md` paths. Open `skill_md` to read the instructions, and look in `directory` for referenced files. Downloads go to `~/.skill-search/skills/` by default. Set `SKILL_SEARCH_SKILLS_DIR` to change the location.

## Choose a backend

ClawHub is the default catalog. Set `SKILL_SEARCH_BACKEND` to `skills-sh` or `skill-grep` to change the default. Use `--backend` to choose a catalog for one search.

```bash
skill-search --backend skill-grep search "extract tables from PDF"
```

Search sends the query to the selected backend. See the [Skill Grep terms](https://github.com/LittleDinoC/skill-grep/blob/main/USER_AGREEMENT.md) for how that service handles queries.

### Run Skill-Venus locally

[Download the Skill-Venus Corpus and start the search service](../../evaluation/end_to_end/README.md#connect-a-local-agent). Use the same Meta Skill and CLI you installed above. Launch your agent with the backend and URL set in its environment.

```bash
export SKILL_SEARCH_BACKEND=skill-venus
export SKILL_SEARCH_URL=http://127.0.0.1:8770
skill-search search "inspect Redis instance backups"
```

Keep the same service URL when you pass a `skill-venus:` ID to `skill-search fetch`. To use the local service for one search, put `--backend skill-venus` before `search`.
