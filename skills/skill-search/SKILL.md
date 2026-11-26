---
name: skill-search
description: Find and load task-relevant skills from public catalogs or a local Skill-Venus service. Search proactively before substantive analysis, research, document creation, or specialized testing, review, and troubleshooting when a skill could improve the work, even in a familiar area. Also search for unfamiliar tools or workflows, uncertain implementation or verification steps, or when the user asks to find skills. Skip simple answers from context, basic edits, and routine operations that need no specialized guidance.
---

# Skill Search

Use the bundled `skill-search` CLI to find and load skills for the current task. See the [README](README.md) for installation and backend settings.

## When to search

Apply these rules in order.

1. **Reuse adequate skills first.** Use skills and task guidance already available when they cover the current need. Reuse a suitable local copy fetched earlier in the task. Search for capabilities that are still missing.
2. **Handle simple work directly.** Answer straightforward questions about supplied text, make basic edits, or run routine code, shell, and Git operations directly when they need no specialized method, unfamiliar tool, or special format. A task can still need specialized guidance when all its inputs are already in context.
3. **Search before substantive work where a skill could help.** Start with one focused search for the current need. Common cases include the following.
   - Data analysis, interpreting metrics, or investigating anomalies.
   - Research, competitive analysis, or investigation reports.
   - Documents, slides, charts, or diagrams that need a specific method, tool, or convention.
   - Specialized tool workflows, algorithms, testing, review, troubleshooting, or evaluation.

Search also when an unfamiliar domain, tool, or format creates a gap, or when you are unsure how to implement or verify a step. A skill can add a useful technique or convention in a familiar area. Reassess as the work progresses and search each new need when it becomes relevant.

## Workflow

### 1. Describe the capability needed

Write a short query for one capability. Include the domain, operation, and any constraint that changes the method. Summarize the relevant need in terms you can share with the catalog. Use English for Skill Grep queries.

Split independent needs when they become relevant, such as analyzing data and preparing slides. Keep closely related operations together when they form one workflow.

- Debugging a memory leak in a Python API → `diagnose Python API memory leak with profiling`
- Reviewing a PostgreSQL migration → `review PostgreSQL migration for locking and rollback safety`
- Testing a Temporal workflow → `test Temporal Python workflows with pytest and time skipping`

### 2. Search and select a useful candidate

```bash
skill-search search "extract tables from PDF" --top-k 5
```

Use the configured backend. ClawHub is the default. For one search, put `--backend` and one of `clawhub`, `skills-sh`, `skill-grep`, or `skill-venus` before `search`. Use `skill-venus` with a configured local service. The default is up to five candidates. Use `--top-k` to request between one and ten.

Search returns a JSON object with the backend, query, and candidate metadata. The example shows one candidate.

```json
{
  "backend": "clawhub",
  "query": "extract tables from PDF",
  "results": [
    {
      "skill_id": "clawhub:awspace/pdf",
      "name": "Pdf",
      "description": "Extract text and tables from PDFs, merge or split documents, and handle forms.",
      "source": "https://clawhub.ai/awspace/skills/pdf"
    }
  ]
}
```

Use the description and source to find a concrete method, tool workflow, or convention that fits the task and environment. Fetch promising candidates you intend to assess or use. If none fit, refine the query when a new term or constraint could help, or continue with the tools at hand.

When the user asks for recommendations, give the best matches with a source link and a short reason for each.

### 3. Fetch the selected skill

Pass the exact `skill_id` from the result, including its backend prefix. Fetch uses that prefix to select the source.

```bash
skill-search fetch 'clawhub:awspace/pdf'
```

Fetch saves `SKILL.md` and its supporting files under `~/.skill-search/skills/` by default. Set `SKILL_SEARCH_SKILLS_DIR` to change the root. Use the returned paths for the selected bundle.

```json
{
  "skill_id": "clawhub:awspace/pdf",
  "source": "https://clawhub.ai/awspace/skills/pdf",
  "directory": "/home/user/.skill-search/skills/clawhub/pdf-95c6a9452d985099386b165a",
  "skill_md": "/home/user/.skill-search/skills/clawhub/pdf-95c6a9452d985099386b165a/SKILL.md"
}
```

If fetch reports that the skill is missing, check the full ID. If the ID is correct and still fails, try another suitable candidate or refine the query.

### 4. Read, check applicability, and apply

Open the returned `skill_md`. Check whether its method, required tools, dependencies, and input and output assumptions fit the task. Resolve relative paths against `directory`, read supporting files as needed, and inspect scripts before running them. Apply the relevant steps within the user's request and available permissions.

Continue the task using what the skill adds. If the skill is unsuitable, consider another promising candidate or continue with the available methods. Search again when a distinct need or a materially new constraint appears.

## Keep search effort proportional

Start with one focused search per current need. Reformulate when a different capability term or constraint could change the results. Stop when you have suitable guidance or when refinements stop producing useful candidates.

Most tasks should need well under 10 search calls. Go beyond 10 only for distinct unresolved needs. Reuse earlier results and fetched skills. If a catalog is unavailable, continue with the available methods where feasible and mention any limitation that affects the result.
