# 0003. Ignore `/data/*` instead of `data/`

Status: accepted (Phase 0, step 0.2)

## Context

The spec asks `.gitignore` to contain `data/`, and step 1.1 asks for `data/processed/` to be tracked by DVC.
`dvc add data/processed` writes `data/processed.dvc` and `data/.gitignore`, which must be committed.
When the whole `data/` directory is ignored, Git does not look inside it, so these files cannot be added
without `git add -f`.

## Decision

`.gitignore` ignores the contents of `data/` and re-includes only the DVC metadata:

```gitignore
/data/*
!/data/*.dvc
!/data/.gitignore
```

## Consequences

- The data itself is still never committed; only the small `.dvc` pointer files are.
- This is a change to a requirement of the spec (step 0.2), recorded here as `CLAUDE.md` requires.
