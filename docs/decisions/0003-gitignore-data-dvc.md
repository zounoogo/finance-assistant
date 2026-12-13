# 0003. Filter `data/` with `data/.gitignore` instead of ignoring `data/`

Status: accepted (Phase 0, step 0.2; revised in P1, step 1.1)

## Context

The spec asks `.gitignore` to contain `data/`, and step 1.1 asks for `data/processed/` to be tracked by DVC.
`dvc add data/processed` writes `data/processed.dvc`, which must be committed.
When the whole `data/` directory is ignored, Git does not look inside it, so this file cannot be added
without `git add -f`.

The first fix (step 0.2) put these rules in the root `.gitignore`:

```gitignore
/data/*
!/data/*.dvc
!/data/.gitignore
```

Git handled it correctly, but DVC 3.67.1 did not. To find `.dvc` files, DVC asks scmrepo whether each directory
is git-ignored, and scmrepo reported `data/` itself as ignored for `/data/*` (and also for `/data/**`). DVC then
skipped the directory: `dvc status` and `dvc push` without a target said "no data or pipelines tracked",
although `dvc add` had succeeded.

## Decision

The root `.gitignore` no longer mentions `data/`. A committed `data/.gitignore` ignores everything in `data/`
except itself and the DVC pointer files:

```gitignore
/*
!/.gitignore
!/*.dvc
```

## Consequences

- The data itself is still never committed. `data/raw/`, `data/processed/` and any new file under `data/` are
  ignored (checked with `git check-ignore`); only `data/.gitignore` and `data/*.dvc` are visible to Git.
- DVC finds `data/processed.dvc` again: `dvc status -c` reports "Cache and remote 'storage' are in sync".
- Deleting `data/.gitignore` would un-ignore the data: it must stay committed.
- This is a change to a requirement of the spec (step 0.2), recorded here as `CLAUDE.md` requires.
