# 0002. Deploy on Render Free with a Docker image and a deploy hook

Status: accepted (Phase 0)

## Context

Each version of the project must be reachable online at no cost. Render's free web services offer
512 MB of RAM, 0.1 CPU and an ephemeral disk, and they sleep after 15 minutes without traffic
(waking up takes about a minute).

## Decision

- One Render web service, `runtime: docker`, `plan: free`, described in `render.yaml` (Blueprint),
  built from `docker/Dockerfile`, with `healthCheckPath: /health` and `PROFILE=demo`.
- Auto-deploy is off (`autoDeployTrigger: "off"`). Deployments are triggered only by the release workflow,
  on a `v*` tag, through the deploy hook with `ref=<tag sha>`, so the exact tagged commit is deployed.
- Artifacts are downloaded from GitHub Releases during the Docker build and checked against the sha256 in
  `artifacts.lock.json`. Nothing is downloaded at runtime, because the disk is ephemeral.
- One uvicorn worker. `/health` answers immediately; artifacts load in a background thread and `/ready`
  reports when they are available.
- `/version` reports `RENDER_GIT_COMMIT`, which Render sets at runtime, so the release workflow can check
  which commit is live.

## Consequences

- Startup is slow at 0.1 CPU (see `eval/results/docker_test.json`). The smoke test retries for up to 300 s,
  and the release workflow waits up to 15 minutes for the new sha to appear on `/version`.
- Blueprints cannot pass Docker build args, so Render builds with the Dockerfile defaults
  (`ARTIFACTS_SOURCE=release`).
- The region (`frankfurt`) cannot be changed once the service exists.
- RAM is the main constraint for the `demo` profile: `poe docker-test` runs the image with the same limits
  (`--memory=512m --cpus=0.1`) and records memory usage and `OOMKilled`.
- The first request after a sleep is slow; the README states this limit.
