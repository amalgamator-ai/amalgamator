# Run Amalgamator inside an OpenShell sandbox

[OpenShell](https://github.com/ai-openshell/openshell) is a control plane for
running AI agents in confined Linux sandboxes: the workload runs under
Landlock, seccomp, and a network allowlist, and a supervisor brokers what the
workload is allowed to reach — including injecting model credentials so the
workload never sees the real API key. This guide shows how to run
Amalgamator's pipelines inside an OpenShell sandbox with no Amalgamator code
changes, using OpenShell's provider credential path for the model.

## Scope and current limitations

- **Validated workload.** `auto_bug_fix` against a tiny, trusted Python
  repository with a one-line fix. Larger or untrusted repositories have not
  been validated by this guide.
- **Wrapper mode, one sandbox.** Amalgamator and its model-driven agent loop
  run inside a single sandbox. This is a confinement and credential-broker
  story, not a two-party backport broker. Do not treat it as a security proof
  for executing untrusted code.
- **Podman driver bug workaround.** OpenShell 0.1.11's Podman driver starts
  the supervisor as the workload identity (a non-root UID) and mounts `/run`
  without ownership for that UID. The released supervisor image has a
  root-owned `/run` and no `/run/openshell`, so the supervisor cannot create
  or chmod its control-plane directory and the sandbox fails during
  provisioning:

  ```text
  create readiness directory /run/openshell
  ╰─▶ Permission denied (os error 13)
  ```

  This guide therefore builds a derived supervisor image that pre-creates
  `/run/openshell` owned by the workload UID. Treat it as a workaround for the
  upstream bug, not as a supported configuration: it is pinned to UID 1000 and
  OpenShell 0.1.11. Prefer an upstream fix or the Docker driver when available.
- **Docker driver.** Docker runs its supervisor as a fixed UID 65534 with a
  matching `/run` tmpfs (`uid=65534,gid=65534,mode=0700`), so it is not
  expected to need the derived image. The Docker path has not been verified
  end to end with this workload; verify before relying on it.
- **Host requirements.** Linux x86_64 or aarch64 with kernel 6.2+ (Landlock
  ABI 3) and rootless Podman. macOS works through a Podman machine (Linux
  VM), which is a development convenience, not a host security boundary.

## What you get

- The Amalgamator agent runs under OpenShell's filesystem and network
  policy: read/write grants limited to `/tmp`, `/home/sandbox`, and the
  workspace; Landlock is a hard requirement.
- The model key stays in the gateway; the workload gets an `OPENAI_API_KEY`
  placeholder (see step 4).
- The gateway enforces a per-sandbox network allowlist. Anything not listed
  in the provider profile is denied.
- Artifacts (`candidate.patch`, `dossier_human.md`, `summary.json`) are pulled
  out of the sandbox for review as usual.

## What you do not get

- Protection against a malicious model or prompt injection beyond what the
  sandbox confines — review the generated patch like any human-authored
  change.
- A multi-tenant or production gateway topology. The gateway in this guide is
  local, plaintext, and unauthenticated. Never expose it.

## Prerequisites

- Linux host with Podman 5.x/6.x (rootless), cgroups v2, and kernel 6.2+
  with Landlock. Check `cat /sys/kernel/security/lsm` includes `landlock`.
- `git`, `curl`, `tar`, `python3`, `rsync`.
- An Amalgamator checkout.
- OpenShell 0.1.11: the `openshell`, `openshell-gateway`, and
  `openshell-driver-podman` binaries on `PATH`; see the
  [OpenShell releases](https://github.com/ai-openshell/openshell/releases).
  The guide pins `quay.io/ai-openshell/sandbox:0.1.11` for the runtime image.
- An OpenAI-compatible model endpoint you can call over HTTPS, and its API
  key. Any endpoint that serves tool-calling chat completions works; the
  reference run used DeepSeek-V4.1-Flash through an OpenAI-compatible
  gateway. Only an OpenAI-compatible endpoint is required; no Claude/Anthropic
  model is involved.

## Files in this directory

- [`Containerfile.amalgamator`](https://github.com/amalgamator-ai/amalgamator/blob/main/docs/integrations/openshell/Containerfile.amalgamator) — workload image: Amalgamator at `/opt/amalgamator`, Python 3.12/uv venv, `sandbox` account (UID 1000), no `USER` directive so OpenShell selects the workload identity.
- [`Containerfile.supervisor`](https://github.com/amalgamator-ai/amalgamator/blob/main/docs/integrations/openshell/Containerfile.supervisor) — derived supervisor image with `/run/openshell` and `/var/log` owned by UID 1000 (Podman bug workaround).

## 1. Build the workload image

Copy the Amalgamator source (no venv, git data, or run artifacts) and build:

```sh
mkdir -p build/amalgamator-src
rsync -a --delete \
  --exclude '.venv' --exclude '.git' --exclude 'runs' \
  --exclude '__pycache__' --exclude '.pytest_cache' --exclude '.ruff_cache' \
  /path/to/amalgamator/ build/amalgamator-src/

podman build -t localhost/amalgamator-openshell:latest \
  -f docs/integrations/openshell/Containerfile.amalgamator build
```

Verify the dependencies import:

```sh
podman run --rm localhost/amalgamator-openshell:latest \
  /opt/amalgamator/.venv/bin/python -c "import litellm, yaml; print('deps ok')"
```

## 2. Build the derived supervisor image

```sh
podman build -t localhost/openshell-supervisor-openshell:0.1.11 \
  -f docs/integrations/openshell/Containerfile.supervisor .
```

This image pre-creates `/run/openshell` and `/var/log` owned by UID 1000 and
runs the supervisor as UID 1000. If you change `run_as_user` in the policy,
change the `chown`/`USER` values in the Containerfile to match.

## 3. OpenShell policy

Save as `sandbox-policy.yaml`. `run_as_user: "1000"` must match the UID used
in the derived supervisor image.

```yaml
version: 1

filesystem_policy:
  include_workdir: true
  read_only: [/usr, /lib, /etc, /opt]
  read_write: [/tmp, /home/sandbox]

landlock:
  compatibility: hard_requirement

process:
  run_as_user: "1000"
```

`hard_requirement` fails sandbox creation if the kernel cannot apply Landlock;
do not relax it for real runs. See the
[sandbox policy documentation](https://github.com/ai-openshell/openshell/blob/main/docs/how-it-works/policies/schema.mdx)
for the full schema.

## 4. Model provider profile

OpenShell keeps the real API key; the workload gets a placeholder. Save as
`model-provider.yaml`, replacing the endpoint host and port with your own:

```yaml
# OpenAI-compatible model endpoint behind OpenShell's credential broker.
# OpenShell stores the real key; the workload sees an OPENAI_API_KEY
# placeholder, and the supervisor injects the real token for the listed
# binaries and endpoint.
id: model-provider
display_name: Model Provider
description: OpenAI-compatible model endpoint
category: inference
inference_capable: true

credentials:
  - name: api_key
    description: API key
    env_vars: [OPENAI_API_KEY]
    required: true
    auth_style: bearer
    header_name: authorization

endpoints:
  - host: your-endpoint.example.com   # must match MODEL_API_BASE below
    port: 443
    protocol: rest
    access: read-write
    enforcement: enforce

binaries:
  - /opt/amalgamator/.venv/bin/python
  - /opt/amalgamator/.venv/bin/python3
  - /usr/local/bin/python3
  - /usr/local/bin/python3.12
  - /usr/local/bin/python
```

The `host` must match the host of the `api_base` in `models.yaml`, and
`binaries` must list the interpreter that makes the HTTPS request. The
profile is imported in step 6, once the gateway is running.

## 5. Model profile for Amalgamator

Save as `models.yaml`. Use your exact served model ID; do not commit this
file with a real endpoint if your repository is public (it contains no key —
OpenShell holds it — but it does identify your endpoint).

```yaml
models:
  ds:
    provider: litellm
    model: openai/your-model-id
    api_base: https://your-endpoint.example.com/v1
    params:
      temperature: 0.2
      max_tokens: 16384
default: ds
```

Keep the `openai/` prefix in `model:` (it selects LiteLLM's OpenAI-compatible
path); use the bare model ID without the prefix anywhere you pass a model
name to LiteLLM directly, such as the probe's `MODEL_NAME`. Any
OpenAI-compatible endpoint that supports tool calling works.

## 6. Start the gateway and register the provider

For a local pilot, run a plaintext, unauthenticated gateway bound to
`127.0.0.1` only. Never bind it to a routable address.

```sh
export STATE=/tmp/os-openshell-state
export CLI=/tmp/os-openshell-cli
mkdir -p "$STATE" "$CLI/openshell/gateways/pilot"

openshell-gateway generate-certs \
  --output-dir "$STATE/tls" \
  --server-san 127.0.0.1 --server-san localhost --server-san host.openshell.internal

cat > "$STATE/gateway.toml" <<EOF
[openshell]
version = 2

[openshell.gateway]
name = "pilot"
compute_driver = "podman"
driver_dir = "$(dirname "$(command -v openshell-driver-podman)")"
disable_tls = true

[openshell.gateway.auth]
allow_unauthenticated_users = true

[openshell.gateway.gateway_jwt]
signing_key_path = "$STATE/tls/jwt/signing.pem"
public_key_path = "$STATE/tls/jwt/public.pem"
kid_path = "$STATE/tls/jwt/kid"
gateway_id = "pilot"

[openshell.drivers.podman]
default_image = "localhost/amalgamator-openshell:latest"
supervisor_image = "localhost/openshell-supervisor-openshell:0.1.11"
sandbox_runtime_image = "quay.io/ai-openshell/sandbox:0.1.11"
image_pull_policy = "if_not_present"
app_armor_profile = "Unconfined"
health_check_interval_secs = 10
EOF

cat > "$CLI/openshell/gateways/pilot/metadata.json" <<EOF
{
  "name": "pilot",
  "gateway_endpoint": "http://127.0.0.1:18080",
  "is_remote": false,
  "gateway_port": 18080,
  "auth_mode": "plaintext"
}
EOF
printf 'pilot' > "$CLI/openshell/active_gateway"
export XDG_CONFIG_HOME="$CLI"
export XDG_STATE_HOME="$STATE"

openshell-gateway --config "$STATE/gateway.toml" --bind-address 127.0.0.1 \
  --port 18080 --log-level info --compute-driver podman --disable-tls \
  --db-url "sqlite:$STATE/gateway.db?mode=rwc" >"$STATE/gateway.log" 2>&1 &
echo $! > "$STATE/gateway.pid"
```

The state path must stay short; the Podman driver creates Unix sockets under
it. `driver_dir` resolves the directory containing the Podman driver; if the
driver is not on `PATH`, set it to the directory containing the OpenShell
binaries.

Once the gateway is up, import the provider profile and store the key. Use a
key file, never echo it into the shell history:

```sh
openshell profile import -f model-provider.yaml --global

export OPENAI_API_KEY="$(cat /path/to/api-key)"
openshell provider create --name model --type model-provider \
  --credential OPENAI_API_KEY --global-profile
unset OPENAI_API_KEY
openshell provider list
```

Expected: a provider named `model` with one credential key.

## 7. Create the sandbox

`openshell sandbox create` stays attached to the sandbox's main process, so
use `sleep infinity` and wait for the phase in a second shell (or background
the call as below):

```sh
export XDG_CONFIG_HOME="$CLI" XDG_STATE_HOME="$STATE"

openshell sandbox create --name pilot \
  --from localhost/amalgamator-openshell:latest \
  --policy sandbox-policy.yaml \
  --provider model \
  --cpu 2 --memory 2Gi \
  -- sleep infinity >"$STATE/create.log" 2>&1 &

for i in $(seq 1 60); do
  phase="$(openshell sandbox list 2>/dev/null | awk '$1=="pilot"{print $NF}')"
  [ "$phase" = "Ready" ] && echo Ready && break
  [ "$phase" = "Error" ] && openshell sandbox get pilot && break
  sleep 2
done
```

If the sandbox enters `Error` with `create readiness directory
/run/openshell: Permission denied`, the gateway config still points at the
released supervisor image; rewrite it with the derived image from step 2 and
recreate the sandbox.

## 8. Stage the target repository and run a backport

The sandbox can reach only the model endpoint, so upload a bare copy of the
origin repository and repoint `origin` at it instead of fetching from a
remote host. Upload the target clone and the bare origin (both with
`--no-git-ignore` so their git metadata survives), set the origin URL to the
uploaded bare repo, and upload the case and model profiles. The commands
below assume the clone directory is named `work` and the bare repository is
named `origin.git`:

```sh
export XDG_CONFIG_HOME="$CLI" XDG_STATE_HOME="$STATE"

openshell sandbox exec -n pilot --workdir /workspace --no-login-shell -- \
  mkdir -p /workspace/pilot

openshell sandbox upload pilot /path/to/work-clone /workspace --no-git-ignore
openshell sandbox upload pilot /path/to/origin.git /workspace --no-git-ignore
openshell sandbox upload pilot case.yaml /workspace/pilot/case.yaml
openshell sandbox upload pilot models.yaml /workspace/pilot/models.yaml

openshell sandbox exec -n pilot --workdir /workspace/work --no-login-shell -- \
  env PATH=/opt/amalgamator/.venv/bin:/usr/local/bin:/usr/bin:/bin \
  git remote set-url origin /workspace/origin.git
openshell sandbox exec -n pilot --workdir /workspace/work --no-login-shell -- \
  env PATH=/opt/amalgamator/.venv/bin:/usr/local/bin:/usr/bin:/bin \
  git fetch origin
```

Write `case.yaml` exactly as in the
[backport pipeline guide](../backporting/backporting.md). Inside the sandbox,
`repository.source_path` must point at `/workspace/work` (or wherever you
uploaded the clone) and `workdir` at a fresh location, e.g.
`/workspace/run-work`.

### Probe the model path first

Before running the pipeline, confirm the placeholder key reaches the
workload, the OpenShell CA is in the process trust store, and the endpoint
accepts the injected token. Save this as `probe.py`:

```python
import os

import litellm

model = os.environ["MODEL_NAME"]
api_base = os.environ["MODEL_API_BASE"]

print("has_key", bool(os.environ.get("OPENAI_API_KEY")))
print("ssl_cert", os.environ.get("SSL_CERT_FILE"))

resp = litellm.completion(
    model=f"openai/{model}",
    api_base=api_base,
    messages=[{"role": "user", "content": "Reply with exactly OK"}],
    max_tokens=16,
)

print("content", resp.choices[0].message.content)
```

Upload it with the other files
(`openshell sandbox upload pilot probe.py /workspace/pilot/probe.py`), then
run it with the workload's environment (`MODEL_NAME` without the `openai/`
prefix, `LITELLM_LOCAL_MODEL_COST_MAP=True` so LiteLLM does not try to fetch
its cost map, which the network policy denies):

```sh
openshell sandbox exec -n pilot --workdir /workspace/pilot --no-login-shell \
  --timeout 120 \
  --env PATH=/opt/amalgamator/.venv/bin:/usr/local/bin:/usr/bin:/bin \
  --env HOME=/home/sandbox \
  --env MODEL_NAME="your-model-id" \
  --env MODEL_API_BASE="https://your-endpoint.example.com/v1" \
  --env LITELLM_LOCAL_MODEL_COST_MAP=True \
  -- /opt/amalgamator/.venv/bin/python /workspace/pilot/probe.py
```

Expected: `has_key True`, an OpenShell CA path under
`/run/openshell-supervisor-ca/`, and a short OK reply. If the probe returns
401/403, re-check the provider host, `auth_style: bearer`, and the key
(`openshell provider get model`); if the pipeline later stalls retrying the
model, it is almost always this, or `LITELLM_LOCAL_MODEL_COST_MAP`.

### Run the pipeline

```sh
openshell sandbox exec -n pilot --workdir /workspace/pilot --no-login-shell \
  --timeout 1200 \
  --env PATH=/opt/amalgamator/.venv/bin:/usr/local/bin:/usr/bin:/bin \
  --env HOME=/home/sandbox \
  --env PYTHONPATH=/opt/amalgamator \
  --env PYTHONDONTWRITEBYTECODE=1 \
  --env LITELLM_LOCAL_MODEL_COST_MAP=True \
  -- /opt/amalgamator/.venv/bin/python -m auto_bug_fix.run_bug_fix \
       /workspace/pilot/case.yaml --models /workspace/pilot/models.yaml
```

A minimal one-file fix was observed completing with one model query (~40k
tokens) and a clean cherry-pick. Token use and wall time scale with the fix's
size, the age of the target branch, and the model.

## 9. Download and review the results

```sh
openshell sandbox download pilot /workspace/pilot/runs ./runs
find ./runs -maxdepth 3 -type f | sort
sed -n '1,80p' $(find ./runs -name dossier_human.md | head -1)
cat $(find ./runs -name candidate.patch | head -1)
```

`dossier_human.md` is the review view; `candidate.patch` is the change to
review and cherry-pick by hand.

## 10. Cleanup

The gateway database holds the real provider key. Remove the state and CLI
directories when finished:

```sh
export XDG_CONFIG_HOME="$CLI" XDG_STATE_HOME="$STATE"
sandbox_id="$(openshell sandbox get pilot 2>/dev/null | awk '/Id:/{print $2}')"
openshell sandbox delete pilot || true
kill "$(cat "$STATE/gateway.pid")" 2>/dev/null || true
rm -rf "$STATE" "$CLI"

# Remove containers only for this sandbox; do not touch other sandboxes.
if [ -n "$sandbox_id" ]; then
  podman rm -f $(podman ps -a --format '{{.ID}} {{.Names}}' |
    awk -v id="$sandbox_id" 'index($0,id) {print $1}') 2>/dev/null || true
fi
```

## Troubleshooting

| Symptom | Action |
|---|---|
| `create readiness directory /run/openshell: Permission denied` | Gateway config points at the released supervisor image. Use the derived image from step 2. |
| `SSH server failed during startup: Operation not permitted` | The supervisor cannot `chmod` `/run/openshell` because it does not own it. Rebuild/point at the derived image with matching UID. |
| `openshell sandbox create` never returns | It attaches to the `sleep infinity` main process. Background it and wait for `Ready`. |
| `401`/`403` from the model | Check provider host, `auth_style: bearer`, key; `openshell provider get model`; the workload sees only the placeholder. |
| TLS error on model call | Endpoint host/port mismatch with the provider profile; the OpenShell CA is injected via `SSL_CERT_FILE`. |
| LiteLLM retries cost map downloads | `LITELLM_LOCAL_MODEL_COST_MAP=True`. |
| `ModuleNotFoundError: auto_bug_fix` | `PYTHONPATH=/opt/amalgamator`; the project is not installed as a package. |
| Landlock startup failure | Kernel without Landlock ABI 3; do not switch `hard_requirement` to `best_effort` silently. |
| `git fetch` fails in the sandbox | Upload `origin.git` and point `origin` at `/workspace/origin.git`; use `--no-git-ignore` on upload. |

## Related guides

- [Backport pipeline](../backporting/backporting.md) — `case.yaml` schema and
  phases
- [Authentication and models](../authentication.md) — providers and
  `models.yaml`
- [Artifacts and outputs](../reference/artifacts.md) — what a run writes
- [FAQ and troubleshooting](../reference/faq.md) — common failures
