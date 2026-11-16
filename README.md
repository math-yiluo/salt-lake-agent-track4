# Salt Lake Agent — Agenthon 2026 Track 4

The final **Salt-Lake-Agent** submission for **Track 4: Explainability**, awarded
**1st place** in Agenthon 2026. This repository contains the participant-authored
code, prompts, and fitted constants for running the winning method. The agent
uses only the Python standard library; the reference image contains Python 3.13.18.

- [Competition and results](https://www.agenthon.net/#leaderboard)
- [Official Track 4 kit](https://github.com/Agenthon-2026/track4-analysis-public)
- [Final image on Docker Hub](https://hub.docker.com/r/lawngaingai/t4-agent)
- [Artifact provenance](ARTIFACT_PROVENANCE.md)

## Final artifact

```text
docker.io/lawngaingai/t4-agent@sha256:129bd0011bbe65a48c4dd9ae309445dd5ae26d65e4cc9deb0758e231ab0e5b02
```

This OCI index is referenced by the submitted ZIP and runs on `linux/amd64`.
All 12 files under `t4agent/` match the image's sources byte for byte.
[`release/`](release/) records image identity, model disclosure, and source hashes.
The Dockerfile pins the base resolved by the Final build. Build timestamps and
provenance can change a rebuilt image's digest; use the reference above for the
exact submitted container.

## Quick start

Use Docker with Linux containers. Run these Bash commands from the repository
root (Linux, macOS, or WSL). The Python tools also run from PowerShell.

```bash
docker pull --platform linux/amd64 \
  docker.io/lawngaingai/t4-agent@sha256:129bd0011bbe65a48c4dd9ae309445dd5ae26d65e4cc9deb0758e231ab0e5b02

docker build --platform linux/amd64 -t salt-lake-agent-track4:final .
python tools/verify_release.py --image salt-lake-agent-track4:final

mkdir -p third_party
git clone https://github.com/Agenthon-2026/track4-analysis-public.git third_party/track4
git -C third_party/track4 checkout c15e79d913fdb8d1670f944bd28c5f292312169b
python tools/smoke_test.py --units third_party/track4/units \
  --image salt-lake-agent-track4:final
```

The smoke check runs every public unit with networking disabled, a read-only
root, and a non-root user. It checks fallback outputs, entity rosters, intervals,
and exact dated citations. Full inference requires the model service below.

Each input unit contains `task.json`, `manifest.json`, `card.toml`, and `corpus/`;
mount the whole directory. Obtain inputs from the official kit and observe its
license and each manifest's terms. Upstream commits in `release/image.json`
identify the participant's public snapshots, not the private Final scorer.

## Model-enabled inference

The Final model is `nvidia/nemotron-3-super-120b-a12b`, model/tokenizer revision
`rl-030326-fp8`, with training cutoff `unpublished`.

For authorized organizer access, follow the
[House-model contract](https://github.com/Agenthon-2026/Agenthon2026-public/blob/03c50a0036aaf72675d353aef4c7c01ca86d1fcf/docs/HOUSE-MODEL.md)
and use its injected model and proxy variables unchanged. Post-event public
access to the House endpoint is not assumed.

For independent reproduction, obtain the FP8 model under the publisher's terms
and follow its [serving instructions](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8),
or use an authorized service with an identifiable snapshot. The
[publisher catalog](https://catalog.ngc.nvidia.com/orgs/nim/nvidia/models/nemotron-3-super-120b-a12b)
lists the disclosed revision. Record weights revision, serving software,
precision, and hardware; hosting the model requires separate accelerator
resources. No weights or credentials are included here.

Copy `.env.example` to `.env` and configure `MODEL_ENDPOINT`, `MODEL_NAME`, and
`MODEL_TOKEN` for your service. The endpoint may be an origin or end in `/v1`;
the client posts to `/v1/chat/completions`. Leave `T4_*` overrides unset to use
the Final method. The default seed is `QFBENCH_SEED=20261025`.

```bash
cp .env.example .env
# Edit .env with your authorized service's endpoint, model alias, and token.
mkdir -p outputs/example
chmod a+rwx outputs/example
docker run --rm --platform linux/amd64 --read-only \
  --user 65534:65534 --pids-limit 256 \
  --tmpfs /tmp:size=64m,noexec,nosuid,nodev \
  --add-host host.docker.internal:host-gateway \
  --env-file .env \
  --mount "type=bind,src=$(pwd)/third_party/track4/units/t4-EXAMPLE-eps-beat,dst=/input,readonly" \
  --mount "type=bind,src=$(pwd)/outputs/example,dst=/output" \
  salt-lake-agent-track4:final analyze \
  --task /input/task.json --corpus /input/corpus --out /output/answer.json
```

The example supports a local service at `host.docker.internal`; for a remote
service set its actual origin in `.env`. Organizer allocations also require
their supplied proxy environment and designated network. Never commit credentials.
Check stderr for successful ensemble calls: exit code zero can also mean the
agent retained a fallback checkpoint after model failures.

For source execution with the same environment configured:

```bash
python -B -m t4agent analyze --task /path/to/unit/task.json \
  --corpus /path/to/unit/corpus --out /path/to/output/answer.json
```

## Validation

```bash
python tools/verify_release.py
python tools/verify_release.py --registry
python tools/verify_release.py --image salt-lake-agent-track4:final
```

`--registry` verifies the submitted manifest chain, every runnable layer, and
runtime sources using anonymous Docker Hub access (about 43 MB). If you possess
the original private ZIP, `--submission-zip /path/to/submission.zip` also checks
its hash and image descriptor without reading the authentication proof.

For optional validation against the official answer schema:

```bash
git clone https://github.com/Agenthon-2026/Agenthon2026-public.git third_party/toolkit
git -C third_party/toolkit checkout 03c50a0036aaf72675d353aef4c7c01ca86d1fcf
python -m pip install -r requirements-validation.txt
python tools/smoke_test.py --units third_party/track4/units \
  --image salt-lake-agent-track4:final \
  --schema third_party/toolkit/common/qfbench2_common/schemas/analysis.schema.json
```

These tools make no live model calls. They do not run the private Final scorer
or reasoning judge.

## Method

1. Load task, manifest, and corpus. Select dated, pre-cutoff evidence bound to
   each entity or explicitly shared.
2. Write an atomic fallback answer, then retrieve verbatim passages with BM25.
3. Query up to five ensemble members in batches of at most 12 entities, with
   thinking disabled. Aggregate numeric forecasts; combine classification votes
   with distribution-implied label probabilities.
4. Set intervals using model uncertainty, a historical-move floor, and the
   published calibration constants. Apply carry-forward shrinkage to the
   configured regression family.
5. Attach exact corpus spans and optional task-row citations. Generate up to
   three structured reasons and validate their premises against the corpus.

Defaults allow 24 admitted model requests, at most 4,000 output tokens per
request, and up to eight parallel calls. The soft deadline is
`max(60, min(0.5 * timeout, timeout - 200))` seconds; the watchdog defaults to
450 seconds and is additionally capped at `0.8 * timeout`. Budget handling,
sanitation, and fallbacks are included unchanged.

## Contents

| Path | Purpose |
| --- | --- |
| `t4agent/` | Unmodified Final runtime, prompts, and fitted constants |
| `Dockerfile` | Build with the original resolved Python base |
| `release/` | Image references and runtime source checksums |
| `tools/verify_release.py` | Verify local, original-ZIP, image, and registry identity |
| `tools/smoke_test.py` | Portable offline checks; optional official schema validation |
| `ARTIFACT_PROVENANCE.md` | Origin and use of the fixed calibration artifact |

Historical experiments, authentication artifacts, generated answers, datasets,
and weights are excluded. The fixed numerical artifact is included; inference
does not require recalibration.

## Reproducibility scope

This package reproduces the method and submitted runtime. The organizers'
held-out Final inputs, labels, model serving state, and judging infrastructure
are not included. Public examples and offline checks cannot reproduce the Final
leaderboard score. Model outputs can vary with serving implementation and sampling.

## License

Participant-authored code and documentation use [Apache-2.0](LICENSE), matching
the Final descriptor. It is an [OSI-approved license](https://opensource.org/license/apache-2-0).
See [third-party notices](THIRD_PARTY_NOTICES.md) for external components.
