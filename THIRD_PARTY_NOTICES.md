# Third-party components and access

Apache-2.0 covers participant-authored code and documentation. External
components retain their own terms.

- **Python / Debian image:** pulled by digest in `Dockerfile`. See the
  [Docker Official Image source](https://github.com/docker-library/python),
  [Python license](https://docs.python.org/3/license.html), and package copyright
  notices in the image.
- **Official Track 4 kit:** clone the revision in `release/image.json`. Read its
  [license](https://github.com/Agenthon-2026/track4-analysis-public/blob/c15e79d913fdb8d1670f944bd28c5f292312169b/LICENSE),
  [data terms](https://github.com/Agenthon-2026/track4-analysis-public/blob/c15e79d913fdb8d1670f944bd28c5f292312169b/DATA-LICENSE.md),
  and each unit's manifest. No organizer data or code is vendored here.
- **Shared toolkit / schema:** optional external validation input. Read its
  [license](https://github.com/Agenthon-2026/Agenthon2026-public/blob/03c50a0036aaf72675d353aef4c7c01ca86d1fcf/LICENSE).
- **NVIDIA Nemotron:** external API or separately acquired weights. The
  [official FP8 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8)
  supplies acquisition, licensing, and serving instructions; the
  [publisher catalog](https://catalog.ngc.nvidia.com/orgs/nim/nvidia/models/nemotron-3-super-120b-a12b)
  lists the `rl-030326-fp8` variant. No weights or model license grant are included here.
- **jsonschema:** optional MIT-licensed validation dependency, installed
  separately; see [upstream](https://github.com/python-jsonschema/jsonschema).

Use organizer access only when authorized, or obtain the model from its
publisher/an authorized provider under applicable terms. Supply tasks and
evidence you have permission to use. A current service alias does not establish
that its weights or serving stack equal the Final snapshot.

Historical calibration sources are disclosed in `ARTIFACT_PROVENANCE.md`.
They are not redistributed and this repository grants no rights over their data.
