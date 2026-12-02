# Release notes

## v0.2.2 — 2026-12-02

稳定版源码更新，包含已完成现场验收的训练与调优维护改动。

### Changes

- Support consistent dataset class definitions from `data.yaml` or `classes.txt`, with conflict detection and dataset auditing aligned to the pinned Ultralytics 8.3.253 rules.
- Preserve fixed, traceable training subsets for HPO and LLM tuning while retaining the complete validation set. Submit the selected HPO ratio rather than falling back to a default.
- Improve HPO formal-training condition confirmation, result downloads, run ownership, cancellation, refresh recovery and stale-response isolation.
- Start dataset browsing at the mounted Home root, provide Home navigation and preserve the prior selection on cancel.
- Bind early-stop analysis to the same run's actual CSV and planned arguments; a completed 10/10-epoch run is not reported as stopping early.
- Escape project fields and align LLM decision examples with the existing three-parameter limit. Preserve the decision-validation guardrails.
- Update Docker delivery support for RTX 5090 with CUDA 12.8 and persistent, read-only dataset mounts.

### Validation

The accepted field build passed 4160 tests, with 4 skips and 7 existing PCA warnings. The release checkout is revalidated before publication. Python environment: `auto_tune`, Python 3.10.18.

Field user acceptance covered HPO, ordinary training, LLM tuning, final analysis display, PT downloads, Home browsing and unattended recovery after a full server reboot. This is functional acceptance, not a guarantee of accuracy gains, long-term performance or every target installation.

### Operational boundaries

- Subsets accelerate exploration; comparing them with a full-data baseline does not isolate tuning gains. Validate final performance under matching conditions or with full data.
- The existing automatic loop stops after one iteration without improvement over the best composite score. The configured iteration count is an upper limit, not a promise to use every slot.
- LLM narrative consistency, manual selection of other snapshots for ordinary training and support for declared-but-absent classes remain follow-up improvements.
- This release publishes source only. It does not publish a new GHCR image, offline archive, customer configuration, credentials, dataset or trained weight.
- Existing approved README screenshots and public DOCX manuals are retained as historical references. Current differences are described in the README; no customer screenshots were added.
- Previously generated reports and immutable snapshots are not rewritten during an upgrade. Back up state and preserve the existing Compose project, mounts and credential volume.

### 中文验收摘要

本轮核心功能及部署恢复已由现场使用者确认通过，可以作为稳定版供客户试用。部分分析文字准确性纳入后续优化；不把子集降分或正常无提升停止当作软件异常。公开仓库不包含内部现场记录、账户、模型和交付镜像。
