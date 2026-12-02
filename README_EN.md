# Auto LabelTrain: YOLO Data Analysis, Training Diagnosis, and Auto-Tuning

[中文](README.md) | [English](README_EN.md)

> **Stable source update: Auto-Tune Studio `v0.2.2` (2 December 2026)**
>
> This release updates source code, not the public GHCR image. Build this source checkout or use the separately delivered accepted image; the older GHCR 0.2.1 image does not contain these changes. See [release notes](CHANGELOG.md). The Windows ZIP is available only for private evaluation from Aika and is not published as a public download. The first installation and first training run require network access; use a working VPN where direct access is restricted.

- [Installation Manual (English DOCX)](docs/Auto-Tune-Installation-Manual.docx)
- [User Manual (English DOCX)](docs/Auto-Tune-User-Manual.docx)

Auto LabelTrain is a local web tool for YOLO operators. It brings dataset quality checks, YOLO training, result diagnosis, LLM-assisted hyperparameter suggestions, safety guardrails, training audits, and experiment history into one interface.

The current version helps teams answer practical questions:

- Does the dataset contain missing labels, class imbalance, blurry images, or abnormal boxes?
- Is a YOLO run overfitting, underfitting, plateauing, or stopping too early?
- Are LLM-suggested hyperparameters safe, and what command was actually executed?
- Can manual training and auto-tuning results be compared and traced in one place?

> Current field acceptance: Ubuntu 22.04, RTX 5090, Python 3.10, CUDA 12.8 / PyTorch cu128 and Ultralytics 8.3.253 detection. Windows packages retain their previous acceptance scope and were not repackaged in this release. CPU training, YOLO11/26, additional vision tasks, and model-structure adjustment are outside this release.

## Workflow

```mermaid
flowchart LR
    A[Select dataset directory] --> B[Module A<br/>Dataset quality analysis]
    B --> C[Manual YOLO training]
    C --> D[Module B<br/>Diagnosis and KPIs]
    D --> E{Run auto-tuning?}
    E -- No --> F[Unified experiment history]
    E -- Yes --> G[Module C<br/>LLM hyperparameter suggestion]
    G --> H[Schema + allowlist + Guardrails]
    H --> I[Short probe and full training]
    I --> J[Audit record<br/>before / after / delta]
    J --> F
```

## Interface Examples

These screenshots help operators understand the core workflow. Interface details may evolve between releases.

### Studio Home

![Auto-Tune Studio home](img/v0.2-01-studio-home.png)

### FP32 ONNX Export

![FP32 ONNX export](img/v0.2-02-onnx-export.png)

### HPO Ranking

![HPO ranking](img/v0.2-03-hpo-ranking.png)

### LLM Tuning

![LLM tuning](img/v0.2-04-llm-tuning.png)

### Training History

![Training history](img/v0.2-05-training-history.png)

## Current Capabilities

### Dataset Analysis (Module A)

- Blur, exposure, and signal-to-noise checks
- Label coverage, class distribution, and long-tail analysis
- Bounding-box size, position, overlap, and anomaly analysis
- Image feature clustering and dataset quality scoring
- Direct dataset directory selection through the folder browser

### Training Diagnosis (Module B)

- Parses `results.csv` and `args.yaml`
- Extracts mAP50, mAP50-95, Precision, Recall, and best epoch
- Detects overfitting, underfitting, plateaus, NaN values, and early-stopping issues
- Optional DeepSeek text diagnosis and Qwen-VL visual analysis
- Automatically creates a structured Module B report

### Auto-Tuning (Module C)

- Aggregates dataset and training facts
- Limits LLM suggestions to supported hyperparameters
- Validates candidates with a Schema, parameter allowlist, and Guardrails
- Audits the exact command before launching that same command
- Uses a short-epoch probe to continue, retry, or abort
- Stores the baseline, actual parameters, results, and metric deltas

### Unified Training History

- Manual training and auto-tuning share one finalization and KPI definition
- Filters by source, training status, and analysis status
- Shows four KPIs, configured/completed/best epochs, and key parameters
- Adds AI decisions, Guardrails, and audit links for tuning runs
- Uses atomic JSON writes and idempotent updates with stable `run_id` values

## Prerequisites

Runtime requirements:

- Docker Desktop Linux Engine with NVIDIA GPU container support, or a controlled Python 3.10 GPU source environment
- NVIDIA GPU with a compatible driver; CPU training fallback is not supported
- A YOLO-format dataset
- Optional DeepSeek and Qwen-VL API keys
- Keep the network available during the first Windows or Docker installation and the first training run. Use a working VPN where direct access is restricted so Ultralytics can download first-use weights. LLM analysis and tuning require continued access to the external API.

Select a dataset directory with `data.yaml` or a `classes.txt` mapping matching its label IDs; if both exist they must agree. A model may be specified by an Ultralytics name such as `yolov8n.pt`. Ultralytics may download weights on first use, or you can configure a local model path.

## Installation

### Option 1: Docker GPU (recommended)

Build the current source checkout for this release:

```powershell
docker build -t auto-tune:local .
docker compose up -d --no-build
```

The older GHCR 0.2.1 image is not this release. A new public container image is not published as part of this source update. For an offline delivery, use the supplied checksums, image and deployment instructions. Preserve the existing Compose project, mounts and credential volume during upgrades.

`compose.delivery.yaml` requires the separately delivered `auto-tune:site-repairs-20261201` image and starts manually by default. An accepted field deployment retains its own restart override; source builds use `compose.yaml` above.

### Tuning conditions

HPO defaults to 5 trials, 25 epochs each and a 50% training subset; LLM tuning defaults to 100%. Only training data is sampled; validation stays complete. Subsets reduce exploration cost, and comparisons against a full-data baseline do not isolate hyperparameter effects. Confirm final results under matching or full-data conditions.

LLM tuning can change at most three parameters per iteration. Automatic looping stops after one iteration without improvement over the best score; the iteration budget is an upper limit. Auto-detection selects the first run from the most recent valid training analysis report. Check the selected run after analysis completes.

Declared classes without training examples can block subset HPO; compatibility is a follow-up item. Existing DOCX manuals and screenshots remain historical references; this README and the release notes describe current differences.

### Option 2: Run from Source

Developers may clone this repository and create the complete Conda GPU environment:

```powershell
conda env create -f environment.yml
conda activate auto_tune
python -m auto_tune.main
```

Python 3.10/venv users may use the commands below. Install CUDA PyTorch from the official CUDA 12.1 wheel index first, then install the locked project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1 torchvision==0.20.1
python -m pip install -r requirements.txt
python -m auto_tune.main
```

Both source paths require a compatible NVIDIA GPU. They are developer workflows rather than one-click end-user installers, and must not fall back to CPU training.

### Option 3: Windows ZIP (private evaluation)

The Windows ZIP delivery has passed acceptance testing but is not published as a public download. Contact Aika for the matching package and SHA-256 information when a private evaluation on a Windows GPU workstation is required, then follow the English Installation Manual. Runtime dependencies are bundled, but the first training run may still download an Ultralytics AMP-check weight, so first use requires network access.

The default service URL for every installation method is:

```text
http://127.0.0.1:8000/
```

## Configuration

Copy the safe configuration template:

```powershell
Copy-Item auto_tune\config.template.yaml auto_tune\config.yaml
```

Review at least these fields:

```yaml
project:
  name: your-project
  data_yaml: path/to/data.yaml
  model: yolov8n.pt

training:
  default_epochs: 100
  imgsz: 640
  batch: 16
  workers: 4

llm:
  enabled: false
  provider: deepseek
  credential_ref: AutoTuneStudio/text/deepseek

vision:
  enabled: false
  provider: qwen
  credential_ref: AutoTuneStudio/vision/qwen
```

API keys are not stored in YAML. Save them through AI Service Settings into Windows Credential Manager, or provide the read-only environment variables `AUTO_TUNE_TEXT_API_KEY` / `AUTO_TUNE_VISION_API_KEY`. Without keys, disable `llm.enabled` and `vision.enabled`; local metric analysis and manual training remain available.

> `auto_tune/config.yaml` may contain local paths but must not contain API keys and remains excluded from GitHub. Never place real API keys in README files, Issues, logs, scripts, or screenshots.

## Operator Guide

### 1. Start the UI

```powershell
conda activate auto_tune
python -m auto_tune.main
```

Open `http://127.0.0.1:8000/`. The interface contains Project Overview, Dataset Report, Smart Analysis, Training Monitor, and History.

### 2. Select and Analyze a Dataset

1. Open Dataset Report or Smart Analysis.
2. Use the folder browser to select a dataset directory accessible to the server.
3. Confirm that the directory contains YOLO data and `data.yaml`.
4. Start analysis and inspect label coverage, class distribution, image quality, and bounding-box issues.
5. Resolve high-severity issues before formal training.

Directory selection is the recommended workflow. ZIP upload remains only for compatibility and is not the primary ingestion path.

### 3. Start Manual Training

1. Confirm `data.yaml`, model, epochs, batch size, and image size in project settings.
2. Open Training Monitor.
3. Start training and watch the SSE log stream.
4. After completion, review mAP50, mAP50-95, Precision, Recall, and epoch information.
5. Module B automatically creates a report and writes the run to unified experiment history.

If training succeeds but result analysis fails, the UI keeps training status and analysis status separate instead of incorrectly marking the training as failed.

### 4. Review Training Diagnosis

The report analyzes loss curves, metric curves, early stopping, and common training issues. When LLM and vision providers are enabled, it can also add text diagnosis and visual analysis of items such as the confusion matrix.

To avoid API calls, keep:

```yaml
llm:
  enabled: false
vision:
  enabled: false
```

### 5. Start Auto-Tuning

1. Complete at least one usable reference training run.
2. Open Smart Analysis and select auto-tuning.
3. Review the LLM diagnosis and suggested parameters.
4. Check whether Guardrails accepted, clamped, or rejected the candidates.
5. Start the short probe; a successful probe continues into full training.
6. Compare before, after, and metric delta in run history.

Auto-tuning never executes arbitrary LLM output directly. Unknown parameters, invalid types, out-of-range values, and unsupported combinations are blocked before training starts.

### 6. Review Audit Records

An auto-tuning history entry provides an audit link. The audit contains:

- Raw LLM response and diagnosis
- Candidate hyperparameters and Guardrail results
- Parameters actually written for training
- The exact executed command array
- Reference metrics, post-training metrics, and deltas
- Probe decisions and structured errors

Decision failure, Guardrail rejection, preflight failure, or audit persistence failure is fatal and does not launch YOLO training.

### 7. Use Unified Training History

Open History to:

- Filter manual training and auto-tuning runs
- Filter completed, failed, or cancelled runs
- Review four KPIs and epoch information
- Review key parameters and Module B reports
- Review tuning decisions, Guardrails, and audit records
- Export unified experiment history as JSON

## Testing

Windows shortcut:

```powershell
.\run_tests.bat
```

Or run:

```powershell
conda activate auto_tune
python -m pytest auto_tune\tests -q -p no:cacheprovider
```

Current verified result:

```text
160 passed, 2 warnings
```

The two warnings come from existing sklearn PCA boundary-data tests and are unrelated to training finalization or auditing.

## Troubleshooting

### The UI Is Not Reachable

- Confirm that the server process is still running.
- Check whether port `8000` is already in use.
- Review terminal output or service logs under `log/`.

### Dataset or Training Directory Is Not Found

- Configure an absolute path to `data.yaml`.
- Confirm that the current Windows user can read the directory.
- Confirm that a training directory contains `args.yaml` and `results.csv`.

### CUDA or GPU Memory Error

- Reduce `batch` and `imgsz`.
- Use a smaller model such as `yolov8n.pt`.
- Verify that PyTorch, CUDA, and the GPU driver are compatible.

### LLM Request Fails

- Check the API key, endpoint, and network connection.
- Disable `llm.enabled` / `vision.enabled` and verify local analysis and training first.
- A failed LLM decision stops auto-tuning instead of bypassing safety checks.

### History or Audit Cannot Be Written

- Check write permissions and available disk space for `log/`.
- The system uses a temporary file plus `os.replace` for atomic writes, so a failed write does not replace an existing record with a partially written file.

## Project Structure

```text
auto_tune/
├── main.py                         # Unified entry point
├── config.template.yaml            # Safe configuration template
├── modules/
│   ├── dataset_analyzer/            # Module A: dataset analysis
│   ├── train_analyzer/              # Module B: diagnosis and shared finalization
│   └── agent_engine/                # Module C: decisions, Guardrails, execution, probe, audit
├── ui/
│   ├── app.py                       # FastAPI backend
│   └── templates/single_page.html   # Single-page operator UI
└── tests/                            # Automated tests

docs/                                # Public roadmap, installation manual, and operator manual
start_app.bat                         # Windows launcher
run_tests.bat                         # Windows test launcher
environment.yml                       # Conda environment
```

## Current Limitations

- The current deployment is local, single-user, and single-machine.
- YOLOv8 detection is the currently stable task.
- JSON files remain the primary persistence layer; no database is connected.
- Training queues, multi-user isolation, concurrent GPU scheduling, and restart recovery are not available.
- Linux migration remains planned.
- YOLO11/26, classification, segmentation, and OBB have not completed full-pipeline validation.
- The current LLM changes hyperparameters only; it does not modify the model network structure.

## Roadmap

Planned stages:

1. Local foundation: YOLO11/26 and task/version framework, Linux migration, and directory-analysis improvements.
2. Online platform: user accounts, data isolation, database, training queue, and GPU scheduling.
3. Task expansion: segmentation, OBB, classification, and legacy YOLOv5 support.
4. Research platform: model-structure parsing, constrained template combinations, and structure-adjustment experiments.
5. Optional integration: decoupled collaboration with CVAT.

Detailed documents:

- [Roadmap and Implementation Assessment (Chinese DOCX)](docs/Auto-Tune%E5%90%8E%E7%BB%AD%E7%A0%94%E5%8F%91%E8%B7%AF%E7%BA%BF%E4%B8%8E%E5%AE%9E%E6%96%BD%E8%AF%84%E4%BC%B0_%E7%A0%94%E5%8F%91%E6%89%A7%E8%A1%8C%E7%89%88.docx)
- [Installation Manual (Chinese DOCX)](docs/Auto-Tune%E8%BD%AF%E4%BB%B6%E5%AE%89%E8%A3%85%E6%89%8B%E5%86%8C.docx)
- [Operator Manual (Chinese DOCX)](docs/Auto-Tune%E8%BD%AF%E4%BB%B6%E6%93%8D%E4%BD%9C%E6%89%8B%E5%86%8C.docx)

## GitHub Safety Boundary

The repository should contain source code, tests, configuration templates, and documentation only. Do not commit:

- `auto_tune/config.yaml`
- API keys, tokens, or local secret files
- Datasets and annotations
- `.pt` model weights
- `detect/`, `runs/`, or training artifacts
- `log/`, audit records, or experiment history
- Packages, caches, or temporary rendered files

Before the first publish, review `.gitignore` and the staged file list to prevent local data or secrets from reaching the remote repository.
