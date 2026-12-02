# Auto LabelTrain：YOLO 数据分析、训练诊断与自动调优

[中文](README.md) | [English](README_EN.md)

> [!IMPORTANT]
> **稳定版源码更新：Auto-Tune Studio `v0.2.2`（2026-12-02）**
> 本次更新包含数据审核、固定训练子集、HPO 与大模型调优、Home 目录浏览及训练分析修复。Ubuntu 22.04 / RTX 5090 现场核心流程、下载和整机重启恢复已完成验收。详见 [版本说明](CHANGELOG.md)。
>
> - [后续研发路线与实施评估（DOCX）](docs/Auto-Tune后续研发路线与实施评估_研发执行版.docx)
> - [软件安装手册（DOCX）](docs/Auto-Tune软件安装手册.docx)
> - [软件操作手册（DOCX）](docs/Auto-Tune软件操作手册.docx)
>
> 本次发布更新 GitHub 源码，不自动发布新的 GHCR 镜像；请从本次源码构建，或使用另行交付的已验收镜像。旧 GHCR 0.2.1 不含本次修复。Windows ZIP 仅供线下试用，不上传公开仓库；需要时请联系艾卡获取。Windows 与 Docker 首次安装、首次训练需要网络，受限网络请使用 VPN。

Auto LabelTrain 是一个面向 YOLO 操作人员的本地 Web 工具。它把数据集质量检查、YOLO 训练、训练结果诊断、LLM 超参数建议、安全护栏、训练审计和实验历史整合在同一套界面中。

当前版本适合希望快速回答以下问题的团队：

- 数据集是否存在漏标、类别不平衡、模糊或异常框？
- 一次 YOLO 训练是否过拟合、欠拟合、停滞或过早停止？
- LLM 建议的超参数是否安全，实际训练使用了什么命令？
- 普通训练和自动调优的结果能否在同一处比较和追溯？

> 本次现场验证环境：Ubuntu 22.04、RTX 5090、CUDA 12.8 / PyTorch cu128，Python 3.10、Ultralytics 8.3.253 detection；Windows 线下包属于先前验收范围，本次未重新打包。YOLO11/26、其他视觉任务和模型结构自调整不在本版本范围内。

## 工作流程

```mermaid
flowchart LR
    A[选择数据集目录] --> B[Module A<br/>数据质量分析]
    B --> C[普通 YOLO 训练]
    C --> D[Module B<br/>训练诊断与 KPI]
    D --> E{是否自动调优}
    E -- 否 --> F[统一实验历史]
    E -- 是 --> G[Module C<br/>LLM 超参数建议]
    G --> H[Schema + 白名单 + Guardrails]
    H --> I[短探针与完整训练]
    I --> J[审计记录<br/>before / after / delta]
    J --> F
```

## 界面示例

以下截图为 v0.2 系列最终界面演示。0.2.2 未替换已批准的截图集；更完整的操作步骤和安装截图请查看顶部链接的安装手册与操作手册。

### Studio 首页

![Auto-Tune Studio v0.2.0 首页](img/v0.2-01-studio-home.png)

### 模型库与 ONNX 导出

![受控模型库与 FP32 ONNX 导出](img/v0.2-02-onnx-export.png)

### HPO 排名与最佳参数

![HPO 排名与最佳参数正式训练](img/v0.2-03-hpo-ranking.png)

### LLM 调优建议

![LLM 调优建议与参数变化](img/v0.2-04-llm-tuning.png)

### 统一训练历史

![普通训练与自动调优的统一历史](img/v0.2-05-training-history.png)

## 当前可用能力

### 数据集分析（Module A）

- 图像模糊、曝光和信噪比检查
- 标注覆盖率、类别分布和长尾分析
- bbox 大小、位置、重叠和异常框分析
- 图像特征聚类与数据质量评分
- 通过文件夹浏览器直接选择数据集目录

### 训练结果诊断（Module B）

- 解析 `results.csv` 和 `args.yaml`
- 提取 mAP50、mAP50-95、Precision、Recall 和 best epoch
- 检测过拟合、欠拟合、训练停滞、NaN 和 Early Stopping 问题
- 可选 DeepSeek 文本诊断和 Qwen-VL 视觉分析
- 自动生成结构化 Module B 报告

### 自动调优（Module C）

- 聚合数据集和训练诊断事实
- 让 LLM 只建议当前版本允许的超参数
- 使用 Schema、参数白名单和 Guardrails 校验候选值
- 先记录精确命令，再以同一命令启动训练
- 使用短 epoch 探针决定继续、重试或终止
- 保存基线、实际参数、训练结果和指标差值

### HPO 与模型交付

- Optuna HPO 研究、试验排名、恢复与最佳参数正式训练
- HPO 和 LLM 调优均强制使用已探测到的 NVIDIA GPU，不提供 CPU 训练降级
- 受控模型库与 FP32 ONNX 导出、结构校验和 ONNX Runtime 最小推理

### 统一训练历史

- 普通训练与自动调优共享同一套训练收尾和 KPI 口径
- 按来源、训练状态和分析状态筛选
- 展示四项 KPI、configured/completed/best epoch 和主要参数
- 自动调优详情额外展示 AI 决策、安全护栏和审计入口
- 历史使用原子 JSON 写入和稳定 `run_id` 幂等更新

## 使用前准备

正式运行要求：

- 推荐使用可用的 Docker Desktop Linux Engine；开发者也可从源码运行
- NVIDIA GPU 与兼容驱动；本版本训练不支持 CPU 降级
- 线下 Windows ZIP 试用包不要求预装 Anaconda、Miniconda、Python、Docker 或 WSL
- Docker 用户需要 Docker Desktop、NVIDIA 驱动及可用的 GPU 容器运行环境
- 可访问的 YOLO 格式数据集
- 可选：DeepSeek API Key、Qwen-VL API Key
- Windows 和 Docker 首次安装、首次训练需要保持网络畅通；网络受限时连接可用 VPN，以下载首次使用的 Ultralytics 权重。LLM 分析和调优需要持续访问外部 API。

数据集可通过目录选择接入，包含 `data.yaml` 或按标签编号排列的 `classes.txt`；两者并存时类别映射必须一致。模型可使用 Ultralytics 模型名，例如 `yolov8n.pt`；首次使用时 Ultralytics 可能需要联网下载权重，也可以配置本地模型路径。

## 安装

### 方式一：Docker GPU（官方推荐）

本次稳定版源码应在当前目录构建，镜像内使用 CUDA 12.8 运行时：

```powershell
docker build -t auto-tune:local .
docker compose up -d --no-build
```

构建需要网络和可用的 NVIDIA GPU 容器环境。旧 GHCR `0.2.1` 不等同于本次源码；本次未声明新的公共镜像已经发布。

另行取得离线交付目录时，按随包说明执行校验、加载镜像和部署。配置、原始数据、训练产物及凭据独立持久化；升级须保留原 Compose 项目、挂载与凭据卷，不能直接以新机示例覆盖现有客户服务。

`compose.delivery.yaml` 对应另行交付的 `auto-tune:site-repairs-20261201` 镜像，通用模板默认手动启动；现场已验收的自启动策略由原部署 override 保留。源码构建使用上面的 `compose.yaml` 路线。

### 调优条件与停止规则

- HPO 默认 5 次、每次 25 epoch、探索比例 50%；大模型训练比例默认 100%。以界面冻结条件为准。
- 子集用于减少探索成本，仅抽训练集，验证集完整；子集与全量成绩差异不能全部归因于调参，最终效果需同条件或全量确认。
- 大模型每轮合计最多修改 3 个参数。自动循环一次未超过历史最佳综合分即可正常结束，最大迭代次数只是上限。
- 参考自动检测从最近有效训练分析报告取第一个运行；分析结束后核对运行和数据条件再调优。
- 当前缺类样本可能阻止比例 HPO 创建；不应未经确认改写客户类别与标注，缺类兼容列为后续优化。
- 现有 DOCX 手册和 README 截图保留原批准版本，界面参数与操作差异以本节及版本说明为准。本轮未新增 README 截图。

### 方式二：从源码运行

开发者可以克隆本仓库，选择 Conda 一次创建完整 GPU 环境：

```powershell
conda env create -f environment.yml
conda activate auto_tune
python -m auto_tune.main
```

普通 Python 3.10/venv 用户可以使用以下命令；CUDA PyTorch 必须先从官方 CUDA 12.1 wheel 源安装，随后再安装项目锁定依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1 torchvision==0.20.1
python -m pip install -r requirements.txt
python -m auto_tune.main
```

两种源码方式都要求兼容的 NVIDIA GPU；它们不是面向普通用户的一键安装方式，也不得改为 CPU 训练。

### 方式三：Windows ZIP（线下试用）

Windows ZIP 已完成验收，但不作为公开线上下载包发布。需要在单台 Windows GPU 工作站试用时，请联系艾卡获取对应版本的安装包和 SHA-256 校验信息；获取后按[安装手册](docs/Auto-Tune软件安装手册.docx)操作。安装依赖已随 ZIP 提供，但首次训练仍可能下载 Ultralytics 检查权重，因此首次使用应联网，网络受限时连接 VPN。

服务默认地址：

```text
http://127.0.0.1:8000/
```

## 配置

复制配置模板：

```powershell
Copy-Item auto_tune\config.template.yaml auto_tune\config.yaml
```

至少检查以下字段：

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

API Key 不写入 YAML。启动 Studio 后在“AI 服务配置”中保存到 Windows Credential Manager，或使用只读环境变量 `AUTO_TUNE_TEXT_API_KEY` / `AUTO_TUNE_VISION_API_KEY`。没有 Key 时，将 `llm.enabled` 和 `vision.enabled` 设为 `false`；Python 指标分析和普通训练不依赖 LLM。

> `auto_tune/config.yaml` 可能包含本地路径，但不得再包含 API Key，且仍不应提交 GitHub。不要把真实 API Key 写入 README、Issue、日志、脚本或截图。

## 操作指南

完整的启动、配置和日常使用说明见[软件操作手册](docs/Auto-Tune软件操作手册.docx)。

### 1. 启动界面

```powershell
conda activate auto_tune
python -m auto_tune.main
```

打开 `http://127.0.0.1:8000/`。界面包含项目总览、数据集报告、智能分析、训练监控和历史记录。

### 2. 选择并分析数据集

1. 进入“数据集报告”或“智能分析”。
2. 使用文件夹浏览器选择服务器或本机可访问的数据集目录。
3. 确认目录包含 YOLO 数据和 `data.yaml`。
4. 启动分析并检查标注率、类别分布、图像质量和 bbox 问题。
5. 先处理高严重度问题，再开始正式训练。

目录选择是当前推荐流程；ZIP 上传仅保留兼容能力，不是主要数据接入方式。

### 3. 启动普通训练

1. 在项目设置中确认 `data.yaml`、模型、epoch、batch 和图像尺寸。
2. 进入“训练监控”。
3. 启动训练并观察 SSE 实时日志。
4. 训练完成后查看 mAP50、mAP50-95、Precision、Recall 和 epoch 信息。
5. Module B 会自动生成报告并写入统一实验历史。

如果训练成功但结果分析失败，界面会分别显示训练状态和分析状态，不会把已经成功的训练误报为失败。

### 4. 查看训练诊断

训练报告会解析损失曲线、指标曲线、Early Stopping 和常见训练问题。启用 LLM/视觉模型后，还可以获得文本诊断和混淆矩阵等视觉分析。

不希望产生 API 调用时，请保持：

```yaml
llm:
  enabled: false
vision:
  enabled: false
```

### 5. 启动自动调优

1. 先完成至少一次可用训练，作为参考运行。
2. 进入“智能分析”并选择自动调优。
3. 检查 LLM 诊断和建议参数。
4. 查看 Guardrails 是否接受、裁剪或拒绝候选值。
5. 启动短探针训练；探针通过后继续完整训练。
6. 在历史详情中比较 before、after 和 metric delta。

自动调优不会直接执行任意 LLM 输出。未知参数、非法类型、越界值和不允许的组合会在训练启动前被拦截。

### 6. 查看审计记录

自动调优详情提供审计入口。审计记录包含：

- LLM 原始响应和诊断
- 候选超参数与 Guardrails 结果
- 实际写入的训练参数
- 实际执行的命令数组
- 参考指标、训练后指标和差值
- 探针结论与结构化错误

决策失败、Guardrails 拒绝、训练预检失败或审计持久化失败均为 fatal，不会启动 YOLO 训练。

### 7. 使用统一训练历史

进入“历史记录”后可以：

- 按普通训练或自动调优筛选
- 按完成、失败或取消筛选
- 查看四项 KPI 和 epoch
- 查看主要训练参数与 Module B 报告
- 查看自动调优决策、安全护栏和审计记录
- 导出统一实验历史 JSON

## 测试

Windows 快捷方式：

```powershell
.\run_tests.bat
```

或运行：

```powershell
conda activate auto_tune
python -m pytest auto_tune\tests -q -p no:cacheprovider
```

当前验证结果：

```text
160 passed, 2 warnings
```

两条 warning 来自现有 sklearn PCA 边界数据测试，与训练收尾和审计功能无关。

## 常见问题

### 页面无法访问

- 确认服务进程仍在运行。
- 检查端口 `8000` 是否被其他程序占用。
- 检查终端或 `log/` 中的服务日志。

### 找不到数据集或训练目录

- 使用绝对路径配置 `data.yaml`。
- 确认当前 Windows 用户有目录读取权限。
- 确认训练目录包含 `args.yaml` 和 `results.csv`。

### CUDA 或显存不足

- 减小 `batch` 和 `imgsz`。
- 使用较小模型，例如 `yolov8n.pt`。
- 检查 PyTorch、CUDA 和显卡驱动是否匹配。

### LLM 请求失败

- 检查 Key、endpoint 和网络连接。
- 暂时禁用 `llm.enabled` / `vision.enabled`，先验证本地分析和训练。
- LLM 决策失败时，自动调优会停止，不会绕过安全校验训练。

### 历史或审计写入失败

- 检查 `log/` 的写权限和磁盘空间。
- 系统使用临时文件加 `os.replace` 原子写入，失败时不会用半写入文件替代旧记录。

## 项目结构

```text
auto_tune/
├── main.py                         # 统一入口
├── config.template.yaml            # 安全配置模板
├── delivery/                        # 交付预检与运行时目录契约
├── modules/
│   ├── dataset_analyzer/            # Module A：数据集分析
│   ├── train_analyzer/              # Module B：训练分析与统一收尾
│   ├── agent_engine/                # Module C：决策、护栏、执行、探针和审计
│   ├── hpo/                         # HPO 研究、执行、恢复和排名
│   └── model_store/                 # 模型库与 ONNX 导出
├── ui/
│   ├── app.py                       # FastAPI 后端
│   └── templates/single_page.html   # 单页操作界面
└── tests/                            # 自动化测试

docker/                               # Docker 入口和运行依赖锁
windows/                              # Windows 离线安装、升级和卸载脚本
docs/                                 # 公开的研发路线、安装手册和操作手册
Dockerfile / compose.yaml             # Docker GPU 交付入口
```

## 当前限制

- 当前为本地、单用户、单机模式。
- 当前稳定支持 YOLOv8 detection。
- 当前使用 SQLite 本地索引配合原子 JSON 审计文件；不提供远程数据库服务。
- 不支持多人隔离、跨主机训练队列或多用户 GPU 调度。
- Windows 与 Docker Linux 容器已经验收；不提供通用 Linux 主机安装器。
- YOLO11/26、分类、分割和 OBB 尚未完成全链路验证。
- 当前 LLM 只调整超参数，不修改模型网络结构。

## 路线图

后续主要阶段：

1. 本地基础：YOLO11/26 与 task/version 框架、Linux 迁移、目录分析完善。
2. 在线平台：用户体系、数据隔离、数据库、训练队列和 GPU 调度。
3. 任务扩展：分割、OBB、分类和遗留 YOLOv5 支持。
4. 研究平台：模型结构解析、有限模板组合和结构自调整实验。
5. 可选集成：与 CVAT 解耦协作。

详细内容见：

- [后续研发路线与实施评估](docs/Auto-Tune后续研发路线与实施评估_研发执行版.docx)
- [软件安装手册](docs/Auto-Tune软件安装手册.docx)
- [软件操作手册](docs/Auto-Tune软件操作手册.docx)

## GitHub 安全边界

仓库只应包含源码、测试、配置模板和文档。以下内容不应提交：

- `auto_tune/config.yaml`
- API Key、Token 和本地密钥文件
- 数据集和标注文件
- `.pt` 模型权重
- `detect/`、`runs/` 和训练产物
- `log/`、审计记录和实验历史
- 打包文件、缓存和临时渲染文件

首次发布前请检查 `.gitignore` 和暂存文件列表，避免把本地数据或密钥上传到远程仓库。
