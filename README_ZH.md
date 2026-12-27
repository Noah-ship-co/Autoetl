# AutoETL-RL

[English](README.md) · [实验记录](benchmarks) · [训练与评测命令](docs/experiments.md)

给定一张 CSV 和清洗要求，模型编写 Pandas 函数 `clean_df(df)`。程序在完整输入表上执行代码，把错误行或输出摘要放回对话，允许模型再试。项目包含可验证奖励强化学习（RLVR）训练代码、两类评测流程和本地 FastAPI 工作台。

## 五行数据看懂一次修复

[样例](examples/beers.csv) 中，酒精含量既有 `5%`，也有 `0.062`。演示首轮直接转浮点数，在 `5%` 上失败。第二轮识别百分号，将其换算成 `0.05`，保留 `0.062`，提取 `16 oz. Silo Can` 中的 `16`，再去掉完全重复的一行。

在仓库根目录运行，推荐 Python 3.11–3.13。只试演示时无需模型、显卡或外部 API。

```bash
python -m pip install "pandas>=2.1,<3" numpy fastapi uvicorn
python app/etl_studio.py serve --backend demo --port 8000
```

打开 [本地工作台](http://127.0.0.1:8000)，选内置啤酒样例，允许两轮，再运行。也可以在命令行完成同一操作。

```bash
python app/etl_studio.py clean --input examples/beers.csv --output cleaned_beers.csv --spec "Clean abv, ibu, ounces and deduplicate rows." --backend demo --max-turns 2
```

预期 `repaired=true`，5 行变为 4 行，6 列不变。`ibu` 中的两个空值仍保留。演示按列名选择固定模板，忽略自由文本指令。`local-hf` 可用本地模型和 LoRA，`openai-compat` 会将表格预览、要求及后续反馈发给指定服务。配置见[运行说明](docs/experiments.md)。

**使用边界**　生成的 Python 在当前用户权限下执行。临时目录、独立进程、超时和单独的结果文件只提供运行管理。仅在可信环境中使用，处理不可信输入或模型时应另设受限、无敏感文件和凭据的隔离环境。保持服务监听本机。导出前请核对业务含义。

## 如何验证

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/check_benchmarks.py
python -m autoetl_rl.data.table_etl_builder --example
python scripts/plot_table_etl_results.py
```

- `--example` 生成 8 道训练题和 8 道留出题并逐题执行参考程序，便于检查流程。历史完整数据和训练权重需另行准备。
- `check_benchmarks.py` 使用标准库，按任务 ID 对齐 34 份历史评测，重算 496 个汇总字段。`benchmarks/` 已移除含原始值的反馈文本。原始表、全量任务 / 答案、模型、运行日志均不随仓库分发。

## 数据与评测

390 道训练题取自 25 张有效行业源表，每表采两份切片，按可用字段生成任务。85 道留出题来自另外 10 张表，其中 40 道用 5 张行业表和训练阶段的 8 个任务模板生成，45 道由 5 张 Raha 脏表切片构建。按来源表划分，行业部分复用清洗规则。参考答案由项目参考函数生成。

初始提示包含全表形状、类型、非空计数和前 8 行预览。程序执行覆盖整张输入表。普通多轮评测可以依据参考结果决定是否继续修复。盲选模式仅以执行状态、公开契约和候选输出投票选出结果，之后才用参考表计分。评测按整道任务计数，要求列与行顺序、缺失位置及内容匹配，当前版本整数精确比较，浮点数使用 `1e-4` 绝对和相对容差。

### Qwen2.5-Coder-7B 历史评测

| 协议 | 模型配置 | 总匹配 | 行业题 | Raha 题 |
|---|---|---:|---:|---:|
| 参考辅助，最多 2 轮 | 基座 | 32/85 (37.6%) | 18/40 | 14/45 |
| 参考辅助，最多 2 轮 | Dr.GRPO | 57/85 (67.1%) | 38/40 | 19/45 |
| 参考辅助，最多 2 轮 | 第二阶段 Tree-Repair | 62/85 (72.9%) | 40/40 | 22/45 |
| 盲选四候选 | [基座](benchmarks/table_etl_coder7b/eval_base_blind_bok4.json) | 48/85 (56.5%) | 26/40 | 22/45 |
| 盲选四候选 | [单 LoRA](benchmarks/table_etl_coder7b/eval_drgrpo_full_s42_blind_bok4.json) | 65/85 (76.5%) | 40/40 | 25/45 |
| 盲选四候选 | [多 LoRA](benchmarks/table_etl_coder7b/eval_ensemble_7b_blind_bok4.json) | **67/85 (78.8%)** | 40/40 | 27/45 |

盲选三行均为每候选最多 3 轮、每轮最多 800 个新 token。多 LoRA 相对基座新增 20 题、退步 1 题，净增 19 题（22.35 个百分点）。与单 LoRA 相差 2 题。四个候选涉及三份不同适配器，未使用表中第二阶段权重。入选结果中 84 题过契约，67 题整表匹配。

这些是归档运行的描述性结果。历史判分对整数也使用数值容差，未按新版本重测。同表切片和模板相关，多套配置使用了同一批留出题。1.5B GRPO 两个种子的成绩分别为 22/85 与 4/85。未保留所有候选、完整训练日志及权重，现有归档能验证总分，无法独立重放每次生成与投票。旧普通评测部分契约与崩溃标记从反馈推断，当前版本直接读取结构化状态。

![不同规模与评测协议](docs/figures/etl_scaling_15b_3b_7b.png)

[模型对比](docs/figures/etl_main_comparison.png) · [分组和开销](docs/figures/etl_breakdown_efficiency.png) · [训练曲线](docs/figures/etl_training_curves.png)

## 代码入口

| 要了解的环节 | 阅读入口 |
|---|---|
| 演示、命令行、Web 接口与模型后端 | [app/etl_studio.py](app/etl_studio.py) 与 [app/demo](app/demo) |
| 数据生成和参考程序自检 | [table_etl_builder.py](autoetl_rl/data/table_etl_builder.py) |
| 提示、反馈、终止与奖励 | [table_etl_env.py](autoetl_rl/envs/table_etl_env.py) |
| 运行代码、校验契约、比对参考表 | [_sandbox_worker.py](autoetl_rl/envs/_sandbox_worker.py) |
| 采样、轨迹、优势分配与更新 | [core](autoetl_rl/core)、[types.py](autoetl_rl/types.py)、[algos](autoetl_rl/algos) |
| 训练、多轮评测、盲选 | [run_table_etl_rlvr.py](scripts/run_table_etl_rlvr.py)、[eval_table_etl_tts.py](scripts/eval_table_etl_tts.py) |
