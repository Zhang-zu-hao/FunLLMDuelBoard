# 五子棋语言模型实验

这一独立实验使用 15 路和 19 路自由五子棋，训练模型输出着法、阵营和中文解说。它包含数据准备、LoRA 监督微调、偏好训练和评测四个阶段。

在仓库根目录激活 Python 环境，安装与设备匹配的 PyTorch 及 `requirements-llm.txt`。下面的检查只调用四个模块的命令行帮助，不加载权重或启动训练。

```bash
cd experiments/gomoku_language
python3 -m gomoku_language.pipeline --check
```

## 本地配置

以下命令均在 `experiments/gomoku_language/` 运行。建议使用绝对路径。未指定 `LLMDB_EXP` 时，默认存储根目录是仓库下的 `artifacts/`。

| 变量 | 默认值或用途 |
| --- | --- |
| `GOMOKU_LLM_PYTHON` | 脚本优先使用此解释器，其次为 `LLMDB_PYTHON`，默认 `python3` |
| `GOMOKU_LLM_MODEL` | 本地基础模型目录，默认先检查 `$LLMDB_EXP/models/base/Qwen3-8B` |
| `GOMOKU_LLM_EXP` | `$LLMDB_EXP/gomoku_language`，存放数据、权重、日志与报告 |
| `GOMOKU_LLM_DATASETS` | `$LLMDB_EXP/datasets/gomoku_language`，可将有权使用的赛事文件放入其下的 `gomocup/gomocup*results.zip` |

## 运行

```bash
export GOMOKU_LLM_MODEL=/path/to/local/Qwen3-8B
bash scripts/prepare.sh
python3 -m gomoku_language.pipeline --skip-prepare
```

`prepare.sh` 在 CPU 上生成数据，重跑会重写同目录的数据文件。完整流程默认等待双卡空闲，再启动两进程训练。也可使用 `bash scripts/launch.sh` 在后台启动带失败重试的流程。两种启动方式选其一。训练完成后通过 `bash scripts/eval.sh` 复评适配器。

运行进度见输出目录下的 `runs/pipeline_status.json`。训练结束后检查 `eval/final.json`，手动复评结果在 `eval/manual.json`。历史数据规模与评测边界见[实验记录](REPORT.md)。
