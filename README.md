# SX2516010-李鸿昊-Agent-Memory 提交说明

本目录是课程 `01-Agent / Agent-Memory` 作业提交包，包含报告、核心代码、最终实验结果、环境文件和录屏视频。

## 目录

- `SX2516010-李鸿昊-Agent-Memory.md`：作业报告。
- `src/textworld_llm/`：Agent、记忆、提示词、LLM 客户端等核心代码。
- `src/scripts/`：运行、评估、数据生成脚本。
- `results/final_5x5/`：最终 5 train / 5 test 实验输出与训练记忆。
- `results/final_5x5.log`：最终实验终端日志。
- `results/video_demo_trace_magmem_game00.jsonl`：录屏时真实运行生成的 trace 输出。
- `video/1779707739250.mp4`：录屏视频。
- `environment.yml` / `requirements.txt`：环境依赖。

## 环境

实验环境为 Windows 11 + WSL + conda，使用 DeepSeek 官方 API，兼容 OpenAI SDK。

```bash
conda env create -f environment.yml
conda activate knowagent
```

API key 不包含在提交包中。可以任选一种方式配置：

```bash
export OPENAI_API_KEY="你的 DeepSeek API Key"
```

或放在：

```bash
.secrets/deepseek_api_key.txt
```

也可以运行时显式传入：

```bash
--deepseek-key-file /path/to/deepseek_api_key.txt
```

## 最终实验复现

如需重新生成 TextWorld 数据，可运行：

```bash
bash src/scripts/generate_complex_cooking_20.sh
```

训练记忆、测试 ReAct 和 MAGMem 的命令见报告“运行方法”部分。最终汇总命令：

```bash
python -B src/scripts/summarize_ablation.py \
  results/final_5x5/test_react.jsonl \
  results/final_5x5/test_magmem.jsonl
```

注意：提交包没有包含 `.z8` 游戏文件，避免上传较大的生成数据；如需完整复跑，请先用生成脚本生成 `data/complex_cooking_20`。
