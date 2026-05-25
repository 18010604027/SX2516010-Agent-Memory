# 提交文件清单

提交目录：`SX2516010-李鸿昊-Agent-Memory/`

建议上传整个目录，或上传同名 zip 包。

## 必交内容

- `SX2516010-李鸿昊-Agent-Memory.md`：中文作业报告，包含任务理解、方法、运行方式、实验设置、结果表格、视频说明和局限分析。
- `README.md`：提交包说明与复现入口。
- `environment.yml`：conda 环境文件。
- `requirements.txt`：pip 依赖列表。
- `src/textworld_llm/`：Agent、记忆、检索、多角色决策、提示词和 API 客户端代码。
- `src/scripts/`：运行、评估和数据生成脚本。
- `results/final_5x5.log`：最终实验终端日志。
- `results/final_5x5/test_react.jsonl`：ReAct 基线测试输出。
- `results/final_5x5/test_magmem.jsonl`：MAGMem 记忆方法测试输出。
- `results/final_5x5/train_memory/`：最终实验使用的训练记忆。
- `results/video_demo_trace_magmem_game00.jsonl`：录屏 demo 对应的真实运行 trace。
- `video/1779707739250.mp4`：录屏视频。

## 未包含内容

- 未包含 `.secrets/` 或任何真实 API key。
- 未包含本机绝对路径、代理地址、Zotero 文件或个人笔记。
- 未包含完整生成数据集 `.z8` 文件；如需复跑，可根据 README 用 `src/scripts/generate_complex_cooking_20.sh` 重新生成。

## 已做检查

- 报告为中文 Markdown。
- 结果表格来自 `results/final_5x5.log` 和 jsonl 输出。
- `src/scripts/summarize_ablation.py` 已在提交包目录下验证可运行。
- `src/scripts/run_textworld_llm.py --help` 已在提交包目录下验证可启动。
- 敏感信息扫描未发现真实密钥。
