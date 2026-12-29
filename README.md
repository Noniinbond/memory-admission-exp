# Memory Admission Experiment

## 补充实验 · 联合准入

在 1,344 道新题上，联合组答对 1,337 题，比边界组多答对 24 题。直接读取唯一合规记录的规则答对全部题。原四组另做逐次生成复跑，5,376 个回答中有 1 个与原实验不同。

[补充报告](joint/report.md) · [五组结果](joint/results.tsv) · [逐题查看](joint/explorer.html) · [原四组复跑](joint/replication.tsv) · [复跑命令及原始证据](joint/reproduce.md)

## 原四组实验

在单张 RTX 4090 上使用冻结的 Qwen2.5-7B-Instruct-AWQ，对同一批合成请求比较无记忆、全存、验证准入和边界准入。

[实验报告](report.md) · [四组结果](results.tsv) · [逐题查看](explorer.html) · [实验方案](protocol.md) · [复现步骤](reproduce.md)

[四组控制变量核验](verification.md) · [逐题并排表](matched.tsv) · [逐组明细](predictions.tsv) · [首跑日志](evidence/inference.log) · [复跑日志](evidence/repeat/inference.log)

每次最多取两条记录时，边界准入在 1,344 题上答对 1,290 题，比验证准入多答对 228 题。边界组没有输出越界编号，但仍有 25 次输出未验证编号。报告分场景解释了两种规则的取舍。

下载后直接用浏览器打开 `explorer.html`，可筛选场景、查看四组看到的编号并核对原始回答。使用 Python 3.11+ 和 NumPy 2.x 运行 `python -m unittest -v` 可离线核验归档结果，无需模型权重。

运行 `python audit.py` 可核对两次推理和四组配对。已实测从同一份权重重新生成，两次共用的 5,020 个输入键下，原始回答、输出 token、输入长度和结束原因逐项相同。主实验使用 1,344 个配对样本，不把复用的回复计作独立重复实验。
