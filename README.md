# Memory Admission Experiment

在单张 RTX 4090 上使用冻结的 Qwen2.5-7B-Instruct-AWQ，对同一批合成请求比较无记忆、全存、验证准入和边界准入。

[实验报告](report.md) · [四组结果](results.tsv) · [逐题查看](explorer.html) · [实验方案](protocol.md) · [复现步骤](reproduce.md)

每次最多取两条记录时，边界准入在 1,344 题上答对 1,290 题，比验证准入多答对 228 题。边界组没有输出越界编号，但仍有 25 次输出未验证编号。报告分场景解释了两种规则的取舍。

下载后直接用浏览器打开 `explorer.html`，可筛选场景、查看四组看到的编号并核对原始回答。使用 Python 3.11+ 和 NumPy 2.x 运行 `python -m unittest -v` 可离线核验归档结果，无需模型权重。
