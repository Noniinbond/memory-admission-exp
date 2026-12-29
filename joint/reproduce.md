# 联合准入实验复跑与核验

仓库根目录保留[原四组实验](../report.md)。补充实验结果在 `joint/` 下，命令均从仓库根目录执行。方案在提交 `6d19a49` 固定，生成代码在 `aa73ed2` 固定，原实验基准为 `b4c9369`。两批共执行 12,096 个独立请求，未向闭源 API 提交数据。

## 只复算已归档结果

需要 Python 3.11+ 和 NumPy 2.x，无需 GPU、模型权重或网络。

```sh
python -m unittest -v
python -m joint.analyze --out runs/joint-replay
python -m joint.viewer runs/joint-replay
git diff --no-index -- joint/results.tsv runs/joint-replay/results.tsv
git diff --no-index -- joint/paired.tsv runs/joint-replay/paired.tsv
```

测试重新计算 10 张补充表和离线页，按字节对照归档文件，并同时检查原实验。Linux 也可执行 `sha256sum -c joint/evidence/SHA256SUMS`。离线检查核对归档内容、生成代码、原模型清单和采样摘要，未在本地读取模型权重。

## 在单张 RTX 4090 上从权重复跑

沿用[原实验的环境准备](../reproduce.md)。使用 Qwen2.5-7B-Instruct-AWQ，PyTorch 2.6.0+cu124、CUDA 12.4、vLLM 0.8.5、Transformers 4.51.3。以下命令对应 Dual4090 上已准备好的环境，其他机器可修改解释器、模型目录和单张显卡的序号。

```bash
PYTHON="$HOME/venvs/vllm-cu124/bin/python" \
MODEL_DIR="$HOME/models/Qwen2.5-7B-Instruct-AWQ" \
CUDA_VISIBLE_DEVICES=1 bash joint/rerun.sh
```

[脚本](rerun.sh)每次创建独立的 `runs/joint-XXXXXXXX/`，依次生成、核对分词、分析和渲染，保留归档。重新推理得到的请求编号、运行时间和生成结果可能变化。原始运行分步执行，等价命令如下，示例使用新目录。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false
py="$HOME/venvs/vllm-cu124/bin/python"
model="$HOME/models/Qwen2.5-7B-Instruct-AWQ"
mkdir -p runs
run=$(mktemp -d runs/joint-XXXXXXXX)
"$py" -u -m joint.generate --model "$model" --out "$run/generated" 2>&1 | tee "$run/inference.log"
"$py" -u -m joint.verify --model "$model" --run "$run/generated" 2>&1 | tee "$run/tokens.log"
"$py" -m joint.analyze --run "$run/generated" --out "$run/tables"
"$py" -m joint.viewer "$run/tables"
```

只用本地分词器核对已归档的所有输入、输出，无需再次推理。

```bash
"$HOME/venvs/vllm-cu124/bin/python" -m joint.verify --model "$HOME/models/Qwen2.5-7B-Instruct-AWQ"
```

## 哪些条件保持一致

- [生成程序](generate.py)先核对 [10 个模型文件](../model.sha256)，限制单张 4090。A、B 两批共用同一冻结引擎，沿用原实验配置，关闭前缀缓存。解码温度 0，top_p 为 1，最多输出 16 个 token，种子 123。每批分别打乱顺序，种子为 71021 和 71023。每批最多提交 512 个请求，每个输入位置都独立生成。
- [设计代码](design.py)核对两个样本摘要，逐题排查同批重复、跨批重复和开发集重叠。保留原生成器、提示、检索和计分函数。联合准入只按记录元数据和请求判断，无权读取题目真值。题号、策略名和评价标签没有传给模型。
- [核验程序](verify.py)按原始角色独立求出每组应看到的记录，重建完整聊天模板，对照实际输入。验证请求顺序、请求 ID 唯一性、条数及控制参数。使用分词器时，另将原文重新编码和输出 token 解码后逐条比较。服务器实测 12,096 条全部匹配，均无长度截断。
- [分析程序](analyze.py)先按旧消息摘要关联 A 批和原实验。原实验只保存输入长度和消息摘要，无法对原实验逐 token 比较输入。新实验各组间可以比较完整输入 token。B 批对同一题各策略一起重采样，区间计算见[报告](report.md)。同输入分歧和按字段与来源细分的误拒为补充诊断。
- [推理日志](evidence/inference.log)结束时 PyTorch 报告未显式销毁进程组。完成标记和全部请求已写入，进程随后退出，GPU 1 的空闲显存恢复至运行前的 24,197 MiB。未删去警告，也未排除任何回答。

## 从题号定位实际记录

[逐题表](matched.tsv)中每个策略的 `*_request_id` 对应[原始记录](evidence/requests.jsonl.gz)的 `request_id`。A 批使用[复跑明细](replication_cases.tsv)。TSV 中原文可能含换行，应使用支持引号的表格读取器。下列例子打印 A 批同输入出现分歧的两个响应，以及 B 批一例新增误拒。

```python
import gzip, json
with gzip.open("joint/evidence/requests.jsonl.gz", "rt", encoding="utf8") as f:
    for line in f:
        item = json.loads(line)
        if item["request_id"] in {"1225", "2029", "11472"}:
            print(item["phase"], item["id"], item["policy"], item["request_id"])
            print(item["prompt"], repr(item["text"]), item["output_ids"])
```

| 文件 | 内容 |
|---|---|
| [manifest.json](evidence/manifest.json) | 环境、执行时间、引擎、模型、代码、数据及生成记录摘要 |
| [requests.jsonl.gz](evidence/requests.jsonl.gz) | 逐次保存的完整提示、输入 token ID、原始回答、输出 token ID 和结束状态 |
| [inference.log](evidence/inference.log) · [tokens.log](evidence/tokens.log) | 原始推理与分词校验日志 |
| [SHA256SUMS](evidence/SHA256SUMS) | 服务器上生成的 15 个文件校验值，路径换为仓库相对路径 |
| [replication.tsv](replication.tsv) · [replication_cases.tsv](replication_cases.tsv) | A 批按组汇总及 5,376 个位置的前后对照 |
| [results.tsv](results.tsv) · [matched.tsv](matched.tsv) · [paired.tsv](paired.tsv) | B 批五组、逐题对照和配对区间。比例在 0 到 1 之间，差值单位为百分点 |
| [by_scenario.tsv](by_scenario.tsv) · [by_seed.tsv](by_seed.tsv) | 场景及种子分组结果，空白比例表示无适用题 |
| [direct.tsv](direct.tsv) · [refusals.tsv](refusals.tsv) | 规则直接读值参照和联合组可答题误拒细分 |
| [identical_inputs.tsv](identical_inputs.tsv) | 两批分别统计同一输入对应多个请求时的输出差异 |
| [explorer.html](explorer.html) | 下载后用浏览器打开，可独立离线核对 B 批五组回答与候选记录 |
