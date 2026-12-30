# 复现实验

从仓库根目录进入本次实验目录，后续命令都在该目录执行。

```sh
cd experiments/2026-12-29-host-7b
```

两次已经完成的推理及其对照关系见[核验记录](verification.md)。首次推理的代码、样本生成器和评价函数均保持不变。

## 从原始输出复算

在本目录使用 Python 3.11 或更高版本和 NumPy 2.x。评分、配对分析和测试不需要显卡或网络。

```sh
python audit.py
python -m unittest -v
python summarize.py evidence --out runs/replay
python viewer.py evidence runs/replay/explorer.html
python audit.py --out runs/replay/matched.tsv --inputs runs/replay/inputs.jsonl.gz
```

单元测试包括对归档的检查，重新生成七张表和离线页，逐字节比较。复算会先核对模型文件清单、实验代码、两套合成样本和原始回答的 SHA-256，再独立重选开发集提示，核验所有应有的输入及其数量。离线复算仅核对权重清单，从权重重跑时才会校验实际模型文件。可用以下命令单独比较主结果。

```sh
git diff --no-index -- results.tsv runs/replay/results.tsv
git diff --no-index -- matched.tsv runs/replay/matched.tsv
```

| 文件 | 内容 |
| --- | --- |
| results.tsv | 主实验，每组一行。所有率均为 0 到 1 的比例，空白代表分母为零 |
| by_scenario.tsv、by_seed.tsv | 按干扰类型及种子的细分结果 |
| paired.tsv | 前组减后组的正确率差和分层配对重采样区间，单位为百分点 |
| sensitivity.tsv | 检索上限 K 分别为 1、2、3 时的全部结果 |
| search.tsv | 开发集两次试验的正确数和保留决定 |
| predictions.tsv | K 为 2 时逐题原始回答、展示的编号、真值及各项指标 |
| matched.tsv | 每道题一行，四组可见编号、回复、正误和消息哈希并排展示 |
| explorer.html | 可直接离线打开，按指标、场景和两组正误分歧查看原始记录与回答 |
| evidence/preflight.log、evidence/inference.log | 首跑预检和推理原始日志 |
| evidence/manifest.json | 运行环境、配置、输入输出校验值与选择记录 |
| evidence/responses.jsonl.gz | 每个唯一对话的原始回复、输出 token、结束状态及输入长度 |
| evidence/inputs.jsonl.gz | 依据固定代码与种子重建的 1,344 道题、原始候选记录和四组消息 |
| evidence/repeat/ | 第二次从权重推理的独立日志、清单和回复 |
| evidence/SHA256SUMS | 原始证据、运行代码及导出表格的文件校验值 |

用 UTF-8 和制表符分隔读取表格。部分原始回复包含换行，`predictions.tsv` 的相应字段已用双引号包裹。请使用 `csv.DictReader(file, delimiter="\t")` 等支持引号和多行字段的方式读取。

逐题查看某次请求的原始记录、发给模型的消息和原始回复，可将下面的序号改成想查看的题目。

```python
from pathlib import Path
from pprint import pprint
from evaluate import requests
from summarize import load_run

responses, prompt, _, test = load_run(Path("evidence"))
case = test[0]
pprint(case)
for _, policy, entries, key, chat in requests([case], prompt, 2):
    print(policy, chat, responses[key])
```

## 从权重重跑

实测环境为 Linux、Python 3.12.2、RTX 4090 单卡、PyTorch 2.6.0+cu124、vLLM 0.8.5、Transformers 4.51.3、NumPy 2.2.6 和 tokenizers 0.21.4。模型目录需包含 Qwen/Qwen2.5-7B-Instruct-AWQ 的完整原始文件，校验清单见 [model.sha256](model.sha256)。仓库不含权重。推理全程离线，不训练模型。

在 Dual4090 上，复跑实际使用了下列脚本与解释器。默认读取 `$HOME/models/Qwen2.5-7B-Instruct-AWQ`。其他机器请替换解释器、空闲显卡编号及 `MODEL_DIR`。

```sh
PYTHON="$HOME/venvs/vllm-cu124/bin/python" CUDA_VISIBLE_DEVICES=1 bash rerun.sh
```

[rerun.sh](rerun.sh) 每次创建一个新的 `runs/repeat-XXXXXXXX` 目录，第一行会打印实际路径。脚本重新校验十个模型文件，构建引擎，在开发集选择提示，完成 K 为 2、1、3 的测试，并保存 `inference.log`、`evidence/` 与 `tables/`。下列命令中将 `RUN` 设为脚本打印的目录。首次复核保留的结果可以直接用 `python audit.py` 检查。

```sh
RUN=runs/repeat-XXXXXXXX
python audit.py --repeat "$RUN/evidence"
for name in results predictions paired by_scenario by_seed search sensitivity
do
    cmp "$name.tsv" "$RUN/tables/$name.tsv" || exit 1
done
```

审计采用严格相等标准。若硬件、软件版本、解码结果或运行清单发生变化，脚本会报告差异。新运行的证据仍留在独立目录中，可以单独用 `python summarize.py "$RUN/evidence" --out "$RUN/tables"` 分析。

模型输入仅含统一的系统要求、请求和本组所取的记录。相同对话直接复用一次确定性生成。重跑时即使固定种子和贪心解码，不同内核、引擎版本及批次仍可能影响生成。要复核本次报告中的数字，请从保存的回复复算。

## 代码入口

- [protocol.md](protocol.md) 固定实验设计、评价标准及提示选择条件。
- [admission.py](admission.py) 包含样本生成器、准入规则、检索顺序和两版提示。
- [infer.py](infer.py) 负责权重核对、单卡推理、开发集选择和回复记录。
- [evaluate.py](evaluate.py) 对每个样本匹配输入输出并计算指标。
- [summarize.py](summarize.py) 执行完整性检查、分层配对重采样及制表。
- [viewer.py](viewer.py) 结合 [页面模板](viewer.template.html) 和原始回复生成离线核对页。
- [audit.py](audit.py) 逐题检查四组控制条件，比较两次独立推理，并导出并排表与重建的消息。
