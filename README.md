# MMLU 基准测试子集选择

在 MMLU 全量测试集的 14,042 道题中，使用 Qwen3-Embedding-4B 选出 1,000、3,000、5,000 题的子集。当前方案按题量比例分配学科和语义簇名额，在每学科内用固定种子的 K-means 划分 5 个簇，再按题目到簇中心的距离排序，选取等间隔分位点上的题。题干重复的记录不进入候选池。全局 Facility Location（FL）及其随机基线结果见[实验报告](report.md)，实验设计见[实验计划](LAB_PLAN.md)。

## 环境和数据

从 `benchmark/` 目录运行以下命令。向量生成和模型评测需要支持 BF16 的 CUDA GPU，选题在 CPU 上运行。

```bash
python -m pip install numpy scipy pyarrow scikit-learn torch datasets sentence-transformers transformers tqdm
```

将 Hugging Face 上 `cais/mmlu` 的 `all` 配置下的测试集 Parquet 放到 `data/mmlu/all/test-00000-of-00001.parquet`。已有选题结果依赖原始文件的行顺序，子集评测会核对文件的 SHA-256。实验使用的文件指纹为 `74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7`。

生成向量前，将 [embed_mmlu.py](scripts/embed_mmlu.py) 中的 `model_path` 改为本机的 Qwen3-Embedding-4B 模型目录。评测脚本从与 `benchmark/` 同级的 `../models/` 读取权重，子目录名为 `Llama-3.2-3B-Instruct`、`Qwen2.5-7B-Instruct`、`Meta-Llama-3.1-8B-Instruct` 和 `gemma-3-4b-it`。

## 运行

```bash
# 生成向量、选题行号和提交 JSON
python scripts/embed_mmlu.py
python scripts/select_mmlu_quantile.py

# 评测已保存的 1,000 题分位点子集
python scripts/evaluate_mmlu.py --budget 1000

# 评测实验报告使用的 1,000 题 FL 子集
python scripts/evaluate_mmlu.py --budget 1000 --selection-method fl

# 评测全量测试集
python scripts/evaluate_mmlu.py --limit 14042
```

评测默认运行四个模型。可用 `--model` 选择模型，用 `--batch-size` 调整批大小。直接使用已有子集时，可以跳过向量生成和选题步骤。

## 文件说明

- 分位点选题的[行号与参数](artifacts/quantile/mmlu_quantile.json)及提交文件由同一个脚本生成。提交 JSON 包含预算和按选题顺序排列的题干，见 [1,000 题](artifacts/quantile/selection_1000.json)、[3,000 题](artifacts/quantile/selection_3000.json)和 [5,000 题](artifacts/quantile/selection_5000.json)。
- [全局 FL 选题脚本](scripts/select_mmlu.py)及其[行号与参数](artifacts/mmlu_facility_location.json)供复核原实验。
- 原始数据、模型权重、生成的向量及其元数据和逐题评测数据库保留在本地。实验报告也引用了本地的手册、论文副本和逐题评测数据库。
