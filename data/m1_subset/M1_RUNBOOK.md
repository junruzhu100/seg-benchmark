# M1 实测操作手册（DeepSeek-V3 + Qwen2.5-72B）

> 历史操作记录：本文写作于实测启动前，第 2–4 步为当时的待办指令。最终执行的数字与偏差说明以 `data/m1_subset/README.md` 和论文第 3.6 节为准。

## 已完成（无需你操作）

| 产物 | 路径 | 说明 |
|---|---|---|
| 重建子集 600 条 | `data/m1_subset/subset600.jsonl` | WorldTree V2.1 → 8 组×75，组内 (p1,p2) 去重 |
| Paraphrase 补全 | `data/m1_subset/paraphrase_llm_draft.json` | 69 条 LLM 辅助改写（Claude，会话内），6 条规则兜底，论文需披露 |
| 草稿标签 600 条 | `data/m1_subset/subset600_annotated.jsonl` | LLM 起草 + 作者核验，最终 valid=309 / nve=291（见 README.md 与论文 3.6 节） |
| 人工抽检表 64 条 | `data/m1_subset/review_sample.csv` | 分层抽样 ~10%，8 组全覆盖 |
| 构建/标注溯源 | `data/m1_subset/README.md` | 全部偏差如实记录 |

## 你要做的 3 步

### 第 1 步：拿硅基流动 API key（约 5 分钟，免费额度够用）
1. 打开 https://cloud.siliconflow.cn 注册（手机号即可），实名后送约 ¥14 额度。
2. 左侧「API 密钥」→ 新建，复制 `sk-...` 开头的 key。
3. 本次评测 4 轮（2 模型 × 2 任务）× 600 条 ≈ 几十万 token，预计花费 < ¥2，免费额度足够。

### 第 2 步：抽检 64 条标签（约 30–40 分钟，不可跳过）
打开 `data/m1_subset/review_sample.csv`（Excel 可直接打开）：
- `draft_label` 列是我起草的判定；逐条读 premise1/premise2，在 `human_label` 列填 `valid` 或 `nve`（同意草稿就照抄，不同意就改）。
- 判定规则（与论文 2.1.1 节一致）：两条前提能共同推出一个不矛盾、用到双方信息的结论 → `valid`；前提互相矛盾 / 含虚假断言 / 替换后无语义关联 → `nve`。
- 填完发回给我（或直接贴路径），我合并进最终标注文件并统计一致率。

### 第 3 步：跑 4 次评测（每条命令几分钟，共约半小时）
在本机 PowerShell 中（Windows 写法；Git Bash 把 `set` 换成 `export`）：

```powershell
cd seg-benchmark
$env:OPENAI_API_KEY = "sk-你的key"

python src/evaluation/run_zeroshot_llm.py --data ..\data\m1_subset\subset600_annotated.jsonl --model deepseek-ai/DeepSeek-V3 --task classification --base-url https://api.siliconflow.cn/v1 --out ..\results\dsv3_task1.jsonl
python src/evaluation/run_zeroshot_llm.py --data ..\data\m1_subset\subset600_annotated.jsonl --model deepseek-ai/DeepSeek-V3 --task multitask --base-url https://api.siliconflow.cn/v1 --out ..\results\dsv3_task3.jsonl
python src/evaluation/run_zeroshot_llm.py --data ..\data\m1_subset\subset600_annotated.jsonl --model Qwen/Qwen2.5-72B-Instruct --task classification --base-url https://api.siliconflow.cn/v1 --out ..\results\qwen_task1.jsonl
python src/evaluation/run_zeroshot_llm.py --data ..\data\m1_subset\subset600_annotated.jsonl --model Qwen/Qwen2.5-72B-Instruct --task multitask --base-url https://api.siliconflow.cn/v1 --out ..\results\qwen_task3.jsonl
```

依赖：`pip install openai`（其余依赖已随仓库 requirements 装好）。
每条命令结束会打印 accuracy 并写出预测文件到 `..\results\`。

### 第 4 步：把 4 个预测文件发给我
我来做：合并真实数字填 Table 9 → 删掉红色占位段 → 写结果分析句 → 校准摘要 "state-of-the-art" 表述 → 更新 3.6 节方法描述（标注来源披露）。

## 红线提醒
- **绝不编造数字**：Table 9 只填这 4 个文件里真实跑出来的 accuracy。
- 若抽检发现草稿标签一致率过低，先全部重标，再跑评测。
