# DeepSeek V4.1 Flash 24 条试产验证记录

- **记录日期**：2026-11-30
- **教师模型**：`DeepSeek V4.1 Flash`（`base_url=https://api.deepseek.com`，`model=deepseek-flash`，API Key 通过本地环境变量 `DEEPSEEK_API_KEY` 注入）
- **数据来源标签**：`deepseek_v4_1_flash`（遵循 `PROTOCOL.md` v0.2.0 §7.2–§7.3）
- **输入骨架**：`prototypes/deepseek_pilot/pilot_skeletons_24.jsonl`（`split="dev_mvp"`，`pilot_seed=20261130`，四类均衡 `6/6/6/6`，SHA-256 `cc3bcd976c1d6ec16e83ff593b5bb8189040a040cb1886c48ebcbf12eb6e7a31`）
- **输出产物**：
  - `prototypes/deepseek_pilot/out/deepseek_candidates.jsonl`（24 条候选，全部通过 `CorpusCandidate` 契约校验）
  - `prototypes/deepseek_pilot/out/deepseek_usage_log.jsonl`（逐次请求明细日志）
  - `prototypes/deepseek_pilot/out/deepseek_summary.json`（汇总统计）
- **封存测试集状态**：`私有评估目录/test_isolated\` 500 条候选测试集**完全未改动**（`trusted_lock_sha256=ac9ec7576c01b3d42c7109712f3e32f774d9d41882e11151859e0394b2d830a5`）。

---

## 1. 运行与 Token 消耗记录

- **总任务数**：24 条
- **完成数**：`24 / 24`（`failed_count = 0`）
- **调用次数**：累计 `39` 次（`24` 次成功，`15` 次失败重试；其中前 15 次失败均发生于首次运行 `max_tokens=256` 阶段，提高至 `max_tokens=8192` 后断点续作补跑最后 2 条均 1 次通过、0 重试）
- **Token 汇总**：
  - `prompt_tokens`: `29,259`（`prompt_cache_hit_tokens: 12,288`，`prompt_cache_miss_tokens: 16,971`）
  - `completion_tokens`: `6,327`
  - `total_tokens`: `35,586`
  - `estimated_cost`: `null`（未显式配置官方单价，按 `PROTOCOL.md §10.3` 绝不虚构费用）

---

## 2. 试产发现与即时修复记录

### 发现 1：`deepseek-flash` 内部推理共享 `max_tokens` 预算
- **现象**：初版默认 `max_tokens=256` 在复杂 L3 骨架上耗尽输出预算（`completion_tokens=256` 且 `message.content` 为空），导致 15 次重试及 2 条最终失败；且终端无实时进度输出。
- **修复**：
  - 将 `data_engineering/deepseek_teacher.py` 默认 `max_tokens` 提高至 **`8192`**（支持 `--max-tokens` 覆盖），并在用量日志中记录 `max_tokens` 与 `finish_reason`；
  - CLI 运行时开启实时进度打印（`SKIP / OK / RETRY / FAIL`、耗时与 Token 数）。
- **验证**：断点续作自动跳过已完成 22 条，最后 2 条复杂 L3 骨架 1 次请求全部通过。

### 发现 2：R02a 关闭覆盖与 R02b 跳过的措辞标签边界（条目 `[15]`）
- **现象**：试产 24 条中 **23 / 24** 语义保真度完全对齐；条目 `[15]`（`L2.scene.r02a_override_climate_off_clear`）生成文本为 `“帮我开睡眠模式，不过卧室空调就别开了。”`。
- **分析**：该句本身作为中文口语非常自然，但按 `TASK_SPEC.md` §R02a/R02b（L176–L185），`“别开了”` 对应 **R02b（跳过默认项、不输出动作）**（如条目 `[16]` `“不过勿扰就别开了”`），而条目 `[15]` 绑定的标准答案是 **R02a 显式关闭覆盖**（`set_climate(bedroom, mode="off")`）。若不加区分，同一句式在训练集中会对应两种冲突标签。
- **修复**：在 `data_engineering/deepseek_teacher.py` 的 `_SYSTEM_PROMPT` 第 4 条中明确补充约束：
  - R02a 关闭覆盖（`override_target` 含 `*_off`）必须使用 `“关掉/关闭/关上”`，严禁用 `“别开/不用开”`；
  - R02b 场景跳过（`skip_target`）使用 `“别开/不用开/不用管”`，严禁说 `“关掉/关闭”`。

### 发现 3：正式生产阶段接入在线防泄漏守卫
- **现象**：本次 24 条试产对照 500 条封存候选测试集核验结果如下：
  - `public_leakage_guard.json` 精准规范哈希重叠：**`0`**
  - `public_leakage_guard.json` 核心词面哈希重叠：**`0`**
  - `holdout_combo_groups` 留出组合组重叠：**`0`**
  - 试产内部重复 / 近似重复：**`0`**
  - 仅 4 条极短低自由度短句（`L1.light.state_only`、`L1.light.brightness_boundary_zero`、`L2.nl.polite_with_control`、`L2.scene.s01_focus`）在无区分 0.82 阈值下与测试集词面相近，属低自由度短句正常现象；中高自由度样本均 **`0`** 近似重复。
- **加固**：为 `data_engineering/deepseek_teacher.py` 新增 `load_leakage_guard()` 与 `--leakage-guard` CLI 参数，正式生成 `train / val` 时可直接挂载封存测试集的 `public_leakage_guard.json`，在线拦截留出组合组与高自由度指纹。

---

## 3. 结论

`DeepSeek V4.1 Flash` 试产验证通过：语义保真度、自然度、多样性、断点续作、Token 记录与测试集隔离机制均已验证有效；上述两处补强已同步落地至 `data_engineering/deepseek_teacher.py` 并纳入单元测试回归，具备进入正式 `train / val` 生产的技术条件。
