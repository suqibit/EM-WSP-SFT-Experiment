# 独立审查与审计记录

本文件汇总项目数据工程阶段的独立源码审查验收结论、上游第三方资源许可核查记录，以及 56 个能力分类树叶节点的分类语义覆盖审计、修复与复核结果（前序纯 Python 模板 MVP 历史审查记录见 [prototypes/template_mvp/REVIEW.md](prototypes/template_mvp/REVIEW.md)）。

---

## 一、OHF-Voice 中文语料接入 MVP 独立审查记录（已通过；开发产物已在第四部分审计后同步重建）

### 1.1 历史独立审查归档与基线结论

- **历史独立审查归档**（56 节点语义审计修复前快照）：`EM-OHF-Voice-MVP-review.zip`（共 60 个文件，SHA-256：`ce7e09ce1c412e2b7f5f36568ca65aca199ee48faa8dd3bfec8ee5632a5526cf`）。
- **历史独立审查环境结论**（Python `3.13.5`、`jsonschema 4.26.0`）：84 项测试中 83 项通过、1 项跳过（因未安装可选 `HassIL` 依赖跳过 `test_resource_rebuild_matches_pinned_catalog`）、0 项失败。
- **历史 `.venv` 复核**（Python `3.12.13`、`jsonschema 4.26.0`、`PyYAML 6.0.4`、`hassil 3.13.0`）：84/84 项测试通过（0 跳过、0 失败），且 `python -m data_engineering.ohf_voice_extract --check` 逐字节核验通过。
- **审计修复后当前状态**：第四部分完成 56 节点分类语义覆盖审计与 `REV-02` 复核闭环后，全部回归测试更新为 **88/88 通过（0 跳过、0 失败）**；历史 `EM-OHF-Voice-MVP-review.zip` 对应文件哈希已由下表所示新哈希替代。

### 1.2 核心复现与对照验收指标

> 下表保留历史对照口径，同步列出 **56 节点审计修复后重生成** 的当前 `dev_mvp` 实测 SHA-256 与对照指标：

| 验证维度 | 审计修复前历史归档 (`EM-OHF-Voice-MVP-review.zip`) | 审计修复后当前实测 (`dev_mvp`) |
| --- | --- | --- |
| 上游原始文件完整性 | [manifest.json](data_engineering/ohf_voice_resources/manifest.json) 22 个文件 SHA-256 一致 | 保持一致（`ohf_voice_extract --check` 逐字节通过） |
| 固定 56 条骨架 | — | [dev_skeletons_seed42.jsonl](prototypes/skeleton_mvp/dev_skeletons_seed42.jsonl)（56 条，SHA-256：`2b227273e8d25dd13b73e49e10d7381a99919e04f047acf11f715e6276870a47`） |
| 纯 Python 模板 A 组（112 条） | `dev_candidates_seed42.jsonl`（SHA-256：`e37aae8ddba1374e7a97f5bf012d4a59127df9d3b4f7f87952b4b3ce8cfa7e36`） | [dev_candidates_seed42.jsonl](prototypes/template_mvp/dev_candidates_seed42.jsonl)（112 条，SHA-256：`549260cfebe4cfc6984a107df8222010733052ab6bdf08f1f6e8e78752f34b46`；不同文本 `112`、重复率 `0%`、去槽位 / 结构句式 `94 / 92`） |
| 接入 OHF B 组（112 条）与对照报告 | `dev_ohf_candidates_seed42.jsonl`（`e1890e5fd...`）、`comparison_seed42.json`（`8a15f2ab...`） | [dev_ohf_candidates_seed42.jsonl](prototypes/ohf_voice_mvp/dev_ohf_candidates_seed42.jsonl)（112 条，SHA-256：`f9e8e9a5b4d452de6bd39bd8ad5847ad472cafa4318014ba2bfca41562891188`；`ohf_voice_derived=44`, `python_template=68`；去槽位 / 结构句式 `98 / 94`；相对 A 组新增不同文本 `44`、去槽位 `36`、结构句式 `22`；OHF 单路覆盖 `22/56`）<br>[comparison_seed42.json](prototypes/ohf_voice_mvp/comparison_seed42.json)（SHA-256：`73051479a61871c95741b7a287fb80878fadaff4cdb698bc4f9ccf0a72e358e7`） |
| 2,240 条等预算压力对照（骨架种子 `0, 1, 123, 2026` 每节点 5 条共 1,120 条；生成种子 `42`） | A 组：不同文本 `664`、重复率 `70.36%`、去槽位 / 结构 `208 / 203`<br>B 组：不同文本 `917`（`1,054 / 1,186`）、重复率 `59.06%`、去槽位 / 结构 `348 / 294`<br>增量：`673 / 227 / 114`，冲突 `0` | A 组（SHA-256：`c65d0571d5e7911bf7e9d3f0c7c9a5385ba36b805e5d3247657659170f2249fd`）：不同文本 `870`、精确重复率 `61.16%`（`0.611607...`）、去槽位 / 结构 `248 / 239`<br>B 组（SHA-256：`7ba4f8f9c231b3d5a5bfc7cf04328c4b8104c76885dab57b7b2caa931489c3f4`）：不同文本 `1,065`（`ohf_voice_derived=924`, `python_template=1,316`）、精确重复率 `52.46%`（`0.524553...`）、去槽位 / 结构 `402 / 349`<br>增量：新增不同文本 `703`、去槽位句式 `255`、结构句式 `143`；OHF 单路覆盖 `29/56`（basic `5/10`, nl_generalization `7/9`, domain_composition `3/14`, robustness `14/23`）；基线缺口 `{}`；组内与跨组冲突文本均 `0` |

---

## 二、上游许可证、署名与改编合规核查

- **上游来源与固定版本**：`OHF-Voice/intents`（*Intents to be used with Home Assistant*），仓库地址 `https://github.com/OHF-Voice/intents`，固定提交 `9f6cbcea1d9ec1afe7f9fae40cb132620cea0817`（获取日期 `2026-11-30`）。
- **许可证与原始文本保留**：采用上游根目录 `CC-BY-4.0` 许可；原始许可证文本完整保存于 [LICENSE.md](data_engineering/ohf_voice_resources/upstream/LICENSE.md)（并通过 [.gitattributes](.gitattributes) 中的 `-text` 规则保留原始字节）。
- **署名与改编说明**：在 [data_engineering/ohf_voice_resources/README.md](data_engineering/ohf_voice_resources/README.md)、[manifest.json](data_engineering/ohf_voice_resources/manifest.json) 及所有 `ohf_voice_derived` 候选的 `license.source_ref`（精确至提交哈希、源路径与行号）和 `review_meta.notes` 中均保留 `OHF-Voice/intents contributors` 署名、CC BY 4.0 链接及 EM 筛选/词槽绑定改编说明；未引入任何上游 `tests/` 样本。
- **切分与审核状态**：本阶段所有产物均保持 `split="dev_mvp"`，候选 `license.status` 与 `review_meta.status` 均保持 `"pending_review"`；未生成正式 `train`/`val`/`test` 数据集。

---

## 三、历史遗留审计事项状态追踪（已修复关闭）

- **关联节点**：`L3.priority.unsupported_over_invalid_and_self_corr`（[skeleton_generator.py](data_engineering/skeleton_generator.py)）。
- **原发现现象**：该节点此前在 `unsup_plus_invalid` 与 `self_corr_with_other_unknown_room` 之间纯随机抽样，且后者把 `set_climate` 设为了有效温度 `25`，导致 `5` 组种子 × `5` 条共 `25` 条骨架中仅 `13/25` 条同时包含 `unsupported_action` 与 `invalid_parameter`（`seed=42` 亦缺失 `invalid_parameter`）。
- **处置结论（已关闭）**：已在第四部分完成全量 56 节点审计并将 `self_corr_with_other_unknown_room` 修正为 `self_corr_with_unsup_and_invalid`（同时保留自纠子句与最终越界 `invalid_parameter` + 不支持房间/设备 `unsupported_action`），并引入确定性无放回轮转抽样 `_pick_branch` 与自动化审计函数 `audit_taxonomy_semantic_coverage`。复核 `5` 组种子 `(0, 1, 42, 123, 2026)` × `5` 条共 `25` 条骨架，已达到 **25/25 并发包含 `{invalid_parameter, unsupported_action}`**。

---

## 四、56 个能力分类树叶节点分类语义覆盖审计与修复报告

### 4.1 审计范围与方法

- **审计对象**：[taxonomy.py](data_engineering/taxonomy.py) 定义的全部 **56 个 `CAPABILITY_TAXONOMY` 叶节点**（`basic=10`、`nl_generalization=9`、`domain_composition=14`、`robustness=23`），以及对应的 [skeleton_generator.py](data_engineering/skeleton_generator.py) 构建器、`raw_intent`、`expected_rules` / `applied_rules`、`expected_interfaces`、五级优先级并发缺陷、中文词面模板渲染与 OHF 语料接入路径。
- **审计基准**：先对 `5` 组随机种子 `(0, 1, 42, 123, 2026)` × 每节点 `5` 条（共 `1,400` 条开发骨架）及单种子 `seed=42`（`56` 条开发骨架）执行逐节点启发式语义检查，定位所有复合错误缺失、优先级退化、规则标签误触发、单位提示矛盾、随机分支抽样遗漏与接口/规则声明偏差。

### 4.2 审计发现的问题清单与修复措施

| 类别 | 涉及节点 | 审计发现的问题 | 修复措施 |
| --- | --- | --- | --- |
| **1. 五级优先级复合错误缺失（`REV-01`）** | `L3.priority.unsupported_over_invalid_and_self_corr` | 自纠分支设为有效温度 `25`，`25` 条中仅 `13/25` 同时包含 `unsupported_action` 与 `invalid_parameter`（`seed=42` 未含越界错误）；且节点 `expected_rules` 仅标了 `("R04",)`。 | 改名为 `self_corr_with_unsup_and_invalid`，使两条分支 `100%` 并发包含不支持动作与越界参数（以及自纠路径下的 `R03_self_correction`）；补全 `expected_rules=("R04", "R05")` 并采用 `_pick_branch`。 |
| **2. 冲突优先级覆盖窄与缺失枚举** | `L3.priority.conflicting_over_missing` | 原构建器写死为单一样本（`set_dnd` 冲突 + 缺失 `set_light`），`0/25` 覆盖 `ambiguous_target` 与 `set_climate`，与节点声明的 `("set_light", "set_climate", "set_dnd")` 及 `"missing_parameter 与 ambiguous_target"` 不符。 | 拆为 4 个确定性轮转分支：`dnd_conflict_over_missing_light`、`climate_conflict_over_ambiguous_light`、`intra_climate_conflict_over_ambiguous`、`intra_light_conflict_over_missing`，覆盖全部 3 类接口与两类低优先级缺陷。 |
| **3. 其余优先级节点随机轮转保证** | `L3.priority.invalid_over_missing_and_ambiguous`<br>`L3.priority.missing_over_ambiguous` | 原仅依赖独立 `rng.choice` 或固定单一模板；后者仅覆盖“裸开空调 + 模糊关灯”，未轮换灯具缺参 + 模糊空调场景。 | 统一纳入 `sub_variants` 与 `_pick_branch` 无放回轮转，并扩展 `missing_over_ambiguous` 为 `bare_ac_over_ambiguous_light` 与 `missing_bright_over_ambiguous_climate`。 |
| **4. R02a 覆盖规则误标 `R04` 与分支缺失** | `L2.scene.r02a_override_value` | 构建器保留了冗余 `c2_marker`（`kind="polite_or_context"`），导致非混合/非拒绝场景的 `applied_rules` 错误带入 `"R04"`；同时未覆盖 S01 灯光亮度覆盖分支。 | 删除冗余 `c2_marker` 消除误标 `"R04"`；拆分为 `s01_climate_temp`、`s01_light_brightness`、`s02_climate_temp` 三个轮转分支。 |
| **5. 中文数字单位自相矛盾** | `L1.format.chinese_numeral_units` | 灯光中文数字亮度分支在 `required_markers=["chinese_numeral"]` 下随机抽取 `"%"` 符号而非中文 `"百分之"`。 | 固定灯光亮度分支单位提示为 `"百分之"`，空调温度分支保持 `"℃"` / `"度"` 中文数字表达，通过 `_pick_branch` 在 `climate_chinese_temp` 与 `light_chinese_brightness` 间轮转。 |
| **6. 纯随机分支碰撞与 9+1 接口声明缺口** | `L2.nl.polite_with_control`、`L2.self_corr.{param_fix_valid,retract_invalid_param,retract_unsupported_target,partial_retract_clause}`、`L2.combo.{multi_device_compatible,duplicate_merge}`、`L3.clarify.mixed_valid_and_missing`、`L3.reject.{unsupported_unknown_room,mixed_valid_and_unsupported_task,scene_override_invalid_value,self_corr_final_invalid,conflict_same_attr,conflict_scene_parallel}` 等 | 多个多分支节点此前仅靠 `rng.choice` 独立抽样，在有限预算下存在分支漏抽甚至声明接口（如 `set_ventilation` / 多房间多设备）未全覆盖的风险；同时发现部分部分撤回子句包含被撤回接口需纳入接口审计口径。 | 在 [taxonomy.py](data_engineering/taxonomy.py) 为多分支节点显式补全 `sub_variants: tuple[str, ...]` 元数据，并在 [skeleton_generator.py](data_engineering/skeleton_generator.py) 实现基于确定性轮转洗牌无放回抽样的 `_pick_branch(node, rng, seed, sample_idx)`，确保当 `samples_per_node >= len(sub_variants)` 时实现 `100%` 子分支与 `expected_interfaces` 覆盖。 |
| **7. 分类树规则/接口元数据精确对齐** | `L2.nl.split_same_device_attrs`<br>`L2.self_corr.partial_retract_clause`<br>`L3.reject.unsupported_history_or_relative`<br>`L3.reject.self_corr_final_invalid` | `L2.nl.split_same_device_attrs` 实为 `R08` 等价归约却漏标；`L2.self_corr.partial_retract_clause` 并发触发 `R08` 等价归约却漏标；`unsupported_history_or_relative` 包含纯自然语言历史恢复与查询（不绑定具体动作槽位），原 `expected_interfaces=("set_light","set_climate")` 过严；`self_corr_final_invalid` 漏标 `"R04"`。 | 分别修正为 `expected_rules=("R08",)`、`expected_rules=("R03_self_correction", "R08")`、`expected_interfaces=()`、`expected_rules=("R03_self_correction", "R04")`。 |

### 4.3 新增自动化审计门禁与回归测试

- **自动化审计器**（[skeleton_generator.py](data_engineering/skeleton_generator.py) 与 [__init__.py](data_engineering/__init__.py)）：
  - 新增 `audit_taxonomy_semantic_coverage(skeletons, require_full_branch_coverage=False)` 与 `_collect_skeleton_interfaces(skeleton)`（统计含自纠已撤回子句在内的全部原始接口调用），自动校验单条骨架的 `expected_rules` 子集、优先级并发缺陷、动作数/场景一致性，以及在 `require_full_branch_coverage=True` 时校验全部分支 `sub_variants`、`expected_interfaces` 与优先级低级错误组合多样性。
  - 已将 `"semantic_coverage_audit"` 接入 `compute_coverage_report()` 常规报告输出。
- **回归测试更新**：
  - [test_skeleton_generator.py](tests/test_skeleton_generator.py) 新增 `test_all_56_nodes_semantic_branch_and_priority_coverage_audit`：覆盖 `seed=42` 单种子审计、`L2.scene.r02a_override_value` 不含误标 `"R04"`、5 种子 × 5 样本（1,400 条骨架）通过 `require_full_branch_coverage=True`、`L3.priority.unsupported_over_invalid_and_self_corr` 25/25 并发双缺陷、`L3.priority.conflicting_over_missing` 全 4 分支与 `{missing_parameter, ambiguous_target}` 并发、`"百分之"` 单位提示、1,400 条骨架对应 2,800 条模板候选 `gaps={}` 且 OHF 跨组零冲突。
  - [test_template_candidates.py](tests/test_template_candidates.py) 与 [test_ohf_voice.py](tests/test_ohf_voice.py) 同步更新绑定 `seed=42` 重建骨架的精确文本/真值断言，未放宽任何语义边界约束。

### 4.4 审计修复后复核结论（仅限 `dev_mvp`）

- **全量单元测试**：`.\.venv\Scripts\python.exe -m unittest discover -s tests -v` **88/88 通过（0 失败、0 跳过）**，`python -m data_engineering.ohf_voice_extract --check` 逐字节通过。
- **多种子审计**：`5` 组开发种子 `(0, 1, 42, 123, 2026)` 与独立复核 `4` 组种子 `(19, 314, 2027, 9999)`（共 `9` 组种子 × `5` 样本/节点 = `2,520` 条骨架）均通过 `audit_taxonomy_semantic_coverage(..., require_full_branch_coverage=True)`，结果 `passed=true, violation_count=0`，所有 56 个叶节点真实语义覆盖 `missing_sub_variants=[]`、`missing_interfaces=[]`、`undeclared_sub_variants=[]`、`semantic_mismatch_count=0`。
- **`seed=42` 开发基线审计**：`total_skeletons=56`、56/56 叶节点全覆盖、`contract_audit.failed_count=0`、`evaluator_audit`: `audit_passed=true`, `task_success_rate=1.0`, `canonical_form_compliance_rate=1.0`（`cfcr_denominator=33`）、`unique_combo_groups=24`、`unique_intent_structure_groups=42`、`semantic_coverage_audit.passed=true`；4 份固定开发产物 SHA-256 保持不变。
- **切分与提交边界确认**：全部产物仅写入 `dev_mvp`，未生成任何正式 `train`/`val`/`test` 数据集；经二轮独立复核通过后，允许提交当前开发阶段成果。

### 4.5 独立源码复核（知雨）与 `REV-02` 缺陷闭环

- **首轮独立复核结论**（对象：首轮 `EM-taxonomy-audit-review.zip`，SHA-256 `d89beff04ffeae693c5eebbd677def37d6bc1f5dbb169e1ae36d91cb127bbf5c`）：
  - 原复合错误缺陷（`REV-01`）确认修复；84 项测试通过、1 项因缺可选 `HassIL` 依赖跳过；22 个上游资源哈希及 4 份固定开发产物哈希全部一致；2,240 条等预算压力对照指标完全复现。
  - 独立追加 `19, 314, 2027, 9999` 四组种子 × 每节点 10 条（共 `2,240` 条骨架、`4,480` 条模板候选），零生成缺口。
  - OHF 固定 56 条样本单路覆盖 `27 → 22` 系 `seed=42` 单样本轮换所致，多种子压力对照覆盖保持 `29/56`，不属于已证实的功能退化，本轮不扩充模板。
- **发现缺陷 `REV-02`**：`audit_taxonomy_semantic_coverage` 此前直接读取并信任 `surface_hints.sub_variant` 统计子变体覆盖；故障注入验证表明，将 `L1.light.state_only` 的全部 `off` 骨架替换为合法 `on` 骨架并保留 `off` 标签、互换子变体标签或注入未声明标签时均会被漏检。
- **修复与区分「实际语义覆盖 vs 元数据覆盖」**：
  1. **实际语义覆盖（权威门禁）**：在 [skeleton_generator.py](data_engineering/skeleton_generator.py) 新增纯函数 `_infer_actual_sub_variant()`，**严禁读取 `surface_hints.sub_variant`**，仅基于 `raw_intent`、`canonical_reference` 与 `applied_rules` 对全部 46 个多分支叶节点独立推断真实语义子变体，并据此计算 `per_node_summary[nid]["seen_sub_variants"]` 与 `missing_sub_variants`。
  2. **元数据覆盖（仅作对照观测）**：`per_node_summary[nid]` 新增 `seen_declared_sub_variants`、`undeclared_sub_variants` 与 `semantic_mismatch_count` 字段，将元数据标签统计与真实语义覆盖严格分离。
  3. **单样本强一致性与未知标签拒绝**：无论 `require_full_branch_coverage` 为 `True` 或 `False`，只要出现声明标签与真实语义不一致、缺失必选标签、或向多分支/单分支节点注入未声明标签，审计器均直接判 `passed=False`。
  4. **负向故障注入与历史定点回归测试**：
     - [test_skeleton_generator.py](tests/test_skeleton_generator.py) 新增 `test_semantic_coverage_audit_rejects_fault_injected_sub_variants`，覆盖 `L1.light.state_only` 全 `off` 替换为合法 `on` 保留 `off` 标签、基础与优先级节点标签互换、以及多分支/单分支节点注入未声明标签三类故障注入。
     - [test_template_candidates.py](tests/test_template_candidates.py) 与 [test_ohf_voice.py](tests/test_ohf_voice.py) 分别新增 `test_preserved_historical_branch_semantic_regressions` 与 `test_preserved_historical_branch_ohf_regressions`，独立定点保留因 `seed=42` 单样本基线轮换而被替换的关键历史语义断言。

### 4.6 二轮独立复核验收结论与当前审计器剩余局限

- **二轮独立复核通过**（对象：修订版 `EM-taxonomy-audit-review.zip`，SHA-256 `27a563728cfa15e10bf90331a1736a973bdb29f02bac7f14a6153c12bddcbca8`）：
  - `REV-02` 原始缺陷确认修复；独立环境 `87` 项测试通过、`1` 项因缺少可选 `HassIL` 依赖跳过（项目 `.venv` 复核 `88/88` 全通过）；`11` 组种子共 `3,080` 条骨架审计通过；四份固定 `dev_mvp` 开发产物哈希及审查包哈希全部一致。
- **审计器已知剩余局限（额外故障注入发现）**：
  1. **`L1.light.brightness_boundary_zero`**：当前单分支节点未额外校验 `raw_intent` 中必须显式包含 `brightness == 0` 边界参数，可被普通关灯骨架（`state=False`）替换而不触发审计失败。
  2. **`L2.nl.split_same_device_attrs`**（见 [skeleton_generator.py](data_engineering/skeleton_generator.py#L1631-L1637)）：当前仅检查归约后为单动作且 `len(action_clauses) >= 2`，未校验各原始子句分别携带互补的拆分属性，可被重复完整属性指令替换而不触发审计失败。
- **语义证明边界与后续前置验收要求**：
  - **明确声明**：当前 `audit_taxonomy_semantic_coverage` 属于面向开发阶段的工程门禁检查，**不构成完整的分类语义证明**。
  - **后续治理（已于第五部分前闭环）**：在正式生产入口前置验收中，已在 [skeleton_generator.py](data_engineering/skeleton_generator.py#L1647-L1681) 与 [skeleton_generator.py](data_engineering/skeleton_generator.py#L2091-L2104) 分别补齐 `L2.nl.split_same_device_attrs` 互补拆分属性校验与 `L1.light.brightness_boundary_zero` 显式 `brightness=0` 边界参数校验，并在 [test_skeleton_generator.py](tests/test_skeleton_generator.py#L1324-L1399) 新增负向故障注入回归测试（`test_semantic_coverage_audit_closes_brightness_zero_and_split_attr_gaps`），经独立复核通过关闭。

---

## 五、正式数据生产入口、离线分批外部命题与双阶段测试锁审查记录

### 5.1 复核对象与基线验证结论

- **前序独立源码复核**（对象：初版 `EM-production-pipeline-review.zip`，共 64 个文件，SHA-256：`3b99faae823d65b84e23bf17455a0b0f79c086a88415968c227c39beef4c011`；项目当前基线 `ce7fe25`）：
  - 64 个文件、压缩包哈希一致；93 项测试通过、1 项因可选 `HassIL` 缺失跳过；上述两项 `§4.6` 语义审计缺陷的针对性回归测试通过。
- **发现并关闭的 3 项架构与安全问题（`REV-03` / `REV-04` / `REV-05`）**：

| 编号 | 独立复核发现 | 修复方案与验证依据 |
| --- | --- | --- |
| **`REV-03`** | 仅依赖 `skeleton_id` 唯一性无法拦截“复用同一随机种子或仅修改 `split` 前缀”带来的跨切分内容克隆；且需区分有限状态节点的合理同分布重叠与高自由度节点的直接重复。 | 1. 在 `build_train_val_splits()` 与 `audit_split_isolation()` 中强制 `len({test_seed, train_seed, val_seed}) == 3`；<br>2. 新增不依赖 `split` 前缀的 `skeleton_semantic_fingerprint()`、`normalize_text_surface_core()` 与成对近似重复检测 `is_near_duplicate_pair()` / `find_near_duplicate_pairs()`；<br>3. 对 19 个高自由度叶节点禁止跨切分 `raw_intent` 重叠，对 37 个有限状态节点在两轮抽样中优先避让已用指纹并设置同分布重叠率上限，且组间精确与近似重复均强制为 `0`。 |
| **`REV-04`** | 原数量相等检查在“重复第 1 条候选并删除最后 1 条候选（保持总数不变）”的故障注入下可绕过校验，且缺少分来源/分类别配额门禁。 | 强化 `_audit_single_split()`：强制检查 `skeleton_id` 各自唯一、`candidate_id` 各自唯一、`skeleton_id` 严格 `1:1` 双射、组内无重复/近似重复文本，以及 `expected_source_quotas` 与 `expected_per_source_category_quotas` 完全匹配。 |
| **`REV-05`** | 将 `test_seed`、`test_skeleton_ids` 等敏感字段直接写入共用清单会向 A/B 操作者暴露可辅助重建测试答案的信息；同时自包含 `manifest_sha256` 无法防止“修改字段后同步重算哈希”的伪造。 | 1. 拆分为 `PrivateTestLockManifest`（仅存隔离目录 `test_isolated/`）与 `PublicLeakageGuardManifest`（仅存 `train_val/public_leakage_guard.json`，剔除 `test_seed`、`nl_seed`、`test_skeleton_ids`、`test_text_hashes` 与语义指纹，仅保留非敏感版本、阶段、样本数、组合留出组与自身摘要）；<br>2. 明确声明自包含 `manifest_sha256` 仅作结构校验和，不构成防篡改或访问控制；所有锁定版本与完整性核验均通过 `verify_manifest_trusted_hash()` 比对独立保存的可信 `.sha256` 文件完成；严格校验字段全集、Python 原始 `int`/`bool` 类型、协议版本与内部数量一致性。 |

### 5.2 离线小批量手工外部命题与双阶段测试锁生命周期（遵循 `PROTOCOL.md` §8–§9）

1. **离线小批量手工外部命题工作流**（见 [production_pipeline.py](data_engineering/production_pipeline.py)，不引入任何外部 API 客户端或浏览器自动化）：
   - `init_external_test_workspace()`：默认每批 `batch_size=10`（可配置），500 条正式配额确定性均分给 Astra（250 条：`75/75/50/50`）与 Carbon（250 条：`75/75/50/50`），支持断点续作与重复初始化幂等恢复；
   - `export_next_proposition_batch()`：按批次导出 `*_tasks.jsonl` 与 `*_prompt.md`（**严禁导出 `canonical_reference`**）；
   - `import_proposition_batch()`：强制绑定规则引擎 `canonical_reference`，校验分片来源、批次 `skeleton_id` 精确一一对应、无缺失/多余、无批内及跨批次近似重复（校验失败原子回滚不污染持久化进度）；
   - `get_proposition_workspace_status()` & `seal_external_test_workspace()`：全部分片批次完成导入后统一审计并封存为候选测试锁（`lock_stage="candidate"`）。
2. **候选测试锁 → 模型冻结 → 盲审替换 → 最终验收测试锁生命周期**（`PROTOCOL.md §9.2 & §9.3`）：
   - 阶段一签发的候选锁仅用于解锁并物理隔离 `train`/`val`，**禁止用于正式评估**；
   - `ModelFreezeRecord` 冻结 A/B/Baseline 与评分程序哈希后，`export_blind_review_sheet()` 剥离 `data_source`、`license` 与 `seed` 供盲审；
   - `finalize_test_lock_after_blind_review()` 支持 `approve`、`revise_text` 与保持类别/来源配额及组合留出覆盖的 `replace`，修订/替换后重跑契约、语义覆盖、`evaluator` 与跨切分近似重复审计，并签发 `final_accepted` 锁；
   - **严禁模拟冒充真实人工验收**：开发验证可传入 `review_mode="simulated_dev"`，该路径强制记录 `review_origin="simulated_dev"`、`formal_evaluation_eligible=False` 与 `human_reviewed=False`，且 `verify_lock_for_formal_evaluation()` 默认拒绝非 `formal_human` 终审锁。

### 5.3 本轮验证结论（仅使用小规模开发与模拟样本，未生成正式数据集）

- **回归测试覆盖**：在 [test_production_pipeline.py](tests/test_production_pipeline.py) 与 [test_skeleton_generator.py](tests/test_skeleton_generator.py) 覆盖全部 `REV-03`/`REV-04`/`REV-05` 故障注入、离线小批量断点导出/导入/封存及双阶段盲审替换生命周期验证。
- **全量自检**：`.\.venv\Scripts\python.exe -m data_engineering.ohf_voice_extract --check` 逐字节通过（退出码 `0`）；`.\.venv\Scripts\python.exe -m unittest discover -s tests -v` **97/97 项全部通过（0 跳过、0 失败）**。
- **二轮独立复核通过（知雨）**：修订版 `EM-production-pipeline-review.zip`（64 个文件，SHA-256：`0ac4814b222b7abd8582075baea8eb773de8cea516edb71fb7bad4a6c651b180`）经独立源码复核通过：**96 项测试通过、1 项因可选 `HassIL` 缺失跳过，8 项生产流水线测试全部通过**，审查包及四份固定 `dev_mvp` 产物哈希全部一致，批准提交当前生产流水线工程。

### 5.4 正式测试命题与数据生产操作约束（必须严格遵守）

1. **使用私有测试种子**：正式测试集生成必须使用独立生成的私有随机种子，严禁复用开发或文档示例种子（如 `42`、`731099` 等），且不得写入代码库或向 A/B 操作者泄露。
2. **独立保存可信哈希**：`shard_plan_private.sha256`、`private_test_lock_manifest.sha256`、`private_final_test_lock_manifest.sha256` 等可信 SHA-256 摘要须由实验负责人在离线/独立可信介质单独留存，所有解锁与验收核验必须比对独立可信哈希，不得以清单自包含校验和替代。
3. **严格隔离测试工作区**：正式测试命题工作区与封存产物必须置于 Git 仓库之外的独立隔离目录，严禁提交至 Git，严禁与 A/B 组模型特化环境共享路径、文件或历史上下文。
4. **跨切分审计必须提供完整数据**：后续执行 `build_train_val_splits()`、`audit_split_isolation()` 与 `finalize_test_lock_after_blind_review()` 时，必须同时传入完整的 `isolated_test_candidates`、`train` 与 `val` 数据，确保跨切分成对近似重复与语义指纹审计完整生效。
5. **模型冻结摘要须来自实际文件**：`ModelFreezeRecord` 中的 `group_a_sha256`、`group_b_sha256`、`baseline_config_sha256`、`scorer_sha256` 必须由正式冻结后的实际模型权重、推理配置与评分程序文件逐字节计算，严禁使用占位符或模拟哈希签发 `formal_human` 最终验收锁。




