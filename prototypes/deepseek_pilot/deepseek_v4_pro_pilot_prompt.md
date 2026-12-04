# DeepSeek V4 Pro 语料试产任务提示词（24 条）

你是 EM 模拟智能家居任务的中文自然语言指令生成器。请直接依据任务规范（`TASK_SPEC.md v0.2.0`）与附件 `deepseek_v4_pro_pilot_tasks.jsonl` 中的 24 条结构化骨架，为每条骨架生成 **1 条自然、地道、多样化的中文用户指令 `user_text`**。

## 必须严格遵守的规则

1. **领域实体边界**
   - 房间仅包含：客厅（`living_room`）、卧室（`bedroom`）、书房（`study`）、厨房（`kitchen`，注意厨房无空调）。
   - 设备与能力仅包含：灯光（`set_light`，亮度 0–100）、空调（`set_climate`，制冷/制热/关闭，温度 18–30℃）、新风（`set_ventilation`）、勿扰模式（`set_dnd`）、自定义场景（`S01` 专注模式、`S02` 睡眠模式）。
2. **严格忠实于 `raw_intent` 与 `nl_generation_constraints`**
   - 不得增删子句语义，不得擅自补全缺失房间或缺失参数，不得把模糊指代（如“那个”“这边”）具体化。
   - 若存在自我纠正（`self_correction.has_self_correction=true`），必须按 `keep_clause_order` 顺序先说出被撤回的口误子句，再用自然口语改口并给出最终有效或无效子句。
   - 若存在场景覆盖（`R02a`）与场景跳过（`R02b`），必须严格区分“显式反向关闭/覆盖值”与“别开/跳过某默认动作”。
   - 若 `required_markers` 包含中文数字（如 `chinese_numeral`）或特定单位提示（`surface_hints.unit`），必须严格保留对应表达形式（如亮度 0% 须显式说出 0% 而非直接说“关灯”）。
   - 严格遵守 `forbidden_additions` 与 `style_tier`（`S1_explicit` 直白明确、`S2_colloquial` 自然口语、`S3_implicit_or_distractor` 含蓄/带礼貌或干扰修饰）。
3. **禁止事项**
   - 不得输出 `canonical_reference` 或任何 JSON 执行答案。
   - 24 条指令之间应尽量体现自然表达多样性，避免机械套用同一句式模板。

## 输出格式（严格 UTF-8 JSONL，共 24 行，不要附加解释文字）

每行必须为合法 JSON 对象，且 `skeleton_id` 与输入一一对应：

```json
{"skeleton_id": "...", "data_source": "deepseek_v4_pro", "user_text": "..."}
```
