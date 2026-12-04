# EM 家居指令实验：WSP 与 LoRA SFT

本实验比较两种特化 Qwen3.5-0.8B 的方法。在同一个中文模拟家居任务上，A 组由 Astra 在限定预算内直接编辑模型权重（WSP），B 组用 9,892 条训练指令进行 LoRA 监督微调（SFT），C 为原始基座。模型需要输出符合约定的 JSON，决定执行、澄清或拒绝；执行时还需选对设备、接口和参数。

## 主要结果

| 盲测 | 参评模型 | 整题成功率 |
| --- | --- | --- |
| 第一套 1,000 题 | WSP 三轮 | 9.4%、13.7%、9.6%（平均 10.90%） |
| 同卷 | LoRA SFT 三轮 | 88.0%、90.5%、84.1%（平均 87.53%） |
| 同卷 | 原始基座 | 9.4% |
| 第二套 1,000 题 | 原 A2、新 A2、B2 | 20.2%、21.0%、93.1% |

在探索追试中，A2 参考 B2 的适配器后从 V3 继续编辑。相对 V3，新版本 F6 改对 30 题、改错 22 题，净增 0.8 个百分点；按题计算的双侧精确 McNemar 检验 *p* = 0.332。这一轮同时引入了参考材料和额外编辑预算。结论限于本任务、基座与实验预算。[七模型正式报告](experiments/formal_seven_results.md) · [三模型追试报告](experiments/a2_b2_followup_results.md)

## 运行公开部分

使用 Python 3.12，在仓库根目录安装依赖后运行离线测试。

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

用独立的开发骨架运行中文模板生成器，查看节点覆盖和候选计数。

```sh
python -m data_engineering.run_template_mvp
```

## 仓库导航

| 内容 | 入口 |
| --- | --- |
| 任务、三态决策与评分契约 | [任务规范](TASK_SPEC.md)、[系统提示](prompts/system_prompt.txt)、[响应 Schema](schemas/response.schema.json) |
| 实验设计、隔离和方法限制 | [实验协议](PROTOCOL.md)、[数据定版记录](DATASET_DECISION.md) |
| 数据生成和去重 | [数据工程](data_engineering/)、[开发原型](prototypes/) |
| 确定性评分、配对结果 | [评分器](evaluator/)、[机器可读汇总](experiments/aggregates/) |
| 训练、预检与评估脚本 | [操作清单](TRAINING_CHECKLIST.md)、[脚本](scripts/)、[实验记录](experiments/) |

## 公开范围和复现

此仓库是独立整理的公开快照。可用单元测试和开发样例验证规则、生成与评分逻辑，也可从汇总 JSON 复算报告中的主要指标。重新执行原始盲测需要受控的试卷、模型及运行材料。公开版本提供流程代码，实际部署时请配置自己的模型和数据目录；历史哈希对应原实验使用的文件版本。示例测试种子用于公开演示。

两套正式试卷、历次返工包、单题审核与预测、可能还原试卷的私有计划和实际种子均保留在隔离环境。基座副本、训练检查点、适配器、权重差分与可重放私有交付包未随仓库发布。正式训练与验证语料的再分发授权尚未逐条确认，本版提供其构建代码及统计。账户凭据、本机个人路径和云端会话标识已排除。

OHF-Voice 表达资源的固定版本、上游作者、CC BY 4.0 许可与改编说明见[资源署名](data_engineering/ohf_voice_resources/README.md)。上游许可原文随对应资源保留。

## 许可证

- **原创软件采用 Apache-2.0。** 适用于本仓库发布的原创源码、脚本、测试、配套 Schema 和 Notebook 代码单元。允许商业使用、修改和再分发。再分发时请遵守第 4 条，包括附带许可证、保留适用声明，并在修改过的文件中作出显著说明。[Apache License 2.0 全文](LICENSE)
- **原创研究文档采用 CC BY 4.0。** 适用于 README、任务规范、实验协议、操作清单、研究报告、原创图表及 Notebook 的说明文字。欢迎引用、翻译、改编和商业使用。转载或改编时请署名、链接许可证并说明改动。建议署名为「suqibit，EM-WSP-SFT-Experiment」，并附上所用版本的仓库链接。[CC BY 4.0 全文](LICENSES/CC-BY-4.0.txt) · [许可说明](https://creativecommons.org/licenses/by/4.0/)
- **第三方材料沿用各自许可和署名。** OHF-Voice 中文资源及相应改编适用 CC BY 4.0，复用时请保留上游贡献者署名与改编说明。[OHF 来源及改编记录](data_engineering/ohf_voice_resources/README.md) · [随附上游许可证](data_engineering/ohf_voice_resources/upstream/LICENSE.md)

上述项目授权限于仓库中已发布、且项目有权许可的材料。未公开的模型权重、适配器、训练语料、两套封存试卷及逐题记录均不在授权范围内。
