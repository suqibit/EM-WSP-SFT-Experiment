# A 组 WSP 技术预实验

**2026-11-30 实测结论。** 本机 RTX 4050 上，直接编辑一列 BF16 权重、重载推理、还原基座的流程已走通。消融按预测改变了两条指令的动作 token 分数。基座原先就能正确回答这两条，编辑后自由生成的每个 token 都相同。中文理解和 JSON 正确率的提升尚无证据。Colab L4 Notebook 已准备并在本机校验其内嵌脚本和补丁回放，L4 运行仍待有设备时验证。

本目录独立于公共数据工程。实验使用自行编写的两句壁灯指令、一个临时字段和一个固定的聊天模板。原始基座位于项目的 `models/Qwen3.5-0.8B`。产出的差异、检查点和开发样本仅供本次技术验证，正式实验从原始基座另起。

## 原始研究和工具

| 查阅材料 | 实际实现 | 本次取舍 |
|---|---|---|
| 作者的数学实验 | 三次独立运行分别给 10、25、50 个工具请求。一次生成请求可包含最多 512 次生成，一次 teacher-forced 请求可读取最多 1,024 条文本。50 请求时 MATH-500 从 7.9% 升到 48.1%，同时触及长度上限的比例从 93% 降至 33%。Gemma 后续实验没有显示类似改善。 | 这里研究动作字段和 JSON。分别数工具请求、实际模型调用和样本访问，避免混用原文的 pass 口径。[研究文章](https://rikiyat.github.io/blog/weight-space-programming/) |
| 首轮提示词 | 编辑器在只读基座上调用 `load_original`，`load` 优先读已有编辑，`save_edit` 或 `drop_edit` 管理覆盖。前向接口独立，支持原版、编辑版、配对生成或给定前缀的 logprob、隐层和 MLP 激活。原实验还限制编辑 final norm、词嵌入和全张量统一缩放。 | 复用按名称读取、给定前缀的激活和分数、有限推理。已检查原提示和编辑清单，未导入数学补丁。[首轮提示](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/runs/p50c/turns/t001/prompt.txt) |
| 沙箱和公开边界 | 公共 `harness/sandbox.py` 是围棋示例。它以 bubblewrap 隔离网络与挂载，给 /work 写权限、限制地址空间与运行时间并记录输出。数学实验的 agent harness、前向服务和完整激活工作目录没有发布。 | 本地工具只执行固定 Python 入口，模型离线读取。Windows 上未复刻 Linux 沙箱，也没有可供外部代理执行任意代码的服务。[沙箱源码](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/harness/sandbox.py) · [发布范围](https://github.com/RikiyaT/lm_understand-logs/tree/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math) |
| 差异与评估 | 原作者把 FP32 提交转回 BF16，与实际评估的检查点逐张量比对，按稀疏位值或低秩因子加舍入修正记录。50 请求运行定位 131,072 个候选位置，量化后实际有 130,188 个值变化。Qwen3.5 用 think35 配置、vLLM、固定采样和独立评分。 | 保留整份发布分片，记录修改前后的 BF16 位模式，使用整文件哈希和逐字节核验。预实验关闭 thinking，固定贪心解码，直接解析完整回复并核对字段语义。[差异源码](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/code/make_edit_diff.py) · [评估设置](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/code/profiles.py) |
| Snowflake 辅助复现 | car_astra_programmer 冻结一次编辑答复，再由本地 CPU 评估配对场景。car_policy 校验提示词和权重哈希，按限定格式解析数值修改。其对象是 Kinetix 汽车控制策略。 | 复用先冻结编辑、后比较行为和检查基座身份的设计。没有调用 Snowflake 服务。[调用与冻结](https://github.com/Snowflake-Labs/weight-space-programming/blob/a1bf3cdae16e8e95b322b8a80ea678e7963bc17a/scripts/car_astra_programmer.py) · [数值解析](https://github.com/Snowflake-Labs/weight-space-programming/blob/a1bf3cdae16e8e95b322b8a80ea678e7963bc17a/src/weight_space/car_policy.py) |

## 环境预检和模型盘点

本次会话绑定 Windows 本机。可见默认 Codex Cloud 保存配置，未连接可执行命令的云主机，也未分配 Colab L4。云端的可用内存、磁盘、外网、Python 和整包下载能力均待实测。本机物理内存 16,898,883,584 B，初检可用约 4.23 GiB，D 盘可用约 32.5 GiB。RTX 4050 Laptop 总显存 6,141 MiB，初检空闲 4,383 MiB。项目原 .venv 的 Python 启动失败，独立的 CPython 3.12.14 可运行。GitHub 的普通沙箱连接被拒，允许的只读网络请求成功。对 Hugging Face 固定版本的权重请求开头 8 字节，收到 HTTP 206 和 8 字节，耗时 3.84 秒。本机完整文件使用已有下载，未将范围请求外推为一次完整下载。

本地缓存标明模型版本 `2fc06364715b967f1860aea9cf38778875588b17`，与数学实验使用的基座版本相同。实测分片 SHA-256 为 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`，与本地下载元信息一致。总长 1,746,942,600 B。磁盘分片有 488 个张量、873,438,784 个标量。以下数目按实际存储计数，共享输出头只计一次。[固定模型版本](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)

| 模块 | 张量 | 存储标量 | 结构 |
|---|---:|---:|---|
| 语言主干 | 320 | 752,393,024 | 隐层宽 1,024，24 层。每四层包含三层 Gated DeltaNet 和一层带输出门控的全注意力。前者有 16 个 128 维头，后者有 8 个查询头和 2 个 KV 头，头维 256。每层 SwiGLU 中间维度 3,584。 |
| 视觉编码器 | 153 | 100,592,896 | 12 层，宽 768，经连接模块映射到 1,024。文本探针不输入图像。 |
| 多 token 预测模块 MTP | 15 | 20,452,864 | 保留发布版辅助权重，常规逐 token 解码不使用该模块。 |

全量扫描得到 452 个 BF16 张量和 36 个 FP32 张量。共享词嵌入形状为 248,320 × 1,024，占 254,279,680 个标量，其标准差为 0.01970，取值范围为 −0.1875 到 0.23047。最后一层 MLP 写回矩阵形状为 1,024 × 3,584，标准差为 0.00857，范围为 −0.29102 到 0.33789。逐张量形状、类型、计数、极值、均值、RMS、标准差、零值数量均在 `inventory.json`。

## 探针和预算

`probe.py` 只内置两条开发指令。每个检查点各做两次自由生成和两次固定前缀读取。自由生成每次最多 14 个新 token，保留原文、token ID、停止状态、JSON 解析结果和字段匹配结果。前缀读取使用相同对话，补上 `{"lamp":"`，测量随后两个动作 token 的 logit 差，并用钩子记录最后一层 MLP 输入到 down projection 的激活。前缀分数衡量字段已开始时的词选择，自由生成才检验模型能否自行写出 JSON。

两版本共用一个 SQLite 预算，最多 8 个样本请求、64 次实际模型调用，每次调用前先计数，失败尝试也占用预算。每次输入均为单条，不使用 KV 缓存，重算的上下文计入输入 token 数。所有推理都在 inference_mode 下进行，模型设为 eval 并冻结参数。计算各列对两种输入的写回差异用于观察激活，没有循环试改候选列或系数。两条指令同时用于诊断和复查，不能据此估计泛化成绩。


校验结果见顶部实测摘要。回放需要操作者自行提供权重与差分。
