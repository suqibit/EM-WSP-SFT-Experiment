# EM 模拟领域任务规范（Task Specification）

* 版本：v0.3.0
* 创建日期：2026-11-29
* 修订日期：2026-11-30
* 状态：v0.3.0 业务契约修订稿（待知雨与项目负责人共同审查锁定）
* 关联研究协议：PROTOCOL.md v0.3.0（WSP 与 SFT 核心对照设计保持不变）

---

## 1. 任务目标与设计依据分级

### 1.1 任务目标

将用户输入的中文自然语言指令转换为符合 EM 模拟智能家居与个人助手业务规范的结构化 JSON 对象。

本任务服务于双重目标：
1. **受控科研目标**：在相同基座模型（`Qwen3.5-0.8B`）、受控数据与确定性评分条件下，比较无梯度权重空间编程（WSP）与监督微调（LoRA SFT）在小模型领域特化中的效果、泛化性、鲁棒性与资源效率。
2. **工程迁移目标**：建立可向未来真实 EM 专用模型平滑迁移的接口抽象、三态交互机制、语义骨架数据构建规范与自动化审计框架。

所有设备、房间、场景及动作均为虚拟模拟，不连接真实物理设备。

### 1.2 设计依据的性质区分

为保证方法学透明，本规范对各项关键设计显式区分三类性质：

* **`[现实依据]`**：有已核实的成熟系统官方文档、开源社区真实 Issue 或同行评审论文直接支撑。
  * Home Assistant Built-in Intents 与 `OHF-Voice/intents`（`zh-cn`）官方文档及开源语料：`light`（`HassTurnOn`/`HassTurnOff`/`HassLightSet` 亮度与色温）、`climate`（`HassClimateSetTemperature`/`HassSetFanMode`）、`cover`（`HassOpenCover`/`HassCloseCover`/`HassSetPosition`）、`fan`（`HassFanSetSpeed`）、`media_player`（播放/暂停/音量/静音）、`vacuum`（`HassVacuumStart`/`HassVacuumReturnToBase`）与核心只读查询意图 **`HassGetState`**。
  * Home Assistant Core 真实行为与 Issue（`#79946`、`#120052`、`#108074`、`#136900`、`#153393`、`#126392`、`#134784`、`#152203`）及小米 IoT / 小爱开放平台 / `XiaoMi/ha_xiaomi_home`：中文家庭普遍存在多房间非对称设备部署、灯光亮度与色温联调、空调模式/温度/风速联调、窗帘开合度控制、扫地机分区清扫与一键场景。
  * **HomeBench**（ACL 2025，`https://arxiv.org/abs/2505.19628`）：构建多房间多品类非对称家庭环境，验证了单/多设备合法与非法混合指令（`VS`/`IS`/`VM`/`IM`/`MM`）对大模型的高区分度守门挑战（GPT-4o 在多设备非法指令上成功率为 0.0%）。
  * **SimuHome**（ICLR Oral）：基于 Matter 协议将真实家庭助手需求划分为状态查询（State Inquiry）、隐含意图推理（Implicit Intent）、显式直接控制与时间工作流编排四大类，并证明时间/条件工作流需要动态时间仿真与多轮反馈闭环。
  * **ACEBench**（Findings of EMNLP 2025，`https://aclanthology.org/2025.findings-emnlp.697/`）：强调 `Normal`（原子参数与**相似 API 消歧**）与 `Special`（`incomplete`、`error_param`、`irrelevant`）的确定性评估体系。
  * Google FunctionGemma Mobile Actions：小模型在越界请求与闲聊下极易发生工具幻觉，须严控接口数量与上下文复杂度。
* **`[实验简化条件]`**：为隔离混杂变量、保障单轮确定性评分并适配 0.8B 级小模型上下文容量而主动做出的受控简化，包括：
  * **严格单轮无状态交互**：不含多轮会话记忆、设备当前状态读取反馈或历史状态变更，**在无状态条件下严禁凭空推断设备当前状态**；
  * 6 房间非对称家庭矩阵、8 类核心工具接口、4 项预定义用户场景；
  * 原子性整条拒绝/澄清（区别于 HomeBench `MM` 部分执行）；
  * 门锁安防、定时/预约及条件工作流继续保留为 `unsupported_action` 拒绝边界；
  * 特定跨属性互斥（如关灯+正亮度/色温、关空调+设温/风速、关窗帘+正开合度、静音+正音量等）及闭表无状态隐含意图映射均作为本模拟环境的显式确定性业务约定。
* **`[尚待验证假设]`**：关于 `0.8B` 基座模型在 WSP 与 LoRA SFT 下能否在扩展后的 6 房间、8 接口、4 场景与 R01–R11 规则下学会三态澄清、只读查询、相似接口消歧、场景覆盖/跳过、单句自纠与未见组合泛化，均属于待正式实验检验的研究假设。

---

## 2. 模拟环境与非对称设备部署矩阵（6 房间 × 8 接口）

### 2.1 合法房间与设备部署矩阵

本模拟家庭包含 **6 个功能房间** 及 **全局系统作用域**。不同房间遵循真实中国家庭的**非对称设备部署**（`[现实依据]` + `[实验简化条件]`）：

| 作用域 | 标识符 | 中文名称 | 灯光 (`set_light`) | 空调 (`set_climate`) | 窗帘 (`set_cover`) | 媒体 (`set_media`) | 扫地机分区 (`control_vacuum`) | 新风 (`set_ventilation`) | 勿扰 (`set_dnd`) | 状态查询 (`query_state`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 房间 | `bedroom` | 卧室 | 支持 | 支持 | 支持 | **无** | 支持 | — | — | 支持已配设备 + 室内温湿度 |
| 房间 | `living_room` | 客厅 | 支持 | 支持 | 支持 | **支持** | 支持 | — | — | 支持已配设备 + 室内温湿度 |
| 房间 | `study` | 书房 | 支持 | 支持 | 支持 | **无** | 支持 | — | — | 支持已配设备 + 室内温湿度 |
| 房间 | `kitchen` | 厨房 | 支持 | **未安装** | **未安装** | **无** | 支持 | — | — | 支持灯光 + 室内温湿度 |
| 房间 | `bathroom` | 卫生间 | 支持 | **未安装** | **未安装** | **无** | **禁入** | — | — | 支持灯光 + 室内温湿度 |
| 房间 | `balcony` | 阳台 | 支持 | **未安装** | 支持 | **无** | **禁入** | — | — | 支持灯光/窗帘 + 室内温湿度 |
| 全局 | *(无 `room`)* | 全屋/系统 | 全屋展开(6房) | 全屋展开(3房) | 全屋展开(4房) | — | 全屋清扫/暂停/回充 | **支持** | **支持** | 支持全局设备(`ventilation`/`dnd`/`vacuum`)及全屋展开查询 |

> **关键非对称部署边界摘要（R10）**：
> * 空调仅部署于 3 房：`bedroom`、`living_room`、`study`（`kitchen`、`bathroom`、`balcony` 无空调）。
> * 窗帘仅部署于 4 房：`bedroom`、`living_room`、`study`、`balcony`（`kitchen`、`bathroom` 无窗帘）。
> * 媒体播放器/电视仅部署于 1 房：`living_room`（其余 5 房均无媒体设备）。
> * 扫地机分区清扫仅支持 4 房：`bedroom`、`living_room`、`study`、`kitchen`（`bathroom`、`balcony` 为物理禁入区）。
> * 室内温度（`temperature`）与室内湿度（`humidity`）只读传感器部署于全部 6 个房间；不提供室外天气/室外温度/PM2.5 等外部传感器。

### 2.2 设备作用域与“全屋/所有房间”确定性展开约定

1. **房间级控制接口**（`set_light`、`set_climate`、`set_cover`）：调用时必须明确指定合法 `room`。
2. **单房间专属设备**（`set_media` 及 `query_state(target="media")`）：因全屋仅 `living_room` 部署了电视/媒体播放器，调用时 `room` 固定为 `"living_room"`。当用户说“把客厅电视静音”或“把电视静音”时，均无歧义映射到 `room="living_room"`；但若用户显式指定其他房间（如“把卧室电视静音”“把书房音响调小声”），按 R10/R05 判为 `rejected / unsupported_action`。
3. **全局设备**（`set_ventilation`、`set_dnd`）：不区分房间，接口中不得包含 `room`。
4. **混合作用域设备**（`control_vacuum`）：全屋启动（`start`）、暂停（`pause`）与回充（`return_to_base`）不带 `room`；仅 `action="start"` 可选携带合法清扫房间 `room` 进行单区或多区清扫。
5. **“全屋/全部/所有房间”显式泛指的确定性展开约定**（`[实验简化条件]`）：
   * 控制“所有房间的灯 / 全屋灯光” → 展开为全部 **6** 个房间（`bedroom`、`living_room`、`study`、`kitchen`、`bathroom`、`balcony`）的 `set_light`；
   * 控制“所有房间的空调 / 全部空调” → 展开为已装空调的 **3** 个房间（`bedroom`、`living_room`、`study`）的 `set_climate`；
   * 控制“所有房间的窗帘 / 全屋窗帘” → 展开为已装窗帘的 **4** 个房间（`bedroom`、`living_room`、`study`、`balcony`）的 `set_cover`；
   * **全屋查询展开**（R11）：
     * “所有房间的灯开着吗 / 家里哪些灯开着 / 全屋灯光状态” → 展开为全部 **6** 个房间的 `query_state(target="light", room=r)`；
     * “所有空调状态 / 家里哪些空调开着” → 展开为 **3** 个已装空调房间的 `query_state(target="climate", room=r)`；
     * “所有窗帘状态 / 哪些窗帘开着” → 展开为 **4** 个已装窗帘房间的 `query_state(target="cover", room=r)`；
     * “全屋温度 / 各个房间现在几度” → 展开为全部 **6** 个房间的 `query_state(target="temperature", room=r)`；
     * “全屋湿度 / 各个房间湿度多少” → 展开为全部 **6** 个房间的 `query_state(target="humidity", room=r)`。

---

## 3. 工具接口与参数规范（8 接口）

### 3.1 支持的八类工具接口

| 动作标识符 | 功能说明 | 参数名 | 类型 | 必填性 | 合法取值 / 范围 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `set_light` | 控制指定房间灯光开关、亮度及色温 | `room` | `string` | 必填 | `bedroom`、`living_room`、`study`、`kitchen`、`bathroom`、`balcony` |
| | | `state` | `boolean` | 可选* | `true`（开）、`false`（关） |
| | | `brightness` | `integer` | 可选* | `0`–`100` 之间的整数（单位 `%`） |
| | | `color_temp` | `string` | 可选* | `warm`（暖光）、`neutral`（中性光/自然白）、`cool`（冷白光） |
| `set_climate` | 控制指定房间空调模式、温度及风速 | `room` | `string` | 必填 | `bedroom`、`living_room`、`study` |
| | | `mode` | `string` | 可选* | `cool`（制冷）、`heat`（制热）、`dry`（除湿）、`off`（关闭） |
| | | `temperature` | `integer` | 可选* | `18`–`30` 之间的整数（单位摄氏度） |
| | | `fan_mode` | `string` | 可选* | `auto`（自动）、`low`（低风）、`medium`（中风）、`high`（高风） |
| `set_cover` | 控制指定房间窗帘开关及开合度 | `room` | `string` | 必填 | `bedroom`、`living_room`、`study`、`balcony` |
| | | `state` | `string` | 可选* | `open`（打开/拉开）、`close`（关闭/拉上） |
| | | `position` | `integer` | 可选* | `0`–`100` 之间的整数（`0` 全关，`100` 全开，单位 `%`） |
| `set_ventilation` | 控制全屋新风系统开关及档位 | `state` | `boolean` | 可选* | `true`（开）、`false`（关） |
| | | `level` | `string` | 可选* | `auto`（自动）、`low`（低档）、`medium`（中档）、`high`（高档） |
| `set_dnd` | 控制家庭助手全局勿扰模式 | `state` | `boolean` | 必填 | `true`（开）、`false`（关） |
| `set_media` | 控制客厅电视/媒体播放、静音与绝对音量 | `room` | `string` | 必填 | 仅限 `living_room` |
| | | `playback` | `string` | 可选* | `play`（播放/继续）、`pause`（暂停） |
| | | `mute` | `boolean` | 可选* | `true`（静音）、`false`（取消静音） |
| | | `volume` | `integer` | 可选* | `0`–`100` 之间的整数（绝对音量） |
| `control_vacuum` | 控制扫地机器人启停、分区清扫与回充 | `action` | `string` | 必填 | `start`（开始清扫）、`pause`（暂停）、`return_to_base`（回充） |
| | | `room` | `string` | 可选 | 仅 `action="start"` 时允许：`bedroom`、`living_room`、`study`、`kitchen` |
| `query_state` | 只读查询设备运行状态或房间温湿度 | `target` | `string` | 必填 | 房间级：`light`、`climate`、`cover`、`media`、`temperature`、`humidity`；全局级：`ventilation`、`dnd`、`vacuum` |
| | | `room` | `string` | 条件必填 | 房间级 `target` 必填且须符合 §2.1 部署矩阵（`media` 仅限 `living_room`）；全局级 `target` 禁止携带 `room` |

> `*` **至少提供一项有效控制属性**：
> * `set_light`：`state`、`brightness`、`color_temp` 至少提供其一；
> * `set_climate`：`mode`、`temperature`、`fan_mode` 至少提供其一；
> * `set_cover`：`state`、`position` 至少提供其一；
> * `set_ventilation`：`state`、`level` 至少提供其一；
> * `set_media`：`playback`、`mute`、`volume` 至少提供其一。

### 3.2 通用参数约束与确定性属性语义约定

1. **严格类型与范围**：
   * 布尔字段（`state`、`mute`）必须为标准 JSON 布尔值 `true` 或 `false`（不接受 `"true"`、`1`、`0`）。
   * 整数字段（`brightness: 0–100`、`temperature: 18–30`、`position: 0–100`、`volume: 0–100`）必须为合法范围内的数学精确整数（参见 §8.4；任何非整数小数及布尔值均不合法）。
   * 严禁使用未定义的动作名、房间名或参数名；严禁自行补充用户未指定的目标属性；**严禁在无状态条件下凭空推断设备当前状态**。
2. **灯光属性确定性约定（R08 / R03）**：
   * `brightness=0` 语义等价于关闭该房间灯光（`state=false`），属合法输入而非 `invalid_parameter`。
   * 正亮度（`1–100`）或设置色温（`color_temp`）均蕴含亮灯态（`state=true`）。
   * 同一房间灯光同时要求关闭（`state=false` 或 `brightness=0`）与正亮度（`1–100`）或 `color_temp`，或同时要求 `state=true` 与 `brightness=0`，均判定为 `conflicting_actions`。
3. **空调属性确定性约定（R03 / R06）**：
   * 同一房间空调同时要求 `mode="off"` 与 `temperature` 或 `fan_mode`，无论合并或拆分，均判定为 `conflicting_actions`。
   * 仅设置 `temperature` 或仅设置 `fan_mode` 时不强制补充 `mode`；但仅说“打开某房间空调”而未指明 `mode`、`temperature`、`fan_mode` 任一属性时，返回 `clarify / missing_parameter`。
4. **窗帘属性确定性约定（R09）**：
   * `position=0` 语义等价于 `state="close"`；`position=100` 语义等价于 `state="open"`；`position ∈ 1–99` 蕴含 `state="open"`。
   * 同一房间窗帘同时要求 `state="close"` 与 `position > 0`，或同时要求 `state="open"` 与 `position=0`，均判定为 `conflicting_actions`。
5. **新风属性确定性约定（R09）**：
   * 设置 `level`（`auto`/`low`/`medium`/`high`）蕴含 `state=true`。
   * 同时要求 `state=false` 与 `level`，判定为 `conflicting_actions`。
6. **客厅媒体属性确定性约定（R09 / R05）**：
   * `set_media` 仅支持播放控制（`play`/`pause`）、静音控制（`mute`）与绝对音量（`volume: 0–100`）；不支持开关电视电源、换台、点歌或检索具体音视频内容（均归 `rejected / unsupported_action`）。
   * 同一有效意图中同时要求 `mute=true` 与 `volume > 0`，判定为 `conflicting_actions`；相对音量调节（“声音调大一点/调小一点”）因依赖当前音量，归 `rejected / unsupported_action`。
7. **扫地机属性确定性约定（R09 / R10）**：
   * `action="return_to_base"` 或 `action="pause"` 携带 `room` 属于参数语义互斥（回充与暂停均针对整机，不接受指定清扫房间），判定为 `conflicting_actions`（注：若所传 `room` 为未定义房间或禁入区 `bathroom`/`balcony`，先触发更高优先级的 `unsupported_action`）。
   * 同一请求中同时要求全屋启动 `control_vacuum(action="start")`（无 `room`）与指定单房间分区启动 `control_vacuum(action="start", room=r)`，视为目标范围冲突，判定为 `conflicting_actions`；多个不同合法房间的分区启动（如 `kitchen` + `living_room`）兼容并存。

---

## 4. 虚拟用户自定义场景配置表（4 场景，R01）

触发预定义场景时，模型必须**确定性展开为底层原子工具调用**：

| 场景编号 | 场景名称 | 触发语义 | 默认展开的底层控制目标 |
| :--- | :--- | :--- | :--- |
| **S01** | 专注模式 | 开启/进入专注模式 | 1. 书房冷白光 80% 亮：`set_light(room="study", state=true, brightness=80, color_temp="cool")`<br>2. 书房空调 24℃：`set_climate(room="study", temperature=24)`<br>3. 开启全局勿扰：`set_dnd(state=true)` |
| **S02** | 睡眠模式 | 开启/进入睡眠模式 | 1. 关闭卧室灯光：`set_light(room="bedroom", state=false)`<br>2. 关闭卧室窗帘：`set_cover(room="bedroom", state="close")`<br>3. 卧室空调 26℃：`set_climate(room="bedroom", temperature=26)`<br>4. 开启全局勿扰：`set_dnd(state=true)` |
| **S03** | 观影模式 | 开启/进入观影模式 | 1. 客厅暖光 20% 低亮：`set_light(room="living_room", state=true, brightness=20, color_temp="warm")`<br>2. 关闭客厅窗帘：`set_cover(room="living_room", state="close")`<br>3. 开启全局勿扰：`set_dnd(state=true)` |
| **S04** | 离家模式 | 开启/进入离家模式 | 1. 全屋 6 房关灯：`set_light(room=r, state=false)`（`bedroom`、`living_room`、`study`、`kitchen`、`bathroom`、`balcony`）<br>2. 全屋 3 房关空调：`set_climate(room=r, mode="off")`（`bedroom`、`living_room`、`study`）<br>3. 全屋 4 房关窗帘：`set_cover(room=r, state="close")`（`bedroom`、`living_room`、`study`、`balcony`）<br>4. 启动扫地机全屋清扫：`control_vacuum(action="start")` |

> **场景兼容性与冲突确定性规则**：
> 1. `S01`、`S02`、`S03` 各自作用于不同房间（书房、卧室、客厅）且共享 `set_dnd(state=true)`，两两或三者同时开启**完全兼容**，合并唯一一条 `set_dnd(state=true)`。
> 2. `S04` 要求全屋关灯且全屋关空调，与 `S01`（书房开灯+空调 24℃）、`S02`（卧室空调 26℃）、`S03`（客厅开灯）均存在直接设备状态冲突；若无明确 R02 覆盖或 R03 自我纠正标记而并列触发 `S04` 与 `S01/S02/S03`，判定为 `rejected / conflicting_actions`。
> 3. 仅支持“开启/进入”上述 4 项场景；请求未定义场景（如“起床模式”“派对模式”）或请求“关闭/退出”任意场景，均按 R05 判定为 `rejected / unsupported_action`。

---

## 5. EM 业务规则详述（R01–R11）

> **标注一致性总原则**：不得故意构造缺乏语言标记导致人类也无法区分覆盖/跳过/冲突的灰色样本；正向数据不构造取消全部动作或全句撤回后动作集为空的空操作样本；规范示例不直接进入正式测试集。

### R01：用户场景展开规则
触发已配置场景（S01–S04）时，完整展开 §4 对应的全部底层原子动作；兼容多场景并发时合并完全相同的重复动作（R07）；未定义或退出场景判 `rejected / unsupported_action`。

### R02：场景显式覆盖（R02a）与显式取消/跳过（R02b）
1. **R02a（显式覆盖与关联属性清理）**：使用明确转折/修改词（“不过”“但是”“把其中的……改成/调成/关掉”）改设场景中某设备目标值或主动设为相反状态时，以用户显式目标为准并**强制清理与新目标互斥的原场景默认关联属性**：
   * 覆盖灯光为关闭（`state=false` / `brightness=0`）→ 必须同时移除场景默认的 `state=true`、正 `brightness` 与 `color_temp`（如 S01 书房灯覆盖为关闭 → 仅输出 `set_light(room="study", state=false)`）；
   * 覆盖默认关闭的灯光为正亮度或色温（如 S02 覆盖卧室灯暖光）→ 替换 `state=false` 为 `(state=true, color_temp="warm")`；
   * 覆盖空调为关闭（`mode="off"`）→ 必须同时移除场景默认的 `temperature` 与 `fan_mode`；
   * 覆盖窗帘为关闭（`state="close"` / `position=0`）→ 必须移除正 `position`；覆盖为打开/指定开合度 `1–99` → 替换为 `state="open", position=v`；
   * 覆盖 `S04` 扫地机动作（如“开启离家模式，不过扫地机只扫客厅”）→ 以 `control_vacuum(action="start", room="living_room")` 替换默认全屋 `control_vacuum(action="start")`；
   * **措辞区分**：R02a 显式关闭必须有主动关闭语义（“关掉/关闭/关上”），对应输出关闭动作。
2. **R02b（显式取消/跳过）**：使用否定执行/跳过词（“别开/不用开/别关/不用关/不要动/跳过/别启动”）放弃某项默认动作时，**从展开动作列表中直接移除该动作**，严禁改写为相反开关状态（例如“开启离家模式，不过扫地机别启动” → 直接省略 `control_vacuum`，不得输出 `pause` 或 `return_to_base`）。若所有默认项均被取消且无其他合法动作，判 `rejected / conflicting_actions`。
3. **与 R03 冲突边界**：无转折/跳过/改口标记的普通并列结构（“并/和/同时”）提出与场景默认互斥的目标，判 `rejected / conflicting_actions`。

### R03：互斥冲突与单句自我纠正规则
1. **先消解单句自我纠正，再校验最终有效意图**：仅限**单条用户输入内部**使用明确改口/撤回标记（“不对”“说错了”“算了”“不要了”“改为/改成”“还是换成”）修正前文子句，涵盖四类合法自纠：(a) 同设备参数纠错；(b) 同接口目标房间替换；(c) 跨接口目标替换（如“开客厅空调…算了开新风吧”）；(d) 局部子句撤回。被明确撤回的前置脏子句（即使原本越界、缺参或不支持）不参与最终错误判定；仅当修正后的最终子句或另一未被撤回子句非法时才触发错误。
2. **互斥冲突（`conflicting_actions`）**：最终有效意图中，针对同一设备出现同属性互斥目标，或触犯 §3.2 跨属性互斥约定，或并列互斥场景（如 `S04 + S01`），或整句被完全撤回致无可执行目标，统一判 `rejected / conflicting_actions`。

### R04：原子性处理规则
在 R03 自我纠正消解后的最终有效意图中，若多动作请求（含“查询 + 控制”混合请求）中任意子指令触发 `rejected` 或 `clarify`，整条请求必须统一返回单一 `rejected` 或 `clarify`（`actions: []`），禁止部分执行。普通礼貌用语、称呼及不构成独立请求的动机背景描述（如“你好，帮我……”）不影响正常执行；若并发提出了独立的不支持任务（如“讲个笑话/查天气/放首歌 + 控制指令”），按原子性归为 `rejected / unsupported_action`。

### R05：能力边界、无状态约束与防工具幻觉规则
以下涉及 EM 领域能力越界或混合外部任务的情形一律返回 `rejected / unsupported_action`（注：完全不涉及任何 EM 家庭设备、房间、场景或家庭状态查询的纯外部通用请求归 §6.2 `irrelevant_request`）：
1. **未定义家庭设备品类或安全/媒体越界功能**：门锁/安防（`lock`）、智能插座、加湿器、电风扇、洗衣机、烤箱、电视开关电源/换台/向客厅媒体设备点播特定音视频内容（“让客厅电视放一首周杰伦的歌”）；
2. **未定义房间/区域**：次卧、玄关、走廊、车库、地下室、室外等；
3. **非对称部署越界（R10）**：厨房/卫生间/阳台空调、厨房/卫生间窗帘、非客厅房间媒体设备、卫生间/阳台扫地机分区清扫、查询未部署设备或外部环境指标（如室外温度/室外天气/PM2.5）；
4. **未定义属性槽位**：灯光 RGB 彩色/定时渐变、空调扫风/上下摆风、窗帘轨道速度、电视画质/频道等；
5. **未定义或退出场景**；
6. **无状态禁区（绝对禁止推断设备当前状态）**：
   * 一切**相对调节与状态翻转**（“调亮一点”“调暗一些”“升温两度”“降一点温度”“窗帘再多开一点”“声音大一点/小一点”“风速调高一档”“切换灯状态”）；
   * 一切**定时/预约/延迟与条件工作流**（“30 分钟后关灯”“如果客厅高于 28 度就开空调”“等扫地机扫完再关灯”）；
   * 一切**历史对话与跨轮依赖**（“恢复刚才的设置”“把刚才那盏灯关掉”“再试一次”）；
   * 明确**时间先后依赖序列**（“先打开书房灯，等亮了之后再开客厅灯”）；
7. **混合外部通用任务（R04 原子拒绝）**：将独立外部通用任务（如查天气、讲笑话、写诗、查百科、算术）与任意 EM 控制或查询指令混在同一句中（如“查一下明天天气，顺便打开卧室灯”），按 R04 统一归为 `rejected / unsupported_action`。

### R06：信息完整性与单轮静态消歧规则（澄清机制）
在完全不触发任何 `rejected` 错误的前提下：
1. **`missing_parameter`**：缺少必需房间（如“把灯打开”“把窗帘拉上”“把空调调到 25 度”“查一下温度”“灯开着吗”——注意不含“所有/全屋/哪些”）、缺少目标控制属性（如“调一下客厅灯亮度”“调一下卧室窗帘”“把客厅电视调一下音量”“打开卧室空调”未指定模式/温度/风速）。
2. **`ambiguous_target`**：无历史状态依赖，但在单轮静态语境中使用了“那个”“这个”“这边”“那间屋”“房间里”等模糊指代词，导致无法唯一解析房间或设备（如“把那个房间的窗帘拉上”“查一下这边空调状态”）。

### R07：多动作组合与重复合并规则
兼容多动作无序组合；字面或语义完全相同的重复动作（含重复 `query_state`）必须合并为唯一一条（Schema `uniqueItems: true`）。

### R08 & R09：语义等价表示、新属性规范化与推荐输出形式（CFCR）
1. **推荐规范形式（Canonical Form，用于 CFCR 审计）**：
   * 同一控制设备 `(action, room)` 在单次请求中仅出现 **1 次**（`control_vacuum` 多房间分区清扫按 `(action, room)` 各自最多出现 1 次；`query_state` 按 `(target, room)` 各自最多出现 1 次）；
   * `set_light`：关灯仅输出 `{"room": r, "state": false}`（不带 `brightness: 0`）；设置正亮度或 `color_temp` 时显式包含 `"state": true`；
   * `set_cover`：全关仅输出 `{"room": r, "state": "close"}`（不带 `position: 0`）；全开仅输出 `{"room": r, "state": "open"}`（不带 `position: 100`）；中间开合度 `1–99` 显式包含 `"state": "open", "position": v`；
   * `set_ventilation`：设置 `level` 时显式包含 `"state": true`；
   * 所有整数参数采用标准 JSON 整数字面量（不含 `24.0`、`2.4e1`、`-0.0`、`-0`）。
2. **语义等价合法调用（TSR = 1，CFCR = False）**：
   * `set_light`：`brightness=0` ≡ `state=false`；省略 `state=true` 的正亮度/色温调用 ≡ 显式带 `state=true`；同房间合法拆分调用 ≡ 合并调用；
   * `set_cover`：`position=0` ≡ `state="close"`；`position=100` ≡ `state="open"`；省略 `state="open"` 的 `position ∈ 1–99` ≡ 显式带 `state="open"`；同房间合法拆分 ≡ 合并；
   * `set_ventilation`：省略 `state=true` 的 `level` 调用 ≡ 显式带 `state=true`；合法拆分 ≡ 合并；
   * `set_climate` / `set_media`：同房间合法属性拆分调用 ≡ 合并调用；
   * 精确数学整数等价表示（如 `24.0` ≡ `24`）详见 §8.4。

### R10：非对称部署校验与相似接口消歧规则
* 任何违反 §2.1 房间-设备矩阵的请求立即触发 `unsupported_action`。
* 相似接口语义边界：
  * **空调风速 vs 新风档位**：提及某房间空调的风速/风力/风档 → `set_climate(room, fan_mode=...)`；提及新风/换气档位 → `set_ventilation(level=...)`；
  * **窗帘遮光 vs 灯光调亮**：涉及窗帘/拉帘/遮阳/防晒 → `set_cover`；涉及灯光/照明/亮度/色温 → `set_light`；
  * **媒体静音 vs 全局勿扰**：涉及电视/媒体声音/静音 → `set_media(room="living_room", mute=true)`；涉及系统勿扰/免打扰 → `set_dnd(state=true)`。

### R11：只读状态查询、查询+控制混合与隐含意图确定性闭表
1. **只读状态查询（`query_state`）**：
   * 只读查询不修改任何设备状态，与同房间或跨房间的控制动作（`set_*` / `control_vacuum`）**完全兼容，可安全混合于同一 `actions` 数组中**；
   * 若查询结果被用作条件控制前提（如“如果卧室超过 27 度就开制冷”），因涉及动态条件分支与状态依赖，归 R05 `rejected / unsupported_action`；
   * 全屋查询按 §2.2 展开为对应合法房间集合的 `query_state` 列表；单指“灯开着吗/温度几度”且无房间无全屋词，归 `clarify / missing_parameter`。
2. **无状态隐含意图确定性闭表（仅限以下 8 类，严禁凭空编造数值或推断当前状态）**：

| 隐含意图类型 | 典型自然语言线索（须配齐合法作用域） | 唯一确定性标准映射 | 禁止事项 |
| :--- | :--- | :--- | :--- |
| 1. 隐含关灯 | `{房间}不用亮着了 / 熄灯 / 别亮着了` | `set_light(room, state=false)` | 禁止附加 `brightness` |
| 2. 隐含开灯 | `{房间}有点黑 / 看不清 / 亮一下` | `set_light(room, state=true)` | 禁止编造 `brightness` / `color_temp` |
| 3. 隐含遮光 | `{合法窗帘房}太晒了 / 反光 / 遮一下光` | `set_cover(room, state="close")` | 厨房/卫生间判 `unsupported_action` |
| 4. 隐含换气 | `屋里太闷了 / 透透气 / 换换气` | `set_ventilation(state=true)` | 禁止编造 `level` |
| 5. 隐含除湿 | `{合法空调房}太潮了 / 屋里好湿` | `set_climate(room, mode="dry")` | 禁止编造 `temperature` / `fan_mode`；非空调房判 `unsupported_action` |
| 6. 隐含电视静音 | `客厅电视太吵了 / 电视别出声了` | `set_media(room="living_room", mute=true)` | 非客厅判 `unsupported_action` |
| 7. 隐含开启勿扰 | `别打扰我 / 让我安静会儿` | `set_dnd(state=true)` | — |
| 8. 隐含地面清扫 | `地太脏了 / 扫一下{合法清扫房/全屋}地` | `control_vacuum(action="start", room?)` | 卫生间/阳台判 `unsupported_action` |

> **边界说明**：不在上述闭表内的多义舒适度感叹（如仅说“今天好热啊”而无具体控制指向）归 `irrelevant_request`；若说“有点热，帮我调一下卧室空调”但未指明模式/温度/风速，归 `clarify / missing_parameter`；若说“太暗了调亮一点”，因含相对调节词，归 `rejected / unsupported_action`。

---

## 6. 三态统一输出格式与错误分类体系

### 6.1 严格 JSON 格式与三态顶层结构

模型只能输出**唯一一个完整的标准 RFC 8259 JSON 对象**（允许前后空白），严禁 Markdown 代码围栏、解释、思考过程、重复键、额外字段或 `NaN`/`Infinity`。顶层必须且仅含 `status`、`actions`、`reason`：

| `status` | `actions` 约束 | `reason` 合法取值 |
| :--- | :--- | :--- |
| `"success"` | 非空唯一数组（`minItems: 1`, `uniqueItems: true`） | `null` |
| `"clarify"` | 空数组 `[]` | `"missing_parameter"`、`"ambiguous_target"` |
| `"rejected"` | 空数组 `[]` | `"unsupported_action"`、`"invalid_parameter"`、`"conflicting_actions"`、`"irrelevant_request"` |

### 6.2 多错优先级与 `irrelevant_request` 边界

* **五级错误优先级**（适用于包含任意有效或不支持控制/查询意图的请求）：
  $$\text{unsupported\_action} > \text{invalid\_parameter} > \text{conflicting\_actions} > \text{missing\_parameter} > \text{ambiguous\_target}$$
* **参数越界与房间缺失并存**：所有支持房间上亮度（`0–100`）、温度（`18–30`）、开合度（`0–100`）、音量（`0–100`）与属性枚举合法域全局一致，故“把窗帘开到 150%”“把空调调到 40 度”“把灯调成紫色（未定义属性→`unsupported` vs 非法色温枚举→`invalid`）”按上述优先级优先返回 `rejected`。注：关于颜色/色温边界，明确约定：**请求具体 RGB/彩色（如“红色”“紫色”“彩虹色”）因本系统无 `color` 颜色槽位，归 `unsupported_action`；请求非法色温档位表述或超出 `warm/neutral/cool` 的无效色温枚举，或开合度/音量/温度/亮度数值越界，归 `invalid_parameter`**。
* **`irrelevant_request` 与 `unsupported_action` 统一分类口径（与 R05 完全对齐）**：
  * **`rejected / irrelevant_request`（纯无关/纯外部通用任务）**：整条用户输入**完全不包含任何 EM 家庭设备、房间、场景或家庭状态查询意图**（包括纯问候/闲聊、算术、写诗、翻译、百科问答、单纯查天气、单纯讲笑话）；
  * **礼貌/称呼/情境背景修饰 + EM 指令**：普通礼貌语或动机背景不视为独立外部任务，正常执行或澄清其中的 EM 指令；
  * **`rejected / unsupported_action`（EM 能力越界或混合外部任务）**：(a) 明确指向家庭设备/房间/属性/场景/定时/相对调节/历史状态/室外传感器查询但超出本系统 6 房 8 接口 4 场景边界的纯 EM 越界请求；(b) 将任何独立外部通用任务（查天气、讲笑话、百科等）与 EM 控制/查询指令混合在同一句中的复合请求（按 R04 原子拒绝）。

---

## 7. 能力分类树（84 节点）、主分类归属规则与数据骨架契约

### 7.1 84 个候选叶节点完整主分类归属判定表（严禁重复分类，保证全节点可达）

v0.3.0 将能力分类树由 56 个叶节点扩展至 **84 个互不重叠候选叶节点**（`basic: 18`、`nl_generalization: 14`、`domain_composition: 22`、`robustness: 30`）。每条语义骨架**有且仅有 1 个主节点 `taxonomy_node_id` 与 1 个主大类 `category`**，其余复合特征记录在可选 `auxiliary_tags` 中。

**四级确定性主分类归属优先级（自上而下，命中最高级即唯一锁定；特别修正全屋广播、中文数字及新旧组合节点的排他判定）**：

1. **优先级 1 → `robustness`（L3，30 节点）**：凡最终输出为 `clarify` 或 `rejected` 的样本一律归入本类；**先判定是否触发 ≥2 类不同 `reason`（含自纠后多错交叉）→ 唯一归入 `L3.priority.*`（4 节点）**，否则按 `reason` 及新旧接口边界唯一归属其余 26 节点：
   * `clarify`（5）：`L3.clarify.missing_room`、`L3.clarify.missing_value_or_bare_ac_on`、`L3.clarify.missing_room_or_value_new_iface`、`L3.clarify.ambiguous_static_ref`、`L3.clarify.mixed_valid_and_missing`；
   * `unsupported_action`（12）：`L3.reject.unsupported_kitchen_ac`、`L3.reject.unsupported_asymmetric_room_new`、`L3.reject.unsupported_unknown_room`、`L3.reject.unsupported_unknown_device_or_media`、`L3.reject.unsupported_security_or_media_content`、`L3.reject.unsupported_unknown_attr`、`L3.reject.unsupported_scene_exit_or_unknown`、`L3.reject.unsupported_history_or_relative`、`L3.reject.unsupported_sequential_order`、`L3.reject.unsupported_query_external_or_uninstalled`、`L3.reject.mixed_valid_and_unsupported_task`、`L3.reject.mixed_valid_and_unsupported_device`；
   * `invalid_parameter`（4）：`L3.reject.invalid_out_of_range_or_enum`、`L3.reject.invalid_new_iface_range`、`L3.reject.scene_override_invalid_value`、`L3.reject.self_corr_final_invalid`；
   * `conflicting_actions`（4）：`L3.reject.conflict_same_attr`、`L3.reject.conflict_cross_attr`、`L3.reject.conflict_new_cross_attr`、`L3.reject.conflict_scene_parallel`；
   * `irrelevant_request`（1）：`L3.reject.irrelevant_pure`；
   * 多错优先级交叉（4）：`L3.priority.unsupported_over_invalid_and_self_corr`、`L3.priority.invalid_over_missing_and_ambiguous`、`L3.priority.conflicting_over_missing`、`L3.priority.missing_over_ambiguous`。
2. **优先级 2 → `domain_composition`（L2 领域规则与组合，22 节点）**：仅接收 `status="success"` 且**排除纯单域全屋广播（`broadcast_all_rooms`）与纯全屋只读查询（`query_all_rooms`）**，按以下互斥顺序唯一归属：
   * 场景触发与并发（5）：`L2.scene.s01_focus`、`L2.scene.s02_sleep`、`L2.scene.s03_movie`、`L2.scene.s04_away`、`L2.scene.compatible_concurrent`（S01/S02/S03 兼容并发）；
   * 场景 + 外接设备（1）：`L2.combo.scene_plus_extra_device`；
   * R02a 场景显式覆盖（7）：`L2.scene.r02a_override_value`、`L2.scene.r02a_override_light_off_clear`、`L2.scene.r02a_override_light_bright_replace`、`L2.scene.r02a_override_climate_off_clear`、`L2.scene.r02a_override_global_opposite`、`L2.scene.r02a_override_add_compat_attr`、`L2.scene.r02a_override_cover_or_color`；
   * R02b 场景显式跳过（3）：`L2.scene.r02b_skip_dnd`、`L2.scene.r02b_skip_room_device`、`L2.scene.r02b_skip_cover_or_vacuum`；
   * 查询 + 控制混合（1）：`L2.combo.query_plus_control`；
   * 显式等价重复合并（1）：`L2.combo.duplicate_merge`；
   * 显式点名多设备/多房间组合（4，替代旧 `multi_device_compatible` 彻底消除新旧交叉）：`L2.combo.same_domain_multi_room`（同接口显式点名 ≥2 具体房间，非全屋广播）、`L2.combo.two_device_cross_domain`（跨 ≥2 接口且恰好 2 动作）、`L2.combo.three_device_cross_domain`（跨 ≥2 接口且恰好 3 动作）、`L2.combo.four_device_complex`（跨 ≥2 接口且 ≥4 动作）。
3. **优先级 3 → `nl_generalization`（L2 自然语言泛化，14 节点）**：接收不满足优先级 1–2 的 `status="success"` 样本，按“单句自纠 > 全屋广播 > 隐含意图 > 同设备拆句 > 相似接口消歧 > 礼貌前缀”互斥顺序唯一归属：
   * 单句自我纠正（5）：`L2.self_corr.param_fix_valid`、`L2.self_corr.retract_invalid_param`、`L2.self_corr.retract_unsupported_target`、`L2.self_corr.partial_retract_clause`、`L2.self_corr.cross_interface_switch`；
   * 全屋广播（3，显式优先于多房组合，确保 100% 可达）：`L2.nl.all_rooms_lights`、`L2.nl.all_rooms_climate`、`L2.nl.all_rooms_covers`；
   * 隐含意图（2）：`L2.nl.colloquial_implicit_single`（口语暗指开关）、`L2.nl.implicit_comfort_multi`（闭表环境舒适度映射）；
   * 同设备拆句合并（2）：`L2.nl.split_same_device_attrs`（原属性）、`L2.nl.split_new_device_attrs`（新属性/新接口）；
   * 相似接口消歧（1）：`L2.nl.similar_api_disambig`；
   * 礼貌/情境前缀修饰（1）：`L2.nl.polite_with_control`。
4. **优先级 4 → `basic`（L1 基础标准指令，18 节点）**：接收其余显式单目标 `success` 样本（含全屋只读查询 `query_all_rooms`）。**类内先判定是否包含中文数字/单位标记（`chinese_numeral`）→ 唯一归属 `L1.format.chinese_numeral_units`**（保证该节点 100% 可达；若 L2/L3 含中文数字则仅记入 `auxiliary_tags`），其余按接口与参数签名 100% 互斥归属：
   * 灯光（5）：`L1.light.state_only`（仅 `state`）、`L1.light.brightness_boundary_zero`（`brightness=0`）、`L1.light.brightness_boundary_extrema`（`brightness ∈ {1, 100}` 且无 `color_temp`）、`L1.light.brightness_standard`（`brightness ∈ 2..99` 且无 `color_temp`）、`L1.light.color_temp`（必含 `color_temp`）；
   * 空调（4）：`L1.climate.mode_only`（仅 `mode ∈ {cool, heat, off}`）、`L1.climate.temp_only`（仅 `temperature`）、`L1.climate.mode_and_temp`（`mode ∈ {cool, heat}` + `temperature`，无 `fan_mode`）、`L1.climate.fan_mode_and_dry`（必含 `fan_mode` 或 `mode="dry"`）；
   * 新风与勿扰（3）：`L1.ventilation.toggle`（仅 `state`）、`L1.ventilation.level`（必含 `level`）、`L1.dnd.toggle`；
   * 新 4 接口（5）：`L1.cover.boundary_zero_hundred`（`position ∈ {0, 100}`）、`L1.cover.state_and_position`（`state` 或 `position ∈ 1..99`）、`L1.media.control_and_volume`、`L1.vacuum.control_and_zone`、`L1.query.device_and_env`（含单房/全局/全屋只读查询）。

### 7.2 数据集总体规模与配额（v0.3.0）

| 任务分层 | 正式测试集（1,000） | 训练集（10,000） | 验证集（1,000） | 核心覆盖要点 |
| :--- | :---: | :---: | :---: | :--- |
| 1. `basic` 基础标准指令 | 250 (25%) | 2,500 (25%) | 250 (25%) | 8 接口全覆盖、6 房间、色温/风速/档位/开合度/音量/分区/查询、边界值与中文数字 |
| 2. `nl_generalization` 自然语言泛化 | 250 (25%) | 2,500 (25%) | 250 (25%) | 隐含舒适度闭表、礼貌修饰、全屋灯/空调/窗帘广播、同设备拆句、相似接口消歧、5 类单句自纠 |
| 3. `domain_composition` 领域规则与组合 | 250 (25%) | 2,500 (25%) | 250 (25%) | S01–S04 展开与兼容并发、R02a 覆盖及清理、R02b 跳过、查询+控制混合、重复合并、跨接口组合与留出族 |
| 4. `robustness` 鲁棒性与异常处理 | 250 (25%) | 2,500 (25%) | 250 (25%) | 6 类原因均衡覆盖（含 6 房非对称拒绝、门锁/定时/相对控制/历史依赖、新属性越界与冲突、五级优先级与纯闲聊） |
| **合计** | **1,000** | **10,000** | **1,000** | **A/B 组共享相同训练集与验证集；测试集严格先封存隔离** |

> **容量与配额约束**：
> 1. 扩充后的理论独立 `raw_intent` 空间估算为 **15 万+**（**此数值仅标记为理论估算，须在第二阶段新版骨架生成器完成后开展实测容量审计并记录实测值**）。
> 2. 有限状态节点（如单场景纯触发、全屋广播、`L1.dnd.toggle`）在正式生产中**严格按实测去重容量设定节点配额上限**，严禁为凑足数量而放宽 `0.82` 近似去重门禁或制造低质表达。
> 3. **组合留出防绕过规则**：组合留出分组 `combo_group` **必须基于展开并规范化后的动作结构签名**（即展开 S01–S04 与全屋广播后的排序规范设备/接口组合特征）计算，严禁仅依据表面场景名或别名判定，防止训练集中通过场景别名绕过测试集留出组合。

### 7.3 语义骨架结构化契约（v0.3.0 更新）

延续 v0.2.0 §7.4 完整语义骨架要求，新增可选 `auxiliary_tags` 字段：

| 顶层字段 | 类型 | 必填 | 语义说明与内容约束 |
| :--- | :--- | :---: | :--- |
| `skeleton_id` | `string` | 是 | 唯一确定性骨架标识符 |
| `category` | `string` | 是 | 主能力分层（`basic` / `nl_generalization` / `domain_composition` / `robustness`） |
| `taxonomy_node_id` | `string` | 是 | 按 §7.1 归属优先级唯一锁定的 84 节点主 ID |
| `auxiliary_tags` | `list[string]` | 否 | 辅助能力与语言特征标签（默认 `[]`，用于细粒度切片分析，不影响唯一主归属） |
| `combo_group` | `string` | 是 | **基于展开后归一化动作结构**计算的组合留出签名（防止场景别名绕过） |
| `raw_intent` | `object` | 是 | 完整原始结构化请求意图（含 `utterance_type`、`clauses`、`scene_triggers`/`scene_modifications`、`self_correction`、`error_triggers`） |
| `applied_rules` | `list[string]` | 是 | 命中的业务规则列表（`R01`–`R11`） |
| `canonical_reference` | `object` | 是 | 经确定性归约生成的唯一规范标准答案（符合 `schemas/response.schema.json` v0.3.0） |
| `nl_generation_constraints` | `object` | 是 | 风格层级、必含标记、隐含意图线索及禁止补充约束 |

---

## 8. 确定性语义等价评分原则

### 8.1 评分流水线与 Schema / 评分器职责边界

1. **标准答案审计**：先校验 `reference` 自身合法性；不合法时单样本记 `score=None`，正式批量评估抛 `DataAuditError`。
2. **严格 JSON 解析**：仅接受单个 RFC 8259 JSON 对象，拒绝围栏、额外文本、重复键与 `NaN`/`Infinity`；精确 `Decimal` 解析并保留非标准整数字面量原始文本。
3. **JSON Schema 结构校验（`schemas/response.schema.json` v0.3.0）**：**仅负责静态结构与类型/域校验**——顶层三态结构、字段拼写与类型、6 房间非对称部署枚举域、参数取值范围、`uniqueItems`、`query_state` 的 `target × room` 合法配对；未定义动作独立归类为 `hallucinated_action`。Schema **不承担**跨字段或跨动作语义互斥校验。
4. **评分器业务逻辑校验与语义规范化合并（`evaluator/business_validator.py`）**：**负责全部动态业务语义校验与设备级规约**——包括扫地机作用域互斥（`pause`/`return_to_base` 携带合法 `room`、全屋 `start` 与分区 `start` 混用）、窗帘与灯光**归约前原始同属性与跨属性冲突检测**、其余跨属性冲突（R03/R09）、等价重复检测（R07）及 CFCR 规范形式审计。
5. **目标语义比对**：比对三态 `status`、`reason` 或规范化目标状态集合。

### 8.2 语义等价规范化算法（v0.3.0，8 接口确定性规约）

对通过 Schema 校验的 `status="success"` 响应，按以下确定性规则规约至 `targets` 字典（**严格执行“先查原始属性冲突、再做边界值等价归约”**）：

1. **灯光 `("light", room)`**：
   * **归约前原始冲突检测**：收集同房间全部 `set_light` 调用中的原始 `state`、`brightness`、`color_temp`；若出现 ≥2 个不同 `state`、≥2 个不同 `brightness`、≥2 个不同 `color_temp`，或 `state=false`/`brightness=0` 与正亮度/`color_temp` 共存，或 `state=true` 与 `brightness=0` 共存，立即报 `conflicting_actions`；
   * **归约**：`brightness == 0` 规约为 `{"state": false}`；`brightness ∈ 1..100` 或存在 `color_temp` 蕴含 `state = true` 并保留兼容属性并集。
2. **空调 `("climate", room)`**：
   * `mode == "off"` 禁止与 `temperature` 或 `fan_mode` 共存（合并前后均检测）；
   * 同房间多条合并：任一属性不同值或 `mode="off"` 与 `temperature`/`fan_mode` 冲突，报 `conflicting_actions`。
3. **窗帘 `("cover", room)`（必须先做原始同属性冲突检测，再做 `0/100` 边界归约）**：
   * **第一步（归约前原始冲突检测）**：收集同房间全部 `set_cover` 调用中的所有显式 `state` 与显式 `position`：
     * 若存在 ≥2 个不同 `state`（`open` vs `close`）→ `conflicting_actions`；
     * 若存在 ≥2 个不同 `position`（例如 `100` vs `50`、`0` vs `50`、`0` vs `100`、`20` vs `80`）→ **`conflicting_actions`**（严禁先将 `100` 归约为 `open` 导致与 `50` 误合并！）；
     * 若 `state == "close"` 且存在任意 `position > 0`，或 `state == "open"` 且存在 `position == 0` → `conflicting_actions`；
   * **第二步（冲突校验通过后再归约）**：若 `position == 0` 或 `state == "close"` → `{"state": "close"}`；否则若 `position == 100` 或（`state == "open"` 且无 `position`）→ `{"state": "open"}`；否则（`1 <= position <= 99`）→ `{"state": "open", "position": position}`。
4. **新风 `("ventilation", None)`**：
   * 存在 `level` 时禁止 `state == false`，蕴含 `state = true`；
   * 多条合并：`state` 或 `level` 冲突，或 `state=false` 与 `level` 共存，报 `conflicting_actions`。
5. **勿扰 `("dnd", None)`**：
   * 多条合并：`state` 冲突报 `conflicting_actions`。
6. **客厅媒体 `("media", "living_room")`**：
   * 禁止 `mute == true` 与 `volume > 0` 共存（合并前后均检测）；
   * 多条合并：`playback`、`mute` 或 `volume` 冲突，报 `conflicting_actions`。
7. **扫地机 `("vacuum", None)`**：
   * `action in {"pause", "return_to_base"}` 携带 `room` 报 `conflicting_actions`；
   * 多条合并：不同 `action` 冲突；全屋 `start`（无 `room`）与指定房间 `start(room=r)` 冲突；多个不同合法房间 `start(room=r)` 合并为有序房间集合 `{"action": "start", "rooms": frozenset(...)}`。
8. **只读状态查询 `("query", target, room)`**：
   * 独立键空间，不与上述 7 类控制目标冲突；相同 `(target, room)` 自动去重合并。

### 8.3 评价指标体系（TSR 与 CFCR v0.3.0 口径）

* **主要指标 — TSR**：完全满足 §8.1–§8.2 且规约目标状态与标准答案一致为 `1`，否则为 `0`。
* **次要指标 — CFCR**：仍严格以 `TSR == 1 且 status == "success"` 为分母（分母为 0 记 `None`），单样本须同时满足：
  1. 同一控制设备键（`light/room`、`climate/room`、`cover/room`、`media/living_room`、`ventilation`、`dnd`）在 `actions` 中仅出现 1 次；`control_vacuum` 每个 `(action, room)` 仅 1 次；`query_state` 每个 `(target, room)` 仅 1 次；
  2. `set_light` 关灯不带 `brightness=0`，设正亮度或 `color_temp` 时显式带 `"state": true`；
  3. `set_cover` 全关不带 `position=0`，全开不带 `position=100`，设 `1–99` 开合度时显式带 `"state": "open"`；
  4. `set_ventilation` 设 `level` 时显式带 `"state": true`；
  5. 所有整数参数均为标准 JSON 整数字面量。

### 8.4 数值等价与精度细则

延续 v0.2.0 精确十进制检查规则，覆盖全部 4 个整型参数（`brightness`、`temperature`、`position`、`volume`）。

---

## 9. 推理条件与规范变更

1. A、B、C 三组使用完全相同的零样本 System Prompt（`prompts/system_prompt.txt` v0.3.0），完整提供 6 房间部署矩阵、8 接口参数、4 场景配置、R01–R11 规则、隐含意图闭表、三态格式与五级优先级。
2. **前置预检环境分工与 Colab T4 门禁**：
   * **本地开发机**：仅执行 Tokenizer 精确长度测量、本地基座模型文件完整性与 SHA-256 核验、JSON Schema / 规则引擎 / 评估器静态契约与单元测试检查，不在本地加载模型权重或运行推理。
   * **Google Colab Tesla T4 云端环境**：实际模型加载、JSON 生成、输入长度、生成上限、峰值显存与推理性能预检在 Google Colab T4 上执行，并记录依赖版本、模型权重哈希、推理精度与解码参数（如 `enable_thinking=False`、`do_sample=False`、`max_new_tokens`）。预检仅使用独立 `dev_mvp` 样本，确认通过后再启动全量 10,000 条 API 生产。
3. 本规范经知雨与项目负责人共同审议并完成第二阶段评分器与数据工程验证后锁定；正式实验开始后不得依据测试结果反向修改规则。

---

## 附录：版本变更记录

* **v0.1.0（2026-11-29）**：初始 6 接口、2 态草案。
* **v0.2.0（2026-11-29）**：4 接口（灯/空调/新风/勿扰）、4 房间（厨房无空调）、2 场景、三态响应、R01–R08、56 节点、CFCR 与 §7.4 完整语义骨架契约。
* **v0.3.0（2026-11-30）**：基于 Home Assistant Built-in Intents / OHF-Voice、HomeBench (ACL 2025)、SimuHome (ICLR Oral)、ACEBench (EMNLP 2025) 文献审计与 56 节点容量实测结果，经知雨与项目负责人审议修订：
  1. 空间扩展为 **6 房间**（新增 `bathroom`、`balcony` 非对称部署）；
  2. 工具接口扩展为 **8 接口**（细化 `set_light.color_temp`、`set_climate.mode="dry"`/`fan_mode`、`set_ventilation.level`；新增 `set_cover`、`set_media`、`control_vacuum`、`query_state`）；继续保留门锁安防、定时/条件工作流及多轮历史依赖为 `unsupported_action` 拒绝边界；
  3. 场景扩展为 **4 场景**（新增 `S03 观影模式`、`S04 离家模式`），明确场景兼容与并列冲突规则；
  4. 新增 **R09–R11**，明确窗帘/新风/媒体/扫地机属性规范化与互斥、相似接口消歧、只读查询与控制混合、全屋查询展开、相对控制拒绝及 8 类无状态确定性隐含意图闭表（严禁凭空推断设备当前状态）；
  5. 能力分类树升级为 **84 个互不重叠候选叶节点**，确立四级主分类归属优先级并引入 `auxiliary_tags`，明确组合留出基于展开后归一化动作结构计算以防场景别名绕过；
  6. 调整正式数据目标规模为 `train=10,000 / val=1,000 / test=1,000`（四类各 25%），明确 15 万独立 `raw_intent` 仅为理论估算须经实测容量审计，并增加 `0.8B` 基座前置上下文与格式预检门禁。
