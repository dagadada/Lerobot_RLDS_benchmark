# Lerobot and RLDS Benchmark


- **第 1 节（基线对比）**：固定训练侧参数，仅更换数据后端（LeRobot vs RLDS），对比端到端数据加载的吞吐、延迟与尾延迟，并定位主要瓶颈。
- **第 2 节（LeRobot 缓存优化）**：引入解码帧落盘缓存（framecacheRO），评估收益、代价与适用边界。
- **第 3 节（结论）**：工程结论摘要。
- **附录 A（格式对照）**：canonical v1 的最小公共 schema 与关键映射说明。

---

## 0. 概述

### 0.1 目的

本报告回答两类工程问题：

- **对齐问题**：把 LeRobot 与 RLDS 的 episode 数据，统一成训练侧可以直接使用的最小公共输入（canonical v1），并保证“同一份训练侧语义”下两种后端可对比。
- **性能问题**：在训练侧参数固定时，仅替换数据后端与读取路径，对比端到端数据加载的吞吐、延迟与尾延迟（p99），并给出瓶颈定位与优化方向。

### 0.2 输入与输出

- **输入（两种原始数据格式）**：
  - **LeRobot 格式**：LeRobotDataset 可直接读取的原始数据（包含动作/状态，以及视频或图像字段）
  - **RLDS 格式**：TFDS builder_from_directory 可读取的 RLDS 数据集目录（episode/steps 结构，包含 observation 与 action 等字段）
- **输出（自定义对齐格式，训练侧直接使用）**：
  - **canonical v1（本仓库内部约定）**：episode 级目录 + tensors.npz + 少量 json 元数据
  - 典型目录：exports/aligned/lerobot/episode_XXXXXX/ 与 exports/aligned/rlds/episode_XXXXXX/
  - 关键点：两种后端最终对齐为同一套 key/shape/dtype，训练侧不区分来源后端


### 0.3 术语与阶段解释


- **iter / batch / step**：
  - **1 次 iter = 取 1 个 batch**
  - **1 个 batch = batch_size 个 step**（每个 step 对应一个时间步样本）
- **端到端 batch 时间（total_time_s）**：从开始取 batch 到该 batch 可交给训练侧的总耗时（包含 Python/线程/同步开销）。
- **data_time_s（数据侧时间）**：主要是“把样本从存储变成内存里的 batch 数据”的时间，典型包含：
  - **fetch**：I/O 与解码/读取。
    - 对 **LeRobot baseline**：常见是视频文件 open/seek/read/decode，外加读数值字段。
    - 对 **LeRobot framecacheRO**：以读取已解码帧文件为主，绕过视频解码，外加读数值字段。
    - 对 **RLDS**：主要包含在 getnext 阶段（tf.data pipeline 拉取/解析）。
  - **extract**：字段提取与数值转换（例如 state/action/images 的组织与拆分）。
  - **img_convert**：图像格式与布局转换（例如 uint8 HWC 的生成）。
  - **collate**：样本堆叠为 batch（stack/pad/字典组装）。
- **align_time_s（对齐时间）**：将后端字段名/结构映射到 canonical v1（例如 observation 命名空间规范化、字段补齐/合成）。
- **work_time_s（训练侧模拟计算）**：sleep 2ms，用于模拟训练计算并观察 data 是否可被隐藏。
- **other**：未归类开销（调度、同步等），用于趋势参考。

- **解读提示**：
  - fetch 占比高：通常为 I/O/解码/访问模式主导。
  - p99 显著高于 p50：通常存在低频慢路径与抖动（seek、小文件并发、文件系统争用等）。

### 0.4 LeRobot 产出“模型需要的 batch”的流程


- **分段计时字段**：fetch/extract/img_convert 对应 sample_fetch_s_sum / sample_extract_s_sum / sample_image_convert_s_sum（对 batch 内 sample 求和）；collate 对应 collate_s（每个 batch 的 collate_fn 耗时）。
- **数据源**：torch DataLoader + LeRobotDataset
  - 先按 episode 范围计算 frame_indices，再在 frame_indices 上采样。
- **单样本读取（__getitem__，对应饼图里的 fetch/extract/img_convert）**
  - **fetch（sample_fetch_s）**：单样本读取。
    - images=False：读取 base.hf_dataset[idx]（避免视频解码）。
    - images=True 且未启用 cache：读取 base[idx]，触发视频 open/seek/decode。
    - images=True 且 cache 命中：读取 base.hf_dataset[idx] 并加载缓存帧文件，绕过视频解码。
  - **extract（sample_extract_s）**：数值字段转换与组织（float32、reshape、切片；组装 action/joint/grip/cart）。
  - **img_convert（sample_image_convert_s）**：图像 transform（CHW float01 → uint8 HWC；不含 seek/decode）。
- **组 batch（collate_fn，对应饼图里的 collate）**
  - 把 batch_size 个样本 stack 成 batch：action/joint/grip/cart 走 np.stack；多相机 images 逐 key stack
  - num_workers>0 时 collate_fn 在 worker 子进程执行，profile 通过 batch 的特殊字段回传并汇总。
- **对齐成 canonical v1（align_time_s 的主要工作）**
  - 将 raw batch 映射为 canonical key（joint+gripper → observation.state；images → observation.images.<cam_key>）。

### 0.5 RLDS 产出“模型需要的 batch”的流程

RLDS 的读取与解码主要发生在 tf.data pipeline 内部；分段计时为 best-effort。

- **分段计时字段**：getnext/to_numpy 对应 getnext_s / to_numpy_s（每个 iter 记录一次）。getnext 为 tf.data 内部流水线的聚合耗时。
- **数据源**：TFDS builder_from_directory + tf.data pipeline
  - 先读取 episode 数据集，然后做：skip(start_episode) → take(num_episodes)
  - 再把 episode 展平成 step：flat_map(ep["steps"].take(max_steps))
- **字段选择与并行 map（tf.data.map 的 pick(step)）**
  - 强依赖字段存在：joint_position、gripper_position、cartesian_position、action（缺失会直接失败，避免默默跑偏）
  - 对数值字段做 tf.cast 到 float32
  - images=True 时：不硬编码相机名，而是从 TFDS features 自动枚举所有 Image 路径，把 observation 下的图像字段带出来
- **pipeline 组装**：batch(drop_remainder=True) → prefetch(prefetch) → repeat()
  - shuffle=True 时是 step-level shuffle（不是 episode-level）
- **分段计时：getnext 与 to_numpy**
  - **getnext（getnext_s）**：next(it) 的耗时
    - 包含 flatten/parsing、Sample+Read、Decode，以及 tf.data 内部 batch/prefetch。
  - **to_numpy（to_numpy_s）**：把 Tensor 转成 numpy，并把多相机图像组装成 images dict 的 Python 侧开销
- **对齐成 canonical v1（align_time_s 的主要工作）**
  - 与 LeRobot 共用同一份 align：把 joint+gripper 拼 state，统一 key 命名到 canonical

---

## 1. LeRobot vs RLDS：加载基线对比（images 模式）

### 1.1 实验配置（dataload 参数）

本节固定训练侧参数，仅更换数据后端（LeRobot vs RLDS）。参数如下：

- **数据范围**：start_episode=0，num_episodes=10，max_steps=5000
- **Batch/迭代**：batch_size=32，iters=400，warmup=50，repeats=3
- **并行与预取**：workers_list=0,2,4,6,8,10,12，prefetch=4
- **随机性**：no_shuffle，seed=0
- **图像路径**：images 模式开启
- **训练侧模拟计算**：fake_work=sleep，work_ms=2
- **可选分段计时**：profile_dataloader 开启（用于阶段占比图）

### 1.2 指标口径（core metrics）

（对应 benchmark_dataload.py 的 core metrics 计算）

- **iter / batch / step 的定义**：本 benchmark 里 1 次 iter = 取 1 个 batch；1 个 batch = batch_size 个 step（单帧/单步样本）。
- **effective_steps_per_s**：`iters_per_s * batch_size`。
- **p50/p90/p99_batch_ms（latency）**：对 best.total_time_s 取分位数，表示 batch 端到端迭代时间的分布统计。
  - **total_time_s 的计时边界**：单次 iter 的实际耗时，覆盖 `next(iterator)`、`align(batch)`、`fake_work()` 以及循环内的调度/计时开销。
  - **与分段时间的关系**：在 benchmark 代码中，单次 iter 近似满足：
    - `total_time_s ≈ data_time_s + align_time_s + work_time_s + other_time_s`
    - 其中 `other_time_s = total_time_s - data_time_s - align_time_s - work_time_s`，用于吸收 Python 调度、函数调用、计时开销，以及 work_time_s 与实际 work 耗时的差异。
  - **data_time_s（取 batch）**：一次 `next(iterator)` 的实际耗时。包含数据读取、解码/转换、batch 组装（collate）、worker 进程通信与同步；对 RLDS 还包含 tf.data 拉取与张量转 numpy、images 字典组装等。
  - **align_time_s**：一次 `align(batch)` 的实际耗时（将 raw batch 映射为 canonical v1 的 key/shape/dtype）。
  - **work_time_s（fake work）**：`fake_work()` 返回的“计算耗时”，用于模拟训练侧工作负载（例如 sleep 2ms 或 matmul）。
  - **p50**：50 分位（中位数），表征典型 batch 延迟。
  - **p90**：90 分位，表征“较慢但常见”的 batch 延迟，用于衡量稳定性与抖动。
  - **p99**：99 分位，表征尾部慢 batch（极端抖动/争用/慢路径）。
  - **工程用法**：
    - **p50 高**：常态成本偏高，优先优化持续性瓶颈（解码、拷贝、同步点、并行不足等）。
    - **p90/p99 明显高于 p50**：存在慢路径或抖动放大，优先优化 I/O 形态、并发度、缓存命中、文件系统争用等。
- **disk_read_mb_s / disk_rchar_mb_s**：来自 `/proc/self/io` 的**进程口径**。当 `num_workers>0` 时，worker I/O 可能不计入主进程统计，因此该指标更适合作“趋势参考”。

### 1.3 图表与解读

**图1-1：LeRobot 分段占比（fetch/extract/img_convert/collate）**

<img src="docs/assets/pie_lerobot_profile_breakdown.png" style="width: 100%; max-width: 1400px; height: auto;" />

- **结论**：耗时占比主要集中在 fetch，提示主要瓶颈位于 I/O/解码/访问模式，而非 Python 侧组装与转换。

**图1-2：吞吐/延迟/磁盘读对比（LeRobot baseline vs RLDS baseline）**

<img src="docs/assets/core_metrics_4up_lerobot_vs_rlds.png" style="width: 100%; max-width: 1400px; height: auto;" />

- **吞吐（effective_steps_per_s）**：
  - effective_steps_per_s 反映单位时间可供训练侧消费的 step 数（iters_per_s × batch_size），用于衡量端到端供给能力。
  - **RLDS**：随 workers 变化较平缓，吞吐基本稳定在 `~1.32–1.43k steps/s`。该形态更接近“流水线稳定、增大并行主要改善抖动/尾部，而非显著抬高均值吞吐”。
  - **LeRobot baseline**：随 workers 增长更明显（`~125 steps/s@w0` → `~1.11k steps/s@w12`），说明并行可以部分隐藏数据侧成本；但整体仍显著低于 RLDS，提示单样本获取（open/seek/decode）与访问模式带来的固定成本仍占主导。
- **延迟（p50/p99_batch_ms）**：
  - p50 表征典型 batch 延迟，决定常态训练步频；p99 表征尾部慢 batch，决定训练过程中的停顿与抖动上限。
  - **解读规则**：当 p50 较低但 p99 显著偏高时，常见原因是低频慢路径（随机 seek、偶发解码慢帧、文件系统争用、cache miss 等）导致尾部放大。
  - **LeRobot baseline**：p99 长期在 `~244–304ms`，与吞吐曲线一起看，更符合“存在持续的慢路径与高抖动”，会对训练稳定性与 GPU 利用率造成不利影响（即使 p50 下降，仍会被尾部 batch 拉低有效利用率）。
- **磁盘读（disk_read_effective_mb_s）**：
  - 该指标用于观察 I/O 形态与趋势，不等价于“磁盘带宽是否成为瓶颈”（受进程口径、page cache 命中、worker I/O 归属等影响）。
  - **RLDS**：`~1.48–2.01 GB/s`（w0..w12），并伴随稳定吞吐，呈现“持续高带宽读取 + 稳定供给”的形态。
  - **LeRobot baseline**：从 `~36 MB/s@w0` 增长到 `~544 MB/s@w12`，但吞吐仍低于 RLDS；结合高 p99，更符合 **open/seek/decode 的高成本与高抖动** 主导，而非顺序读带宽上限主导。
  - **工程结论**：想显著提升 LeRobot baseline，优先级应该放在**减少视频解码/随机访问成本或改变数据形态**（例如预解码/缓存），而不是单纯追求更高的磁盘顺序读带宽。

**图1-3：端到端时间拆分（data / align / work / other）**

<img src="docs/assets/pie_time_breakdown_lerobot_vs_rlds.png" style="width: 100%; max-width: 1400px; height: auto;" />

- **结论**：LeRobot 在低 workers 更偏 data-bound；并行提升后逐步接近 work-bound。优化优先级为降低数据侧成本与抖动（解码/访问模式/数据形态）。

---

## 2. LeRobot：解码帧落盘缓存优化（framecacheRO）

### 2.1 背景与目标

在 images 模式下，LeRobot 的 fetch 往往包含视频 open/seek/decode 的主要成本。为降低该成本，benchmark_dataload.py 提供解码帧本地缓存（framecache）路径：命中时直接读取已解码的 uint8 HWC 帧，从而绕过解码。

### 2.2 方法概述

- **缓存对象**：每帧每相机一份 `uint8 HWC` 的 `.npy`。
- **命中路径（RO）**：`hf_dataset` 读取数值字段 + `np.load` 读取三路图像 → 组装 batch（跳过 `LeRobotDataset.__getitem__` 的视频解码）。
- **未命中路径（W）**：正常解码 → 转成 `uint8 HWC` → best-effort 原子写入 `.npy`。
- **语义边界**：该优化不改变训练侧输入张量语义（仍然是 `uint8 HWC`），但改变了数据侧计算分布（decode → file read）。

### 2.3 图表与解读

**图2-1：LeRobot 分段对比（baseline vs framecacheRO）**

<img src="docs/assets/bar_lerobot_profile_compare_baseline_vs_cache.png" style="width: 100%; max-width: 1400px; height: auto;" />

- **结论**：cache 命中后 fetch 由“读+解码”为主转为“读数值+读帧文件”为主；img_convert 显著下降。np.load 的读取耗时计入 fetch。

**图2-2：吞吐/延迟/磁盘读对比（LeRobot baseline vs framecacheRO vs RLDS）**

<img src="docs/assets/core_metrics_4up_cache_vs_rlds.png" style="width: 100%; max-width: 1400px; height: auto;" />


  - **吞吐（effective_steps_per_s）**：framecacheRO 显著高于 baseline，并达到高吞吐平台期，说明解码瓶颈被有效削减。
  - **典型延迟（p50_batch_ms）**：framecacheRO 在低 workers 下即可显著降低 p50；workers 足够时两条 LeRobot 路径均接近 work_ms 下限。
  - **尾延迟（p99_batch_ms）**：framecacheRO 显著降低 p99，但随 workers 增加尾部可能恶化，符合小文件随机读并发导致的抖动放大。
  - **磁盘读（disk_read_effective_mb_s）**：framecacheRO 的读取带宽显著上升，体现瓶颈从“解码”向“文件读取形态”迁移。
 

### 2.4 代价、适用性与风险

- **存储放大**：视频压缩帧 → 解码帧 `.npy` 会显著增大磁盘占用（尤其多相机/高分辨率）。
- **I/O 形态变化**：从“少量大文件顺序读+解码”转为“大量小文件随机读”；在某些文件系统/SSD 上可能导致 p99 变差。
- **结论边界**：本节结论回答的是“允许使用 decoded frame cache 时 dataload 端到端能提升多少”，不等价于“视频解码器本身更快”。

---

## 3. 结论

- **结论 1（格式对齐）**：canonical v1 明确约束了训练侧最小字段集合与 dtype/shape，LeRobot/RLDS 都可通过填充/合成得到统一输入。
- **结论 2（基线瓶颈）**：在 `--images` 配置下，LeRobot 的 dataload 更容易受 `fetch`（read/seek/decode）成本与抖动影响；RLDS 的表现与稳定性曲线形态不同。
- **结论 3（framecache 优化性质）**：framecacheRO 通过“解码帧落盘 → 命中时跳过解码”降低平均 fetch 成本并消除 img_convert，但会把瓶颈更可能转移到文件 I/O（小文件读取）与文件系统抖动。

### 3.1 瓶颈与优化空间

| 维度 | LeRobot（baseline / framecacheRO） | RLDS（baseline） |
|---|---|---|
| **主要瓶颈** | baseline：`fetch` 主导（open/seek/decode），尾部抖动显著；framecacheRO：跳过解码后转为“读数值 + 读帧文件（np.load）”，瓶颈更可能变为小文件 I/O 与并发抖动 | 相对均衡，更接近 I/O 管线主导（tf.data pipeline + decode + Python to_numpy），吞吐随 workers 变化较平缓 |
| **直接证据（吞吐/延迟/磁盘读）** | baseline：w12 约 `1.11k steps/s`，p99 约 `~304ms`，`disk_read_effective` 约 `~0.54GB/s`；framecacheRO：w0..w4 约 `2.65–2.74k steps/s`，并在 w6..w12 进入高吞吐平台（约 `2.4–2.6k steps/s`），但 p99 随 workers 增加可抬升至 `~O(100ms)`，`disk_read_effective` 可达 `~1.18–1.35GB/s` | w0..w12 约 `1.32–1.43k steps/s`，`disk_read_effective` 约 `1.48–2.01GB/s`，整体形态接近“持续高带宽读取 + 稳定吞吐”；p99 在本次配置下仍可达 `~O(300ms)`（尾部受内部流水线与系统抖动影响） |
| **优化方向** | baseline：优先减少视频随机访问与解码成本（预解码/缓存/改变样本组织方式）；framecacheRO：优化小文件读取形态（合并文件、顺序化、提升缓存命中、控制并发）并关注 p99 | 在不改变数据形态的前提下优化空间相对有限；更偏向于 pipeline 细化（prefetch、并行度、CPU 绑定）与减少 Python 侧拼装开销 |
| **优化收益** | baseline→framecacheRO：可获得显著吞吐提升与 p99 改善（从“解码主导”迁移到“读文件主导”），在本次配置下吞吐可提升到 `~2–3k steps/s` 量级 | 中等：基线已较稳定；进一步提升更依赖更深的 pipeline 调参与工程化改造 |
| **优化代价/风险** | 存储放大明显；I/O 由“少量大文件 + 解码”变为“大量小文件随机读”，在高 workers 下 p99 可能恶化，对文件系统/SSD 特性更敏感 | 代价相对较小；主要是调参复杂度与对数据管线（tf.data）的熟悉成本 |

### 3.2 适用场景

| 场景 | 更合适的选择 | 原因 |
|---|---|---|
| **快速实验、开箱即用** | **RLDS baseline** | 吞吐与磁盘读形态更稳定，workers 增减不易引入额外工程路径与存储管理 |
| **存储紧张** | **LeRobot baseline** | 视频压缩形态占用更小；framecache 会显著放大磁盘占用 |
| **已有 LeRobot 数据且允许额外工程** | **LeRobot + framecacheRO** | 通过“跳过解码”显著抬高吞吐并改善典型延迟；但需额外缓存构建、命中管理与回收策略 |
| **多相机/高分辨率** | **需要权衡（RLDS 或谨慎使用 framecache）** | framecache 的存储放大与小文件 I/O 压力会随数据规模快速上升；应优先评估磁盘/文件系统与 p99 风险 |
| **对 p99 敏感（希望训练更平滑）** | **RLDS baseline 或 LeRobot（较低 workers / 有缓存但控制并发）** | baseline 解码与随机访问易放大尾部；framecache 在高并发下也可能出现小文件抖动导致 p99 上升 |
| **追求最高吞吐上限** | **LeRobot framecacheRO** | 在本次配置下可达到 `~2–3k steps/s` 的吞吐量级，显著高于 LeRobot baseline 与 RLDS baseline（代价是存储与 I/O 形态风险） |

---

## 附录 A：格式对照

> 说明：本报告里的 canonical(v1) 是本仓库为了“训练侧可使用 + 跨后端可对齐 + 可 benchmark”定义的**内部最小公共 schema**（非行业标准）。这里只保留最关键约定，便于读者理解图表里的“对齐输入是什么”。

### A.1 对齐输出目录结构（episode 级）

- `exports/aligned/lerobot/episode_XXXXXX/`
- `exports/aligned/rlds/episode_XXXXXX/`
  - `tensors.npz`
  - `meta.json`
  - `task.json`
  - `language_instruction.json`

### A.2 canonical tensors.npz

- **动作/状态**：
  - `action`: `float32 [T,7]`
  - `observation.state`: `float32 [T,8]`（约定：`joint(7) + gripper(1)`）
  - `observation.joint_position`: `float32 [T,7]`
  - `observation.gripper_position`: `float32 [T,1]`
  - `observation.cartesian_position`: `float32 [T,6]`（缺失填 `NaN`）
- **图像（可选，多相机）**：
  - `observation.images.wrist_image_left`: `uint8 [T,H,W,3]`
  - `observation.images.exterior_image_1_left`: `uint8 [T,H,W,3]`
  - `observation.images.exterior_image_2_left`: `uint8 [T,H,W,3]`
- **索引/元信息**：
  - `timestamp`: `float32 [T]`（缺失用 `frame_index` 代替）
  - `frame_index` / `index`: `int64 [T]`（缺失 `arange(T)`）
  - `episode_index` / `task_index`: `int64 [T]`（`task_index` 为任务 id；缺失填 0）
- **训练通用字段（缺失可合成）**：`reward/discount/is_first/is_last/is_terminal`

### A.3 映射要点

- **LeRobot**：`observation.state` 通常直接提供；`cartesian_position` 通常缺失；图像来自视频解码（benchmark 中会统一成 `uint8 HWC`）。
- **RLDS**：observation 命名空间通常是 `observation/<k>`；对齐时规范化到 `observation.<k>` 并把图像迁移到 `observation.images.*`；缺失的索引字段在对齐阶段合成。


