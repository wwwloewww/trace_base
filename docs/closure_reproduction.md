# 收口实验复算与交接

本轮限定为既有主线的收口验证，不新增超参搜索、不按开发集表现选择检查点或提示词。2026-12-07 起，按用户指令将所有新增 GPU 作业迁移至灵境 NVIDIA H20-141GB，既有 MI308X 完整产物直接复用；不调用付费外部模型 API。Retail 独立测试文件不得读取。

## WebShop 一次性 test-500

正式协议、固定八组、Step 47 权重指纹、官方 indices 0–499 清单、训练/开发零交集及预设 10 项主比较，均在首次测试运行前写入 `evidence/webshop/test500_blind/protocol.json`。新 worker 只在其进程内开放此协议授权的 test ID，公共 `TaskGate` 继续拒绝 test。八组各 500 局；默认任务入口在 `SEALED.json` 存在时拒绝重新提交。

结果和统计见 `reports/webshop_test500_blind_results.md`。`scripts/summarize_webshop_blind.py` 只读取现有私有归档做数值复算，不调用模型，不意味着允许重新评测。原始目标、商品数据、轨迹和模型权重不进入公共 GitHub。

## ALFWorld 固定复测

训练 seed 18/19 的四种方法沿用 seed 17 归档运行包，保持训练源码、教师、数据和超参不变。M² 必须使用各自同种子的 M¹，固定最终 Step 54，并满足逐比特回滚 `exception_elements == 0`；其余固定 Step 46。新公共多模型底座的改动不注入这些复测。

有效的 seen/unseen 任务各 92 条，按冻结 task ID 配对。此次 unseen 访问仅限用户预先授权的固定配方复测，不得继续调参。初版新评测包的 LoRA 依赖遗漏及旧 unseen 入口错误发生在开局前；失败包与回执保留，修复使用历史已验证源码，未改动权重或解码。新的依赖与任务入口检查见 `tests/test_closure_packaging.py`。

Text Playbook 的生成角色仅拿到 182 条 train 翻盘经验，不包含 seen/unseen 游戏或结果。Qwen3-8B 只生成一次规则库。Compact 冻结为 405 tokens；Family 的原始正文 1,072 tokens，不足格式门槛，使用同次生成的通用规则按固定顺序补到 1,213 tokens，无第二次模型生成、无评测反馈。原始生成、格式失败与本地定稿的指纹均有记录。

新增六组训练为两种载体各自的 Offline SFT、Same-State KL、Generic KL。Offline SFT 使用同一 182 wake + 182 dorm 池的规范动作与 EOS 做 completion CE；Same-State 的裸教师半批与特权教师半批使用相同触发状态；Generic 使用 182 条固定非 ALFWorld 通用指令。后两类运行包不包含延续锚点文件。

单卡部署压测按用户确认使用由冻结权重派生的独立参数实例，不声称训练或验证了 32 个技能。LoRA grouped 采用真实逐请求独立权重的 batched GEMM；单适配器 merged 仅是理想参考，不可用其结果冒充异构部署。Text 采用不同实例标签的冻结规则正文。基础输入 512 tokens，固定生成 64 tokens，每条件 3 次预热、10 次测量。详见报告中的测量定义、原始数据与局限。

## 可恢复执行与归档

本地必须使用项目自己的 `.venv/bin/python`。`scripts/run_closure_pipeline.py` 只恢复本轮已冻结任务，查询双池余量后提交尚无回执的分片，使用 OSS CLI 收取输出，核对远端生成的 archive SHA-256、大小及 attempt ID。它不允许无限重试或通过改变模型配方恢复失败任务。发生不在已知范围内的错误时先诊断，不重跑已成功的任务。

`scripts/archive_closure_outputs.py` 将本轮报告、轻量证据、所有尝试归档索引、去重的冻结源码快照以及本地生成的回滚载荷写入项目 OSS，并完整回读校验。长期凭据和带签名 URL 的 `private-transfer.json` 不归档、不提交 Git。旧阶段的归档只读；当前阶段的结果须与各自产物指纹关联。

报告收口后，同轮推送 GitLab 代码及本项目 GitHub 的报告、轻量结果、README 与接手记录。GitHub 只使用 TRACE Base 自身仓库；不混入其他项目。

## H20 常驻续跑（2026-12-07）

四个单卡任务在用户明确要求跳过资源查询后提交。保持既有容器和 GPU 分配，容器内常驻执行器接收本项目 OSS 请求；GPU 模型服务加载一次底座后切换冻结载体，训练及评测完成后仍保留任务，不因阶段结束释放卡。两张先运行的卡先行处理 Generic LoRA 与同硬件参照，其余卡排到后接入评测。任务入口初始有 24 小时运行期限；协调器不得将此误报为无限期平台预留，若实验接近期限必须提前处理续占，不能静默等待任务自动退出。

为落实用户后续“必须一直占着卡”的要求，最终归档入口会精确识别各容器原始`aispace_hold.py --run-id <对应slot>`子进程，仅将这个基础设施占位进程挂起，阻止其24小时自退；平台等待它退出的父进程和所有独立CUDA工作进程继续运行。此操作不取消任务、不重建容器、不向训练或推理进程发信号。回执在`allocation-retention.json`，必须随后核实四个官方任务仍为RUNNING。后续继续实验只恢复CUDA协调器，不恢复这个已超时的占位子进程；真正释放卡时由用户明确指令停止平台任务。

CUDA 运行时使用项目独立 uv 环境，保留平台 Python 3.10 ABI 以复用 TextWorld 依赖，固定 PyTorch 2.6.0+cu124、Transformers 5.2.0、BF16 与原生 CUDA SDPA。先加载冻结 M¹，逐比特检查零残差缓存、原生前向与 6-token 贪婪生成对齐。平台 Python 3.10.10 不支持 `tarfile` 的新 `filter` 参数，初始化在验证解包目标、链接类型与路径边界后使用兼容 API；这类失败只属于基础设施准备，不算模型失败。

仅补训未完成的 Generic LoRA：46 步、rank16/alpha32、lr1e-4、seed17，4 wake + 4 generic。当前单卡执行八个逻辑 rank 的梯度累积，每个样本保持原 rank 独立采样种子，梯度总和除以8，再统一裁剪与 optimizer step。其余已经完成的训练权重严禁重训。数学等价及全局样本分配回归检查见 `tests/test_cuda_closure.py`。

冻结排程在 `runs/alfworld/closure_cuda/protocol.json`：36 个完整92局队列，其中9个 MI308X 完整队列直接复用，剩余27个整组迁移至 H20（2,484局）。旧 MI308X 不完整队列的180局保留归档但不混入替代队列。1D 与1E全部在H20执行；Bare/M¹/M²-54/Dormant-LoRA在相同H20重跑seen/unseen参照。三种子结果保留各自硬件标签，跨卡漂移单独列出；禁止将MI与NVIDIA结果当作同硬件配对比较。

当前恢复入口为 `scripts/run_cuda_closure.py`，只在四个既有容器派发冻结剩余任务，不申请或停止GPU任务。`scripts/summarize_cuda_closure.py`在所有整组完成后生成最终报告；`--progress`只复算完整回收队列。`scripts/archive_cuda_closure.py`归档新增CUDA与已有MI输出索引，明确列出暂停后无最终归档的旧取消任务，不将取消计为模型失败。它不操作封存的WebShop结果或18配置部署压测。

为提高吞吐，后续整组评测允许同一H20上启动两个独立常驻模型进程，按固定顺序交错划分92个任务。每个进程始终单条推理，保持原生CUDA SDPA、任务局部种子、prompt与解码参数；不通过扩大推理batch改变浮点计算形状。副本首次启动须额外通过同一M¹零残差与6-token预检，并与该卡主进程预检token逐一一致。所有副本结果完成后才写入整组92局完成标记，仍然不混用GPU卡型。当前正在执行的单进程整组不打断、不重跑。
