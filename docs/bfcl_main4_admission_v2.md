# BFCL-V4 官方四类准入修订（2026-12-10）

本修订由用户明确授权，仅适用于 Base、Long-Context、Missing Functions、Missing Parameters 四类的 **320 / 160 / 120 / 200** 划分及已准入的 **Qwen3-14B Thinking**。旧五类 Qwen3-8B no-think 的 28W 准入失败记录、DeepPlanning 门槛均不变。

原始协议不覆盖，修订另存为 [main4-admission-amendment-v2.json](../evidence/bfcl_v4_mt/main4-admission-amendment-v2.json)。原协议 SHA-256 为 `fcb658f18bfebd625da429ed7ccf12de1896ab695ca8929c04f11a0f8544c35a`，四类划分 SHA-256 为 `76db9458f85227e8fcbac68822f052d8e3227ca8f4737c360d404818b5494177`；修订 SHA-256 为 `d823944b1d7c26e25e001757dc6d8855d15404dcc07b3e9876a71e3163d80c7e`。

## R1 准入与六组匹配训练

| 严格去重 wake 数 | 冻结条件 | 六组训练 |
| --- | --- | --- |
| <64 | 不准入 | 不训练 |
| 64–119 | 三个全局反思轮次全部完成 | 2 epochs，32–60 updates |
| ≥120 | 可在已完整完成的轮次后提前冻结 | 1 epoch |

目标仍为 80–160 条；原冻结上限 240 不变。候选数量不能直接当作已冻结数量，必须同时满足严格翻盘、去重及同源均衡 dorm 覆盖。dorm 与选中 wake 精确 1:1，继续保持动作类别均衡和状态零交集。禁止借用 dev/test 补池。

六组固定为 Unanchored KV、Dormant KV M¹、Unanchored LoRA、Dormant LoRA、Offline SFT KV、Offline SFT LoRA。六组共享 wake 文件、行号、顺序、逻辑 rank 与生成种子；第二 epoch 重复同一 seed=17 冻结排列，不额外引入随机种子。原逐次生成种子公式 `17 + step*8 + logical_rank` 保持不变。每 epoch 保留实际尾批，不补重复样本、不丢尾部；总更新数为 `epochs * ceil(N_wake/4)`，例如 79 条对应 40 次更新。

仍最多三轮反思种子 `17 / 100017 / 200017`，depth≤2；根轨迹仅复用原 seed=17 缓存。其余学习率、载体、冻结教师、完整 completion Forward KL/CE、warmup、衰减与裁剪不变。

## R2 与固定槽位 M²

R2 只使用预留 160 道 train_r2，必须绑定最终 M¹。严格 wake_r2 **≥24** 且等量均衡 dorm 合格时，按固定 32 槽原位 `M²=M¹+ΔM²` 训练 **2 epochs**。

每步逻辑 batch 仍为 `2 wake_r2 + 2 wake_r1 replay + 2 dorm_r1 + 2 dorm_r2`。每条 R2 wake 精确消费两次，更新数 `ceil(2*N_r2/2)=N_r2`，24–48 条对应约 24–48 次更新；不另设步数截断。其他流沿用固定种子的确定性无放回轮转。最终 child 必须通过零误差逐比特回滚，keys/values 例外数均为 0。少于 24 条按原预设跳过 M²，不降低到更少样本训练。

九组对照、配对统计族、开发工程验收和唯一盲测放行次序不变。M² 跳过证明在池汇总、最终组表及封存任务读取三处均使用同一 24 条阈值，并绑定本修订与四类划分。

## 当前执行与接续

三轮已完整核验：320+175+153=648 个 task-seed 案例、82 个严格翻盘任务，91W/475D 候选。修订审核正式冻结 **91W+91D**，六组2 epochs、46次更新，M¹及五个对照已在六个保留H20执行槽启动并产生正常梯度；Text Playbook一次生成的12条完整规则为354 tokens，低于400-token下限；缓存已归档，用户授权的原354-token单次生成特例已冻结并完整OSS回读，新增生成0次。六个R1训练组已全部完成并归档，八卡R2原160题全部完成，冻结25W+25D；M²已完成25次更新及零误差回滚，最终九组已冻结，尚无留出评测成绩。八张H20全部保留。

冻结池manifest SHA-256：`ac6b0fb3bb38881656fefcf9823da0caa4893bd41fa706de77fd98d8a32e2b8c`。新基座选择SHA-256：`265a621ae153ebb0a708e8252beff9bd5c7fcdd4b12da4667441f7d3cb66ed06`。

`run_modern_bfcl_admission_v2.py` 在原采集完成后，用独立审核任务重新读取已有案例并按新门槛冻结 `frozen-pools-v2`，不停止原协调器、不重新采样、不覆盖旧协议或池。新任务使用包含修订模块的源码清单，避免旧常驻协调器的源码包缓存影响。执行回执默认通过 OSS CLI 回收验证。

训练入口为 `run_modern_bfcl_training.py --thinking-main4`；只读取本修订的已验证冻结池状态，独立于旧五类训练队列。训练准备和执行均重新推导 epochs，不能通过 job spec 偷改。R2 沿用 `modern_collect_bfcl.py --round 2` 和 `modern_finalize_bfcl_pool.py --round 2`，显式传入新冻结的 `base-selection-v2.json` 与最终 M¹。

本文件是修订后的执行依据；原协议、旧门槛及历史报告保留用于追溯。任何尚未完成的采集、训练或评测不得记为实验成绩。


## R2 → M²自动接续

`run_modern_bfcl_thinking_r2.py`等待实际最终M¹检查点及完整OSS归档，不读取中途第4步或未完成目录；父路径取当前M¹回执中的实际checkpoint，覆盖资源恢复后的新目录。随后在空闲保留槽运行8个独立R2分片，共160题，仅1轮seed=17、depth≤2，保持既定Thinking动作/反思配置。R2不足24W按预设跳过M²；达到准入且均衡dorm合格时，`modern_prepare_bfcl_training.py --parent-manifest ...`只生成M²任务，不重跑六个R1对照。M²使用干净的slot06/08/09候选，加载前要求实际空闲显存≥110 GiB；采集要求≥64 GiB。这些是资源门控，不改变输入、解码或训练配方。

M²固定2 epochs及2 R2 wake + 2 R1 replay + 4 dorm，最后回执必须显式携带逐比特回滚keys/values零例外与同一父检查点SHA。整个接续不访问dev/test；最终九组冻结和开发工程验收仍为另一步骤。


最终组冻结的跨执行槽接续：R2完整审核会将报告按内容SHA保存到共享Jindo的`audit-reports/`，控制回执返回`persistent_audit`路径与SHA；最终冻结核对该指纹后读取。`modern_freeze_bfcl_finals.py`可接收既有`--spec`文件，或只含路径/指纹的`MODERN_BFCL_FINAL_SPEC`元数据，并在当前四类命名空间冻结执行规格。原五类base-selection文件不再是四类冻结的隐式依赖。已有开发评测摘要本就写入共享Jindo的`summaries/`，无需从另一个容器本地目录读取。冻结组表默认不解封测试；`--release-test`仍是独立步骤，须通过完整开发工程验收。


## 最新停止边界（2026-12-11用户明确决定）

DeepPlanning正式关闭，诊断报告与证据已归档，不再追加任何模型/GPU工作。BFCL仅继续最终九组各120题dev，并从同一已生成轨迹补齐四子类成功率、工具语法/执行器解析合法率、思考未闭合、截断标记比例及平均生成token长度。全部完成后立即汇报并暂停；即使原开发工程门控全部通过，也不得自动调用`--release-test`或运行test-200。是否放行测试或做根因修正，等待用户另行决定。

指标统计通过OSS CLI逐块在内存完整回读、验证归档与每条轨迹SHA，只保存计数/指纹；不额外采样、不重判成功率、不调用模型API。思考和截断比例以助手生成次数为分母，并附任务级比例；token长度采用原始token_ids，包含完整思考、动作及EOS。纯语法合法率与执行器接受率分别给出，后者还包含可用函数名等运行时校验。


最终执行回执：九组dev共1080条及全部诊断已完成，72分片退出0，两个协调器自然退出；M²21/120、M¹23/120、Bare27/120、Dormant LoRA30/120。遵照上述用户边界，当前等待决策，未解封test-200。完整数据见`reports/bfcl_v4_dev_results.md`与`evidence/modern_benchmarks/dev-completion.json`。
