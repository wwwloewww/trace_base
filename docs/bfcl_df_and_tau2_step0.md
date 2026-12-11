# BFCL Decision-Focused 与 τ² 本地模拟器双轨（2026-12-11）

用户已授权重新启动这两条独立轨道；DeepPlanning保持正式关闭。仅使用保留的8张H20，不调用付费外部API、不用Docker，不解封BFCL test-200，不读取或触碰`manifests/retail_independent_test_v1.json`。数据、缓存、检查点、轨迹在Jindo/OSS；复用现有可执行uv环境，避免容器18.45GiB盘。

## A：固定三组 Decision-Focused Wake KL

完全复用BFCL R1池`ac6b0fb3bb38881656fefcf9823da0caa4893bd41fa706de77fd98d8a32e2b8c`，91W+91D及Qwen3-14B Thinking。新目录仅为`bfcl-thinking-action-focused-v1`，不覆盖旧归档。DF-Unanchored KV、DF-Dormant KV M¹、DF-Dormant LoRA三组各从同一初始化训练2 epochs、46步，逐条wake/dorm顺序及生成种子沿用原配方。warmup4、余弦floor0.1、裁剪1、冻结裸教师、skip_tokens=0不变。

wake中以tokenizer.encode核验单token `</think>`：该token及此前权重0.05，之后的动作、回复及EOS权重1.0；无闭合则全序列0.05。KL按**原completion token数**归一化，不除以权重和，保留未闭合样本的0.05倍梯度衰减。dorm仍全序列权重1.0。KV lr=5e-4，LoRA lr=5e-5。

相对历史对照，用户配方同时改变wake权重与学习率，因此不能把新旧差异单独归因于其中一个因素；不擅自增添第四组。3组仅评测原120题dev，复用同型H20 Bare27/120及原始配对身份。统计闭合、截断、生成长度、工具格式及四子类结果。DF-Dormant KV没有明显超过Bare则按止损停止BFCL调优；达到明显提升且未闭合≤4.5%也只汇报，R2/M²与test仍等待用户决定，不自动启动。

## B：τ² 本地冻结用户模拟器 Step 0

优先使用已有Qwen3-32B no-think贪婪用户模拟器，必要时实测14B吞吐；不复用云端用户生成。先只盘点官方Retail/Airline/Telecom的身份与已有角色。Retail沿用`retail_v1.json`的54 train、20 dev、40 official test边界，只取其train身份；不读取独立测试清单。Airline/Telecom按seed17预先冻结只读分区、记录SHA，正文只允许train角色进入执行。

确定性验收固定14B no-think学生与冻结本地no-think用户模拟器，全部贪婪，在Retail前10道train上两次运行，要求完整轨迹/官方reward100%一致、格式合规≥95%，另查无幻觉越权。后续Retail前20题、Airline前15题分别测14B no-think和Thinking（单步1024）；Thinking沿用固定seed17的Qwen采样配置0.6/0.95/20，不把已知不适合Qwen3 Thinking的贪婪解码套到甜区探针。14B过弱才加测已有32B。

失败局最多3处接力回滚；只有最终官方reward==1才能计严格翻盘和wake候选，不能用局部修正成功替代。分别报告裸通过15%–65%甜区、失败根条件严格翻盘≥25%的准入观察，不凭小样本保证80–120条全量产出。只完成预检和探针，不自动做全量采集或训练。

## 分配与停点

A实际使用slot09/04/05独立并行三组训练；B使用slot01/02/03/06/08中的适合空闲显存的槽，32B优先选择干净卡，避免slot01旧服务共占显存。复用占卡任务，不释放任何一张卡。具体实际空闲显存、模型路径及运行回执随任务记录。

A输出`reports/bfcl_v4_decision_focused_diagnostic.md`；B输出`reports/tau2_local_sim_step0_probe.md`与`evidence/tau2_local_sim/`。均归档OSS、完整回读SHA、同步GitLab/GitHub，各轨道达到本轮停点后暂停等待用户决定。


实际身份盘点已完成：Retail官方base114，既有train/dev/official-test54/20/40不变；Airline官方base50，保留official-test20，seed17从原train30中取dev10，得到20/10/20；Telecom主榜base114，保留official-test40，seed17从原train74中取dev20，得到54/20/40。Telecom辅助small20/full2285单列，不混作主榜任务数。该步骤只读官方分区身份，不读任务正文或独立测试清单。

旧slot03/04/05各有历史模型服务驻留；初始110GiB空闲门控在模型加载前终止，原回执保留。Unanchored转到干净slot09；M¹/LoRA在原slot04/05按同规模历史训练的100GiB资源门控重启，未改科学超参，未结束旧服务。Unanchored已出现首步正常梯度，首4条采样均闭合。32B优先从已验证OSS权重缓存恢复到共享Jindo，不下载至Mac或容器根盘。

## 本地 τ² 执行约定（2026-12-11，实现已就绪，真实验收待运行）

官方固定源码使用 Python 3.12，模型仍调用原 CUDA Python 3.10 环境；二者仅通过同机 JSON-lines 管道通信。每个执行进程只加载一次冻结14B学生与32B用户/本地裁判模型，角色请求不共享对话缓存。CPU软件在可执行tmpfs使用、归档及缓存放共享Jindo，GPU权重不落容器根盘或Mac。禁用外部LLM调用入口。

只将 Retail 前20条train、Airline前15条train对象投影进运行数据目录。官方全量任务文件仅作词法扫描以定位顶层ID，未选中对象不JSON反序列化、不打包、不交给模型；不能把这表述为原始文件零字节读取。独立Retail测试清单始终不打开。共享业务DB与策略属于环境静态资产，和任务正文分开记录。

确定性验收使用14B no-think学生、32B no-think用户，全贪婪；同一任务两次同卡运行。冻结的canonical摘要包含对话内容、工具参数/观测、生成token IDs、终止原因及官方reward；排除时钟与请求ID，工具ID规范化。格式通过率按非空、无思考泄漏、无工具调用的用户消息计算；另外用冻结32B贪婪审查幻觉越权、约束违背及提前妥协/STOP。该质量门控为模型审查加程序检查，不声称人工保证。

通过10对验收后，70个14B根运行（35题×两模式）先全部完成再决定是否32B补测；两模式聚合通过率均低于15%才补32B两模式。Thinking固定温度0.6/top_p0.95/top_k20及局部seed17+turn，单步1024，不使用贪婪Thinking。模型原生上下文不足直接记录，不静默裁剪。环境步上限沿用固定官方Orchestrator默认100，非旧40次调用限制。

接力修正由本地32B读取train特权场景、官方判分条件和失败证据定位最早问题动作。每次严格回放成功前缀环境状态并恢复相同用户状态，仅在本次修正动作提供hindsight；后续纠错点必须晚于此前纠错点，总计最多3处。局部修正不算wake，只有原根失败且最终官方reward=1才计严格翻盘。本轮不进行完整建池或训练。

## τ²统一Flash运行时验收（2026-12-11）

Math SDPA在slot03真实前向时OOM，因此旧Math尝试均作为基础设施历史保留，不与新主验收混合。官方原生SDPA Flash前向用于冻结推理，关闭Math/efficient/cuDNN后端，`torch.use_deterministic_algorithms(True, warn_only=False)`，仍为BF16与原有贪婪/固定种子采样。模型沿用已跑通的原加载路径；直载尝试因Accelerate依赖兼容问题在生成前退出，回执单独保留。不安装第三方flash-attn扩展、不改变Torch CUDA轮子。

CPU核心源码/任务投影保持原冻结包；实际GPU适配器另记代码SHA与`flash-v2`标识，正式10题双次验收的所有分片必须匹配同一适配器SHA。权重、任务、提示及解码不改。不同SDPA后端不保证逐位相同，因此旧Math结果仅归档，不填入新Flash主表。[PyTorch确定性说明](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/randomness.md)。

正式接续入口为`run_modern_tau2_flash.py`，确定性验收3个逻辑分片、同一任务两次同卡运行。通过后按当时实际空闲且能容纳双模型的卡预先冻结probe分片数，避免barrier等待未部署的分片。Una训练完成而A最终组清单尚未冻结时，可临时借用空出的slot09；不抢占运行中的A任务。所有20条新验收完成前不启动probe，更不开始全量采集或训练。

## 用户模拟器与裁判角色修复（冻结 review-audit-v3）

Flash-v2的10对重跑在canonical/reward均0翻转、格式86/86；自动质量审查标记6/10，但该数量不能直接等同于6个真实质量缺陷。归档实例证明原用户在助手未满足要求时提前STOP；同时原裁判把助手退款错误算作客户违规。通用提醒不能修复该前缀；固定greedy两遍“原始客户草稿→客户可见证据复核”能产生完全重复的抗议和转人工回复。单独冻结角色显式、先理由后布尔值的审查后，对同一原始/修复前缀分别判提前结束/无违规。此为有限前缀校准，不等同于完整验收。

新profile对每次客户回复固定执行草稿与复核两次32B no-think greedy，无条件执行，不按reward路由，不对失败反复重采。仅提取复核JSON中的customer_reply提供给学生；草稿、复核理由及原始token序列均私有归档，对话中不可见。环境、任务、学生、官方reward裁判与解码不改；只有独立simulator_audit采用修正角色标注。CPU驱动与profile指纹冻结，完整10对必须在新profile下从头运行，不混用旧Flash或Math输出。所有新验收通过后才接70条train根与depth≤3探针；再次未通过则报告并停在门控，不继续提示词筛选。

slot02按用户明确授权仅清理旧PID342/861，实际空闲显存108576MiB（约106.03GiB），保留其他旧服务和GPU任务。控制器非法大写命令ID导致的退出已修复；发布前拒绝非法ID，执行器遇非法请求保留心跳。CPU软件备份已在OSS完整回读校验。

资源恢复与格式恢复补记：M¹原slot04在完成44/46步后，于第45步反向OOM，原输出没有中途可恢复optimizer/checkpoint。原44步输出先完整归档，保持旧目录，转干净slot09在独立m1-clean9-recovery-v2目录从相同初始化重跑46步；其他两组最终模型不重训。仍只使用最终46步检查点。

review-v3初次完整验收因客户复核JSON格式异常中止，不能计完成或质量通过。单分片观测修复确认：171-token输出在EOS前已给齐三字段和完整字符串，仅遗漏最末对象闭合符。解析器仅允许在JSON解码错误位于严格EOF、补一个`}`即可满足同一严格schema时修复，不补字符串或值，不改变原始文本/token保存。其余JSON错误仍失败。新完整验收使用review-v3-eof运行标识，在2/3/6/8四张H20上从头双跑10题，不混用旧失败尝试；M¹干净卡不借给B。
