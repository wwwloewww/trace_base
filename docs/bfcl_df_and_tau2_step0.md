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
