# H20 多模态与现代 Agent 基准轻量探针

2026-12-10。**A 线已完成并封口；B 线主动暂停收尾。五张 H20 按用户最新指令继续保留，不释放。当前等待下一轮基准拍板，不自动下载模型、启动训练或运行新基准。**

## 实测结论与边界

在现有单张 NVIDIA H20-141GB 容器上执行，Python 3.10.10、PyTorch 2.6.0+cu124、Transformers 5.2.0、CUDA SDPA。远端探针耗时 **4.52 秒**，其中随机微型 VLM 计算 **1.16 秒**；该计时不包含停采、本机元数据准备和文档同步。本轮没有下载预训练 VLM 权重，没有新增 GPU 平台任务，也没有运行基准轨迹或训练。

- **VLM 缓存机制预检通过**：两层随机 FP32 `Qwen3VLForConditionalGeneration`，真实图像 patch 前向，32 个普通文本 token 预填充缓存；后续 `[3,1,9]` M-RoPE position_ids 三轴统一偏移 +32。分段与整段前向最大 logit 误差 **1.7881393e-7 < 1e-4**。DeepStack 启用两层，整段41个位置中仅4个图像位置被选中，前32个文本位置被选中数为0。两种 VLM 类均能从当前 Transformers 原生导入。
- **当前缺少桌面/移动端执行依赖**：CPU 有虚拟化标志，但 `/dev/kvm` 不存在。QEMU、Docker、Podman、Singularity/Apptainer、Android Emulator、ADB、Chromium、Xvfb 均未找到；Docker socket 不存在。Playwright 未安装，离线 HTML 截图未生成。
- **不能把依赖缺失误写为禁止嵌套容器**：当前有 `CAP_SYS_ADMIN`，`Seccomp=0`、`NoNewPrivs=0`，mount/user namespace 轻量探针均退出0。实际嵌套容器、cgroup/网络/设备映射仍未验收。
- `/tmp`、`/root`、`/workspace` 共用64 GiB盘，剩余约 **18.45 GiB**。现有离线模型在 Jindo 项目挂载内，仅发现 A/B 缓存目录。Jindo 的 statvfs 返回约8 EiB合成容量，**不能当作真实配额**。项目授权 OSS 顶层22个目录/对象未发现三个候选模型的名称匹配，但未递归检查内容寻址缓存，因此不能声称 OSS 全局没有权重。

微型预检仅证明当前实现的缓存/位置与图像特征路径可组合；使用随机小配置中的普通文本ID，不等于真实8B/32B权重、真实聊天模板、训练稳定性或任务能力已验收。[Transformers 5.2.0 官方实现](https://github.com/huggingface/transformers/blob/v5.2.0/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)。

## 基准决策矩阵

“可行”表示依赖与架构存在可落地路径；**本轮均未完成端到端基准部署或评分**。是否采用仍由用户决定。

| 基准 | 判定 | 当前阻塞与离线条件 |
|---|---|---|
| [AndroidWorld](https://github.com/google-research/android_world) | 受阻（当前容器） | 缺KVM设备、Emulator/ADB，Python3.10低于官方3.11+；需模拟器执行端与预置应用。 |
| [OSWorld-Verified](https://github.com/xlang-ai/OSWorld) | 受阻（当前容器） | 缺VM运行时/镜像及KVM设备；可另配桌面执行端，但本轮未验收。部分任务仍依赖在线服务。 |
| [VisualWebArena](https://github.com/web-arena-x/visualwebarena) | 受阻（尚未部署） | 缺浏览器和网站后端/资产；网站可部署于独立CPU执行端，不要求模型容器自身具备KVM。 |
| [BALROG](https://github.com/balrog-ai/BALROG) | 可行（需分环境补依赖） | Crafter/BabyAI视觉可走CPU渲染；当前均未装。MiniHack/NLE有本地编译依赖，不能称全套纯Python。当前最新版MiniGrid要求3.11+，应匹配官方BabyAI历史版本。 |
| [EmbodiedBench](https://github.com/EmbodiedBench/EmbodiedBench) | 受阻（尚未部署） | 依子环境需要AI2-THOR/Unity、Habitat或CoppeliaSim/PyRep与资产；EGL/X显示链未验收，非纯Python。 |
| [BFCL-V4](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) | **可行，优先轻量候选** | `bfcl-eval`支持Python>=3.10，当前未装；多轮本地函数与状态检查适合离线。V4 web_search需要联网搜索，不应混称离线。 |
| [AppWorld](https://github.com/StonyBrookNLP/appworld) | **可行，需独立Python3.11+环境** | 当前版本不满足；需解包官方代码并预置本地数据库。四分区为train/dev/test_normal/test_challenge；本地API模拟无需真实外部应用账户或Docker。 |
| [Terminal-Bench 2.0](https://github.com/harbor-framework/terminal-bench-2) | 受阻（当前容器） | 需Harbor、Docker兼容隔离执行端及任务镜像/资产；不能用普通子进程替代官方容器执行协议。 |

BFCL官方数据说明列出Base、Missing Parameters、Missing Functions、Long-Context、Composite各200条，共 **1,000条**多轮任务；排除Long-Context的常用四类为800条。本次未下载题目，数字来自官方说明，后续选定版本时须冻结文件并逐文件重数。V4新增Web Search 200条、Memory 465条，不属于上述离线多轮1000条。[官方数据组成说明](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/bfcl_eval/data/README.md)。确定性仍需固定状态、时间、随机种子并做重复执行验收，不能仅凭Python函数实现就认定完全确定。

安装性检查仅访问PyPI元数据：`bfcl-eval 2026.3.23`要求>=3.10，`appworld 0.1.3.post1`要求>=3.11，`minigrid 3.3.0`要求>=3.11；没有安装或升级现有CUDA环境。官方AppWorld离线部署包括`appworld install`及`appworld download data`，本轮仅核对说明，未执行下载。[AppWorld安装说明](https://github.com/StonyBrookNLP/appworld#-installation)。

## 模型决策矩阵

三个公开仓库均返回Apache-2.0协议与非门控元数据；本机仅获取配置和tokenizer配置。HF小文件访问成功；镜像站尝试返回HTTP错误，不能据此认定其权重可下载。语言层配置与当前原生实现均为标准全注意力，未见混合线性注意力；UI-TARS配置明确`use_sliding_window=false`。

| 模型（确切公开ID） | 固定revision | 语言层 / KV头 / head_dim | 判定 |
|---|---|---|---|
| [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` | 36 / 8 / 128 | **架构可行**；`qwen3_vl`，当前5.2.0原生支持，微型图文KV测试通过。真实权重未载入。 |
| [ByteDance-Seed/UI-TARS-1.5-7B](https://huggingface.co/ByteDance-Seed/UI-TARS-1.5-7B) | `683d002dd99d8f95104d31e70391a39348857f4e` | 28 / 4 / 128（由3584/28推导） | **架构可行、待完整验收**；`qwen2_5_vl`原生类可导入，本轮没有对该架构做图文缓存数值测试。 |
| [Qwen/Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) | `0cfaf48183f594c314753d30a4c4974bc75f3ccb` | 64 / 8 / 128 | **架构可行、待显存验收**；同`qwen3_vl`，微型结果只覆盖共同机制，未证明32B实际训练可行。 |

## B线收尾与归档

B线因主实验转向现代多模态/Agent基准而主动收尾，**不是模型失败或train64止损失败**。最终保留365局完整R1采集；Bare seen/unseen各92局、train64门控12/64；首256局核验的105条严格翻盘状态（来自75个游戏）全部保留。未冻结B训练池，未启动四组训练、M²或后续评测；没有将B盲测分数用于决策。

已核验五卡B actor/client均为0；五张H20占卡任务按最新指令继续保留。280份源归档共158,295,482字节均已有完整OSS回读和本地SHA校验；收尾索引逐一关联原始归档，不以摘要替代原始数据。主动中止分片原样保留，不计作模型失败。

- B收尾元数据包SHA-256：`374b10da02d9350487f71124576978fc4d8c24db96669eb13b09285642e60b51`。
- B收尾索引SHA-256：`504cf4adf4be3295131c4234285b26d42d082e683dc07dcec107db94092f0271`。
- 远端探针归档SHA-256：`98d8031c0a5a7128db0f8de835ce596e81c153624c25db5a7a13851c8cb88fa7`。
- 轻量决策摘要SHA-256：`9f42e5cf5116fd0f2e887a440ae1085b21c8ed9324d0baaa7a67b10a7115a4c1`，已完整OSS回读。

原始轨迹、权重、私有控制链接不入Git。证据入口为[probe-summary.json](../evidence/probe_multimodal/probe-summary.json)与[B-user-closure.json](../evidence/alfworld/cross_model/B-user-closure.json)。A的完整六组结果仍见[跨模型报告](alfworld_cross_model_llama31_qwen14b_results.md)。Retail独立测试集与历史Qwen3-8B/WebShop归档保持未触碰。

**建议供拍板：优先评估BFCL离线多轮或AppWorld作为现代工具调用主线；若要求视觉主线，可先考虑BALROG分环境或另配VisualWebArena执行端。当前不自动落实任何选型。**
