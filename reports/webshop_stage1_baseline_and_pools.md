# WebShop Stage W1：代码与预检进展归档

状态：**暂停归档，W1 尚未完成；不启动下一轮实验或训练。** ALFWorld 阶段正式封口，Stage 3-d-4 为最终实验；Retail Stage 4-a 保持暂停。本报告记录本次已有工作，不作为 WebShop 基线结果报告。

## 研究目的与上游口径

在数字网页购物交互中验证反事实修正与函数级休眠锚定，检验方法能否跨出 ALFWorld 房间寻路范式。W1 仅准备环境、裸基线和训练数据池，零训练。上游为 [LEAFE / Counterfactual-Distillation](https://github.com/motigrez/Counterfactual-Distillation)，本地核对提交 `d76a45cdd834cc587f781aae4079d827fa5923fa`。

| 项目 | 核对结论与本项目约定 |
| --- | --- |
| 原生环境 | 使用上游 vendored WebShop、SimServer / SimBrowser 和 Lucene，不以自制搜索或云端用户模拟器替代 |
| 商品规模 | small，输入 1,000 个商品；实际加载数与生成任务总数尚待预检确认 |
| 目标生成 | 上游默认 `human_goals=False`，使用合成购物目标 |
| 动作 | `search[query]` / `click[button]`，由页面按钮和搜索栏判断合法性 |
| 预算 | 每局最多 15 步，最近 2 步历史，提示超过 13,000 字符时省略历史 |
| 环境种子 | 固定 1000；上游评测默认 1000，采集默认 0，本项目统一为 1000 |
| 数据角色 | 原上游 test 索引 0–499 封存；拟从原 train 范围中按 seed 101 划 100 个 dev，再按 seed 17 抽 200 个 train 采集任务 |
| 学生 | 拟复用 `Qwen/Qwen3-8B`，revision `b968826d9c46dd6066d109eabc6255188de91218`，MI308X BF16；尚未提交 W1 GPU 任务 |

环境构造函数和终局操作会隐式调用 reset，新增适配器在这两个入口也检查任务分区，避免随机打开封存任务。完整 train/dev/test 清单须在原生环境成功建立、任务总数确定之后冻结；目前仅完成 test ID 元数据封存，不能宣称三划分审计已通过。

与上游需明确区分的适配：无思考模式只要求 `<action>`；解析前剥离私有 `<think>`，不将其放入环境历史；回滚允许重做最后一次购买；反思仅注入分支首个修正步，上游 WebShop 会在整个子分支持续保留经验。本项目采集草稿沿用 ALFWorld 的首步注入方式，后续正常延续步才可候选为 dorm。这些差异尚未经过端到端验收。

## 已有实现与实际检查

- `src/dormant_kv/webshop_env.py`：分区门控、原生环境适配、动作解析与分类、状态快照及前缀重放接口。
- `src/dormant_kv/webshop_rollout.py`：裸学生推理与广度优先回滚采集草稿，复用现有 `Branch` 结构；尚无真实模型运行结果。
- `scripts/prepare_webshop_stage1.py`：构造原生 Lucene 索引、冻结分区、对两条 train 动作前缀做逐字符重放检查的准备入口。
- `tests/test_webshop_env.py`：**3 项测试通过**，覆盖封存/跨分区拒绝、思考内容不执行、动态动作合法性；新增文件语法检查通过。这不等于原生环境确定性验收。
- 建立项目内独立 Python 3.10 uv 子环境 `work/webshop/runtime/.venv`。未修改主项目环境、ALFWorld 环境或已封口归档。
- 已下载商品资源并记录 SHA-256、镜像固定 revision；Google 原始下载未成功，使用公共固定版本镜像。未取得原始 Google 文件的官方摘要，不能声称与原始下载逐字节等同。

## 当前阻塞及证据

真实预检在导入原生 WebShop 引擎时停止：PySerini 0.17.0 的包导入链需要 `onnxruntime`，当前独立环境尚未安装该依赖，错误为 `ModuleNotFoundError: No module named 'onnxruntime'`。因此未建立可验收索引，未生成完整分区 manifest，未运行真实环境重放，也未启动 GPU smoke、dev 基线或 train 回滚采集。

`thirdparty/webshop-requirements.txt` 是原生环境部分依赖清单，**不是完整可复现锁文件**。PySerini、JDK、spaCy 模型及其传递依赖的完整可安装组合仍待补齐；当前代码属于未完成阶段的源码快照。

| 请求产出 | 当前状态 |
| --- | --- |
| test ID 封存 | 500 个索引元数据已固定；公开证据仅发布数量与摘要，不发布测试内容 |
| 完整分区和两两零交集 | 未完成 |
| 原生确定性重放 | 未完成；不能用 3 项契约测试替代 |
| 2 局 train GPU smoke | 未启动 |
| dev 前 10 局两种解码探测 / 全 100 局 | 未启动；无成功率、平均分或耗时结果 |
| train 200 局根轨迹与翻盘采集 | 未启动 |
| 冻结 wake / dorm 池 | 尚不存在；不能将未采集记为实验收集到 0 条 |

机器可读状态、资源摘要和本地检查见 [evidence/webshop/stage1](../evidence/webshop/stage1/)。原始数据、完整日志、权重和封存测试清单不进入公开快照。

## 后续接手与 W2 门控

只有用户重新要求推进后，才补齐原生环境依赖并重跑预检。随后依次完成分区冻结、真实重放、2 局单卡 smoke、前 10 个 dev 任务的两种解码探测并锁定配置、100 局 dev 基线、200 局 train 回滚采集和严格 wake/dorm 冻结。

W2 三项门槛目前均为 **未验收**：确定性重放通过；100 局 dev 全部有效且有至少 15 pp 成功率提升空间；至少 100 条合法且终局严格翻盘的 wake，并有等量分层 dorm。所有后续采集仅允许 train/dev；WebShop test 与 Retail 独立测试继续封存。

本次仅归档与同步，不自动补跑 W1，不启动 W2 或其他下一轮实验。
