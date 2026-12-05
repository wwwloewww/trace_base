# B 断连排查与资源认证状态

2026-11-26，时间均为北京时间。模型保持 `deepseek-v4.1-flash-1017`，端点保持已有北京百炼业务空间，未切换供应商或密钥。

## 结论

B 已通过最小文本和完整工具往返，原先的断连不意味着模型不存在、权限不足或工具参数不受支持。可行处理是项目客户端显式直连，并保留有限重试与预算记账。当前证据将问题定位为间歇性的请求链路异常，尚不能进一步断定本机代理还是上游网关关闭了连接；没有取得代理或服务端日志，不声称已找到底层根因。

## 受控排查

| 回执 | 路径／请求 | 结果 |
|---|---|---|
| [b-default-text.json](b-default-text.json) | 默认环境代理；无工具，无 enable_thinking 扩展参数 | 17:24:57，1.148 秒后 RemoteDisconnected，未收到 HTTP 状态 |
| [b-direct-text.json](b-direct-text.json) | 同模型、同最小文本，显式直连 | 17:25:01，HTTP 200，返回 OK，0.787 秒 |
| [a-default-control.json](a-default-control.json) | A，同默认路径，最小文本 | HTTP 200；非全局所有请求均失败 |
| [b-direct-roundtrip-1.json](b-direct-roundtrip-1.json) | B 直连，tools 与 enable_thinking=false，回传真实 echo 结果 | 两请求均 HTTP 200；合法 echo 参数，最终 OK |
| [b-direct-roundtrip-2.json](b-direct-roundtrip-2.json) | 新进程重复上述完整往返 | 两请求均 HTTP 200；合法 echo 参数，最终 OK |
| [b-default-roundtrip-control.json](b-default-roundtrip-control.json) | 同样的完整往返，恢复默认路径 | 两请求也成功；否定“默认代理路径必然失败”的强结论 |

默认 Python 代理来源为环境变量 HTTP_PROXY/HTTPS_PROXY，均指向 `127.0.0.1:13660`，代理 URL 无认证字段。未检查或修改代理进程配置。显式直连保留 TLS 验证，不跟随携带认证的重定向。

最小文本不含工具或 thinking 参数仍发生过断连，而带原参数的工具往返已成功，因此这两项不是该错误的必要条件。HTTP 200 和实际内容证明所选快照在本业务空间可调用，但不能承诺未来每次请求成功。后续默认路径成功也可能是瞬时恢复；直连是已验证的可用处理，不是严格证明的永久修复。

本轮成功响应合计 2,069 tokens（含默认路径对照）；断连请求没有 usage，费用仍待核账，不能记为零。此前 A/模拟器的 599 tokens 属于上一轮，单独计入总台账。

## 可复现入口与执行约束

诊断入口为 `scripts/probe_bailian.py`，从已有钥匙串配置在进程内读取凭据，只打印合成探测文本、状态、usage 与请求 ID，不打印认证头或密钥。运行示例：

```sh
python3 scripts/probe_bailian.py --route direct --model deepseek-v4.1-flash-1017 --kind roundtrip --disable-thinking --output reports/b-direct-roundtrip-new.json
```

使用新的输出文件保留每次证据。该脚本是有限诊断程序，不是生产 provider；正式客户端需要实现项目指导中的重试、预算预留与工具动作去重。当前无需替换 B 模型、放宽 TLS 或修改全机代理。

## 灵境资源认证

17:25:06 重新查询 L20/H20/H20-141GB/A100-Big，得到 `AUTH_OR_ACCESS_HTTP_302`，没有取得任何空闲数。需要用户在已登录的 FBI GPU 看板复制页面请求的 cURL，并在本机运行现有认证导入器；这不是百炼 API Key 问题，也不需要刷新任务/日志 Cookie。

看板：https://fbi.example.invalid/dashboard/view/page.htm?id=1523696

Chrome 开发者工具 → Network → 刷新 → 找到 `page.htm?id=1523696` 成功请求 → 右键 Copy as cURL。保持剪贴板原样，在终端执行：

```sh
/Users/example-user/Documents/agentrsi/fuxian/retro-harness/.venv/bin/python /Users/example-user/.codex/skills/agentrsi-workflow/scripts/import_auth.py paste --service resources
```

可先把命令放入终端，再复制 cURL，最后按回车，避免复制命令覆盖认证剪贴板。导入器先在线验证再保存权限 0600 的 `~/.aispace-fetcher/fbi_cookies.json`；用户只需报告 `AUTH_VERIFIED_AND_SAVED` 或错误状态，不把 cURL/Cookie 发到聊天。

### 用户刷新后的验收

用户已确认刷新。17:28:30 单独查询 L20 成功；17:28:50–53 再次查询全部四个候选池成功、退出码 0，回执为 [aispace-resources-20261126.json](aispace-resources-20261126.json)。查询分钟为 17:28，未使用回查。

| 资源池 | 看板空闲 / 总数 |
|---|---:|
| L20 | 3 / 26 |
| H20 | 0 / 16 |
| H20-141GB | 0 / 79 |
| A100-Big | 0 / 80 |

资源认证恢复已验证。源接口未提供数据实际更新时间（data_updated_at=null）；此表是查询分钟的看板计数，不代表个人可分配额度或资源预留。正式提交前仍需重查实时卡池、需求额度和权限。本次未提交训练任务。
