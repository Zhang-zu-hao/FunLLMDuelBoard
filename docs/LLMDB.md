# 服务与模型接入

从项目根目录启动，先参考 [首页](../README.md) 安装 Web 依赖。训练和本地大模型另需 [模型依赖](../requirements-llm.txt)。可以复制 [.env.example](../.env.example) 为本地 .env 后用 Bash 的 `set -a; source .env; set +a` 导入。

| 参数 / 环境变量                                    | 默认        | 说明                                            |
| -------------------------------------------- | --------- | --------------------------------------------- |
| `--host` / `LLMDB_HOST`                 | `0.0.0.0` | 监听地址                                          |
| `--port` / `LLMDB_PORT`                 | `8877`    | 端口                                            |
| `--no-tunnel` / `LLMDB_TUNNEL=off`      | 默认开启公网    | 关掉本进程里的 cloudflared                           |
| `--public-url` / `LLMDB_PUBLIC_URL`     | 空         | 大厅展示的固定公网地址，如 `https://chess.example.com`     |
| `--tunnel-token` / `CLOUDFLARE_TUNNEL_TOKEN` | 空         | Named Tunnel token；有 token 时不再用 trycloudflare |

若用反向代理或外置隧道，请自行控制入口访问权限。仅在本机运行时使用 `--host 127.0.0.1 --no-tunnel`。上传接口通过 `LLMDB_UPLOAD_TOKEN` 校验令牌。自定义引擎和服务密钥请放到本地环境中。

### 直接和未做棋类微调的基础模型下棋

大厅选择 **基础大模型（未微调）** 即可使用。模型只接收统一 Game IR 和当前合法着法列表，不加载
`board-llm` 的 LoRA adapter；服务端规则环境仍是最终裁判，模型输出非法着法时自动从合法列表兜底。

通过 `LLMDB_BASE_LLM_MODEL` 指定本地模型目录。

```text
/path/to/Qwen2.5-7B-Instruct
```

也可以连接 OpenAI 兼容的 `/chat/completions` 服务：

```bash
export LLMDB_BASE_LLM_BASE_URL=http://127.0.0.1:8000/v1
export LLMDB_BASE_LLM_API_MODEL=Qwen2.5-7B-Instruct
export LLMDB_BASE_LLM_API_KEY=       # 可选
```

选中基础大模型后才加载权重。有空闲 GPU 时加载到那张卡，否则用 CPU：

```bash
export LLMDB_BASE_LLM_MODEL=/path/to/base-model
export LLMDB_BASE_LLM_DEVICE=cuda:0
```

## 配置

| 变量                                                                            | 作用                                                                                       |
| ----------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `LLMDB_CUSTOM_AI_URL`                                                    | 自定义着法服务。`POST` JSON `{"mode","fen","legal_moves","side","level"}` → `{"move","comment"}` |
| `LLMDB_CUSTOM_AI_KEY`                                                    | 可选，`Authorization: Bearer …`                                                             |
| `LLMDB_POLICY_NET_URL` 或旧名 `LLMDB_ZZH_URL`                                                          | 自训练档 HTTP 模型（约定同上）                                                                       |
| `LLMDB_POLICY_NET_DIR`                                                          | 自训练权重目录，默认 `engines/policy_net`（旧 `LLMDB_ZZH_DIR` 兼容）                                                                 |
| `LLMDB_LOCAL_AI_DIR`                                                     | 用户上传的本地权重，默认 `engines/local`                                                             |
| `LLMDB_LLM_BASE_URL` / `LLMDB_LLM_API_KEY` / `LLMDB_LLM_MODEL` | OpenAI 兼容解说                                                                              |
| `LLMDB_BOARD_LLM_ADAPTER`                                                | LLMDB棋语 LoRA 目录；默认扫描 `artifacts/models/best/board-llm`，棋语基座可用 `BOARD_LLM_MODEL` 指定                                        |
| `LLMDB_BOARD_LLM_DEVICE`                                                 | `auto` / `cuda:0` / `cpu`；训练时请让网站用 `cpu` 或空闲卡                                            |
| `LLMDB_BASE_LLM_MODEL`                                                   | 未做棋类微调的本地基础模型目录或 HuggingFace model id                                                    |
| `LLMDB_BASE_MODEL`                                                       | `LLMDB_BASE_LLM_MODEL` 的别名                                                          |
| `LLMDB_BASE_LLM_BASE_URL`                                                | 基础模型 OpenAI 兼容服务地址（与本地模型二选一）                                                             |
| `LLMDB_BASE_LLM_API_MODEL`                                               | 远程基础模型服务使用的模型名，默认 `qwen2.5`                                                              |
| `LLMDB_BASE_LLM_API_KEY`                                                 | 远程基础模型服务的可选 API key                                                                      |
| `LLMDB_BASE_LLM_DEVICE`                                                  | 基础模型设备，默认 `auto`；可显式设为 `cuda:0`                                                           |
| `LLMDB_BASE_LLM_MAX_NEW`                                                 | 基础模型单次最多生成 token 数，默认 `256`                                                              |
| `LLMDB_BASE_LLM_TIMEOUT`                                                 | 远程基础模型请求超时秒数，默认 `60`                                                                     |
| `LLMDB_BASE_LLM_PRELOAD`                                                 | 默认不预加载。设为 `1` 才在启动时加载基础模型                                                                |
| `LLMDB_BOARD_LLM_PRELOAD`                                                | 默认不预加载。设为 `1` 才在启动时加载棋语 LoRA。选中哪个引擎，才加载那一份权重                                             |
| `LLMDB_RECORDS_DIR`                                                      | 对局记录目录。设置 `LLMDB_EXP` 时默认为 `$LLMDB_EXP/records` |
| `LLMDB_ENGINE_THREADS` / `LLMDB_ENGINE_HASH`                        | 皮卡鱼线程与 Hash（MB）                                                                          |
| `LLMDB_ENGINE_DIR`                                                       | 引擎根目录，默认 `engines/`                                                                      |
| `CLOUDFLARED_BIN`                                                             | 公网隧道可执行文件                                                                                |
| `CLOUDFLARE_TUNNEL_TOKEN` / `LLMDB_TUNNEL_TOKEN`                         | Named Tunnel token，固定域名                                                                  |
| `LLMDB_PUBLIC_URL`                                                       | 大厅/分享用的固定公网 URL                                                                          |
| `LLMDB_MAX_CLIENTS`                                                      | WebSocket 同时连接上限；`0` 不限                                                                  |
| `LLMDB_MAX_CLIENTS_PER_ROOM`                                             | 单个房间连接人数上限；`0` 不限                                                                        |
| `LLMDB_MAX_ROOMS`                                                        | 同时保留的房间数上限；`0` 不限                                                                        |
| `LLMDB_UPLOAD_TOKEN`                                                     | 权重上传令牌；设置后 `/api/local-ai` 必须带 `Authorization: Bearer …`。未设置时公网（经 Cloudflare 边缘）上传默认拒绝，仅本机/局域网直连可用 |
| `LLMDB_UPLOAD_ALLOW_PUBLIC`                                              | 设 `1` 才允许公网匿名上传权重（不推荐）                                                               |
| `LLMDB_LOG_LEVEL` / `LLMDB_LOG_FILE`                             | 运行日志级别（默认 INFO）与轮转文件位置（默认 `logs/llmdb.log`）                                     |

例如限制为 100 个同时在线连接、每房间 20 人、最多 50 个房间：

```bash
LLMDB_MAX_CLIENTS=100 LLMDB_MAX_CLIENTS_PER_ROOM=20 LLMDB_MAX_ROOMS=50 bash scripts/run.sh
```

连接上限只限制 WebSocket 对局连接，静态页面和健康检查仍可访问。空房间在最后一个客户端离开后自动清理。
这些变量在服务进程启动时读取；修改后需要下一次正常启动才能生效，不会动态改变已经运行的进程。

> **命名与旧变量兼容**：项目全称 **FunLLM Duel Board**，缩写 **LLMDB**（conda 环境、目录、环境变量均用缩写）。历史前缀 `XIANGQI_*`、`LLMBOARD_*`、`FUNNYBOARD_*`、`FUNNY_LLM_*` 仍被接受，由 `app/env_compat.py` 自动映射到对应的 `LLMDB_*`（新名称优先）。旧引擎 ID（`llmboard`、`board-llm`）和旧数据格式标签 `llmboard-sft-v1` 同样继续可用。

## HTTP / WebSocket

| 路径                               | 说明                                                                                           |
| -------------------------------- | -------------------------------------------------------------------------------------------- |
| `GET /`                          | 大厅页面                                                                                         |
| `GET /health`                    | 健康检查                                                                                         |
| `GET /api/info`、`GET /api/modes` | 项目元数据与玩法目录                                                                                   |
| `GET /api/ais?mode=`             | 当前玩法可选引擎（含本地权重）                                                                              |
| `POST /api/local-ai`             | 上传 `.pt` 到 `engines/local/`                                                                  |
| `WS /ws`                         | `create`（`vs=ai\|human\|aivsai`）/ `join` / `move` / `seat` / `new_game` / `resign` / `level` |
