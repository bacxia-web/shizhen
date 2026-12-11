# 在 Linux 云服务器上部署拾帧选片后端

前端静态页通过 GitHub Pages 托管在 `https://mossbell.cn/shizhen/`。要在线上传视频并实时抽帧，只需在你的 Linux 云服务器上启动拾帧 Python 后端并挂在 HTTPS 反向代理后即可。

## 环境要求

- Ubuntu 22.04 / 24.04 或同类 Linux（建议 2 核 4G 及以上，磁盘预留用于视频与选片归档）
- Python 3.11+、FFmpeg（含 `ffprobe`）、Nginx（已配置 HTTPS）

## 1. 安装依赖与代码

```sh
sudo apt update
sudo apt install -y ffmpeg python3 python3-venv git

sudo useradd -r -m -s /usr/sbin/nologin shizhen || true
sudo git clone https://github.com/bacxia-web/shizhen.git /opt/shizhen
sudo chown -R shizhen:shizhen /opt/shizhen

sudo -u shizhen python3 -m venv /opt/shizhen/算法调试/.venv
sudo -u shizhen /opt/shizhen/算法调试/.venv/bin/pip install --upgrade pip
sudo -u shizhen /opt/shizhen/算法调试/.venv/bin/pip install -r /opt/shizhen/算法调试/requirements.txt
```

> 说明：`requirements.txt` 中的 `mlx-whisper` 仅在 macOS Apple Silicon 安装；Linux 上会自动使用 `faster-whisper` 处理语音线索，画面选片自动走跨平台路径，无需 macOS Swift Vision。

## 2. 配置访问口令与环境变量

创建运行数据目录和环境变量文件（权限仅限 root 与服务读取）：

```sh
sudo install -d -o shizhen -g shizhen -m 0750 /var/lib/shizhen /var/cache/shizhen
sudo install -d -m 0700 /etc/shizhen
sudo tee /etc/shizhen/service.env >/dev/null <<'EOF'
SHIZHEN_HOST=127.0.0.1
SHIZHEN_PORT=7866
# 替换为你自己的强口令（例如用 openssl rand -hex 24 生成）
SHIZHEN_ACCESS_TOKEN=请替换为你的随机访问口令
# 填入实际对外提供 HTTPS 反代的域名，多个用逗号分隔
SHIZHEN_TRUSTED_HOSTS=shizhen-api.mossbell.cn
# 允许调用的前端来源（已默认包含 mossbell.cn）
SHIZHEN_CORS_ORIGINS=https://mossbell.cn,https://www.mossbell.cn,https://bacxia-web.github.io
SHIZHEN_RESULTS_DIR=/var/lib/shizhen/runs
SHIZHEN_CACHE_DIR=/var/cache/shizhen
# 可选：如希望服务端常驻 Qwen4-Max 云端复核 Key，可取消下一行注释
# DASHSCOPE_API_KEY=sk-...
EOF
sudo chmod 600 /etc/shizhen/service.env
```

## 3. 启动 systemd 服务

```sh
sudo install -m 0644 /opt/shizhen/deploy/linux/shizhen.service /etc/systemd/system/shizhen.service
sudo systemctl daemon-reload
sudo systemctl enable --now shizhen.service
sudo systemctl status shizhen.service
```

查看日志：

```sh
sudo journalctl -u shizhen.service -f
```

## 4. 接入 Nginx HTTPS 反向代理

参考同目录下的 [nginx-shizhen.conf](nginx-shizhen.conf)，按你的域名选择独立子域名（如 `https://shizhen-api.mossbell.cn`）或复用现有 API 域名的子路径（如 `https://api.mossbell.cn/shizhen`），完成后执行：

```sh
sudo nginx -t && sudo systemctl reload nginx
```

## 5. 验证服务与鉴权

将下方 `API_BASE` 和 `TOKEN` 替换为你的实际值：

```sh
# 1) 健康检查 + CORS 校验（应返回 200，且 auth_required=true, authenticated=false）
curl -i -H 'Origin: https://mossbell.cn' \
  'https://shizhen-api.mossbell.cn/api/health'

# 2) 不带口令调用业务接口（应返回 401）
curl -i -H 'Origin: https://mossbell.cn' \
  'https://shizhen-api.mossbell.cn/api/samples'

# 3) 带口令调用业务接口（应返回 200 与 JSON）
curl -sS -H 'Origin: https://mossbell.cn' \
  -H 'Authorization: Bearer 你的访问口令' \
  'https://shizhen-api.mossbell.cn/api/samples'
```

## 6. 连接到 `https://mossbell.cn/shizhen/`

有两种方式二选一：

1. **直接在网页填写**：打开 `https://mossbell.cn/shizhen/`，在顶部的「连接选片后端服务」面板填入你的后端 HTTPS 地址和访问口令，点「测试并连接」即可（会保存在当前浏览器本地）。
2. **写入默认后端地址（推荐）**：编辑仓库中的 [算法调试/static/runtime-config.js](../../算法调试/static/runtime-config.js)，将 `apiBase` 设为你的 HTTPS 后端地址（**不要把口令写进公开仓库**），推送到 `main` 后 GitHub Pages 会自动更新。之后打开 `https://mossbell.cn/shizhen/` 只需输入一次口令即可使用。
