# 拾帧 · 视频自动抽帧与日常选片

从日常视频中自动挑选单看值得留、放在一起又各有内容的精选照片。包含**桌面端选片工作台**（可对接云服务器在线运行）与 **Android 纯离线人像选片客户端**。

- **线上工作台**：https://mossbell.cn/shizhen/
- **Linux 云服务器后端部署**：[deploy/linux/README.md](deploy/linux/README.md)
- **桌面端验收与设计说明**：[算法调试/HANDOFF.md](算法调试/HANDOFF.md)
- **Android 客户端说明**：[人像/需求与使用.md](人像/需求与使用.md)

## 快速启动（macOS 桌面端）

1. 确保已安装 FFmpeg（`brew install ffmpeg`）。
2. 双击项目根目录的 `启动拾帧.command`，或在 `算法调试/` 目录下运行：

```sh
.venv/bin/python server.py --open
```

3. 工作台默认运行在 `http://127.0.0.1:7866`。

## 线上架构（`mossbell.cn/shizhen/` + 自建 Linux 后端）

- **静态前端**：通过 `.github/workflows/pages.yml` 自动将 `算法调试/static/` 发布到 GitHub Pages，映射为 `https://mossbell.cn/shizhen/`。
- **选片后端**：`算法调试/server.py` 原生支持环境变量配置 CORS 来源白名单（默认允许 `https://mossbell.cn`）、`SHIZHEN_TRUSTED_HOSTS` 与访问口令保护（`SHIZHEN_ACCESS_TOKEN`），可部署在自己的 Linux 云服务器，并在网页中填入后端地址与口令直接在线上传视频选片。

## 目录结构

| 目录 / 文件 | 说明 |
| --- | --- |
| `算法调试/` | 桌面与服务端选片引擎（`picker.py`、`vision.py`、`audio_context.py`、`cloud_review.py`、`server.py`）及前端工作台（`static/`） |
| `deploy/linux/` | Linux 云服务器部署指南、systemd 服务文件与 Nginx HTTPS 反向代理配置 |
| `人像/` | Android 离线人像选片客户端源码与打包脚本（`build-apk.py`） |
| `启动拾帧.command` | macOS 一键启动桌面工作台脚本 |
