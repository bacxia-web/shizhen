'use strict';

// 线上静态站（https://mossbell.cn/shizhen/）的默认后端地址配置。
// 当你的 Linux 云服务器反代就绪后，将 apiBase 填为后端 HTTPS 根地址（末尾不带斜杠），
// 例如：'https://shizhen-api.mossbell.cn' 或 'https://api.mossbell.cn/shizhen'。
// 本机直接运行 server.py（http://127.0.0.1:7866）时保持空字符串即可使用同源本机服务。
window.SHIZHEN_CONFIG = {
  apiBase: '',
};
