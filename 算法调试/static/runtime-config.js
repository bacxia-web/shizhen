'use strict';

// 静态站（https://mossbell.cn/shizhen/）默认连接的云端选片后端地址。
// 当直接访问 https://shizhen.mossbell.cn/ 或本机 http://127.0.0.1:7866/ 时，
// 后端会自动返回 sameOrigin: true 的同源配置，无需跨域。
window.SHIZHEN_CONFIG = {
  apiBase: 'https://shizhen.mossbell.cn',
};
