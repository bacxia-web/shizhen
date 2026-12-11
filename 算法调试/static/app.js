'use strict';

const $ = id => document.getElementById(id);
const STORAGE_API_BASE = 'shizhen.apiBase';
const STORAGE_TOKEN = 'shizhen.accessToken';
const isLocalHost = ['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname);
const sameOriginBackend = isLocalHost || !!window.SHIZHEN_CONFIG?.sameOrigin;
const backend = {apiBase: '', token: '', state: sameOriginBackend ? 'connected' : 'unconfigured', authRequired: false, panelOpen: false};
const defaults = {coarse_step: 4, dense_step: 0.5, fine_step: 0.1, expression_weight: 0.55, diversity: 0.6, audio_weight: 0.45, deep_review: false, cloud_review: false};
const paramNames = {coarse_step: '全片粗采', dense_step: '片段加密', fine_step: '邻帧精挑', expression_weight: '人物表情权重', diversity: '画面多样性', audio_weight: '声音线索', deep_review: '本机大模型复核', cloud_review: '云端复核'};
const state = {samples: [], source: null, localURL: null, current: null, previous: null, busy: false, compare: false,
  lightFrames: [], lightIndex: 0, lightContext: {}, libraryError: false};
let retryAction = null;

function normalizeApiBase(raw) {
  const text = String(raw || '').trim().replace(/\/+$/, '');
  if (!text) return '';
  try {
    const parsed = new URL(text);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return '';
    return parsed.origin + parsed.pathname.replace(/\/+$/, '');
  } catch { return ''; }
}
function initBackendConfig() {
  const queryApi = new URLSearchParams(location.search).get('api');
  const fromQuery = normalizeApiBase(queryApi);
  const fromConfig = normalizeApiBase(window.SHIZHEN_CONFIG?.apiBase);
  let savedBase = '', savedToken = '';
  try {
    savedBase = normalizeApiBase(localStorage.getItem(STORAGE_API_BASE));
    savedToken = (localStorage.getItem(STORAGE_TOKEN) || '').trim();
  } catch { /* Storage may be restricted in private mode. */ }
  if (fromQuery) {
    backend.apiBase = fromQuery;
    try { localStorage.setItem(STORAGE_API_BASE, fromQuery); } catch { /* ignore */ }
  } else if (sameOriginBackend) {
    backend.apiBase = '';
  } else {
    backend.apiBase = savedBase || fromConfig || '';
  }
  backend.token = savedToken;
  if (!sameOriginBackend && !backend.apiBase) {
    backend.state = 'unconfigured';
    backend.panelOpen = true;
  }
}
function hasBackendTarget() {
  return sameOriginBackend || !!backend.apiBase;
}
function apiUrl(path) {
  if (!path) return '';
  if (/^(?:https?:|blob:|data:)/i.test(path)) return path;
  return (backend.apiBase || '') + path;
}
function mediaUrl(path) {
  const resolved = apiUrl(path);
  if (!resolved || /^(?:blob:|data:)/i.test(resolved) || !backend.token) return resolved;
  try {
    const parsed = new URL(resolved, document.baseURI);
    if (!parsed.searchParams.has('token')) parsed.searchParams.set('token', backend.token);
    return parsed.href;
  } catch { return resolved; }
}
function authHeaders(extra = {}) {
  return backend.token ? {...extra, Authorization: 'Bearer ' + backend.token} : {...extra};
}
function openBackendPanel(focusToken = false) {
  backend.panelOpen = true;
  renderBackendPanel();
  const target = $(focusToken ? 'backend-token' : 'backend-url');
  if (target) target.focus({preventScroll: false});
}
function renderBackendPanel() {
  const toggle = $('backend-toggle'), panel = $('backend-panel');
  const showControls = !sameOriginBackend || !!backend.apiBase || backend.authRequired || backend.panelOpen;
  toggle.hidden = !showControls;
  toggle.classList.toggle('connected', backend.state === 'connected' && (!isLocalHost || !!backend.apiBase || backend.authRequired));
  toggle.classList.toggle('needs-auth', backend.state === 'auth_required' || backend.state === 'error');
  const labels = {
    connected: backend.apiBase ? '已连云端后端' : backend.authRequired ? '已通过口令验证' : '已连接后端',
    auth_required: '输入访问口令',
    error: '后端连接异常',
    unconfigured: '连接选片后端'
  };
  toggle.textContent = labels[backend.state] || '连接选片后端';
  panel.hidden = !backend.panelOpen;
  const collapse = $('backend-collapse');
  collapse.hidden = !sameOriginBackend && backend.state !== 'connected';
  const hideUrl = sameOriginBackend && !backend.apiBase;
  $('backend-url-field').hidden = hideUrl;
  $('backend-title').textContent = hideUrl ? '输入拾帧访问口令' : '连接选片后端服务';
  $('backend-save').textContent = hideUrl ? '验证并进入' : '测试并连接';
  const urlInput = $('backend-url');
  urlInput.required = !sameOriginBackend;
  if (!urlInput.matches(':focus') && urlInput.value !== backend.apiBase) urlInput.value = backend.apiBase;
  const tokenInput = $('backend-token');
  if (!tokenInput.matches(':focus') && tokenInput.value !== backend.token) tokenInput.value = backend.token;
  $('backend-clear').hidden = !backend.apiBase && !backend.token;
  if (hideUrl && backend.state === 'connected') {
    $('backend-summary').textContent = '访问口令已验证并保存在当前浏览器，随时可更换或清除。';
  } else if (backend.state === 'connected' && backend.apiBase) {
    $('backend-summary').textContent = '当前已连接到 ' + backend.apiBase + '。可以随时更换后端地址或更新访问口令。';
  } else if (backend.state === 'auth_required') {
    $('backend-summary').textContent = '当前选片服务已启用访问口令保护，输入一次后会在本浏览器记住。';
  } else if (isLocalHost) {
    $('backend-summary').textContent = '本机服务默认无需填写地址；如需测试远程后端或填写口令，可在此配置。';
  } else {
    $('backend-summary').textContent = '填入你的云服务器 HTTPS 后端地址和访问口令，即可在线上传视频选片。';
  }
}
async function verifyBackendConnection(candidateBase, candidateToken, {save = false, quiet = false} = {}) {
  const feedbackNode = $('backend-feedback');
  const setNote = (text, failed = false) => {
    if (quiet) return;
    feedbackNode.textContent = text;
    feedbackNode.hidden = !text;
    feedbackNode.classList.toggle('failed', failed);
  };
  if (!sameOriginBackend && !candidateBase) {
    backend.state = 'unconfigured';
    backend.panelOpen = true;
    setNote('请填写以 https:// 开头的后端地址。', true);
    renderBackendPanel();
    return false;
  }
  if (!quiet) setNote('正在连接选片后端并验证口令…', false);
  const headers = candidateToken ? {Authorization: 'Bearer ' + candidateToken} : {};
  let response;
  try {
    response = await fetch((candidateBase || '') + '/api/health', {headers});
  } catch {
    backend.state = 'error';
    backend.panelOpen = true;
    setNote('无法连接到后端地址，请检查 HTTPS 证书、服务状态或 CORS 配置。', true);
    renderBackendPanel();
    return false;
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok || data.app !== 'shizhen-local-picker') {
    backend.state = 'error';
    backend.panelOpen = true;
    setNote('目标地址不是有效的拾帧后端服务（HTTP ' + response.status + '）。', true);
    renderBackendPanel();
    return false;
  }
  backend.authRequired = !!data.auth_required;
  if (data.auth_required && !data.authenticated) {
    if (save) {
      backend.apiBase = candidateBase;
      try { if (candidateBase) localStorage.setItem(STORAGE_API_BASE, candidateBase); } catch { /* ignore */ }
    }
    backend.state = 'auth_required';
    backend.panelOpen = true;
    setNote(candidateToken ? '已连上后端，但访问口令不正确，请重新输入。' : '已连上后端，请输入服务端配置的访问口令。', true);
    renderBackendPanel();
    return false;
  }
  if (save) {
    backend.apiBase = candidateBase;
    backend.token = candidateToken;
    try {
      if (candidateBase) localStorage.setItem(STORAGE_API_BASE, candidateBase);
      else localStorage.removeItem(STORAGE_API_BASE);
      if (candidateToken) localStorage.setItem(STORAGE_TOKEN, candidateToken);
      else localStorage.removeItem(STORAGE_TOKEN);
    } catch { /* ignore */ }
  }
  backend.state = 'connected';
  backend.panelOpen = false;
  setNote('连接成功，已就绪。', false);
  renderBackendPanel();
  return true;
}

function elem(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}
function timecode(seconds, detail = false) {
  const value = Math.max(0, Number(seconds) || 0);
  const hundredths = Math.floor(value * 100 + 0.00001);
  const whole = Math.floor(hundredths / 100);
  const clock = [Math.floor(whole / 60), whole % 60].map(n => String(n).padStart(2, '0')).join(':');
  return detail ? clock + '.' + String(hundredths % 100).padStart(2, '0') : clock;
}
function exactTime(time) {
  const ms = Math.max(0, Math.round(Number(time) * 1000));
  return timecode(ms / 1000) + '.' + String(ms % 1000).padStart(3, '0');
}
function displayName(name) {
  return String(name || '本地视频').replace(/\.[a-z\d]{2,5}$/i, '').replace(/^(?:BV[a-z\d]+|[\w-]{11})_/i, '').replaceAll('_', ' ');
}
function categoryName(category) { return String(category || '样片').replace(/^\d+[_\.\s-]+/, ''); }
function frameDimensions(item) { return item.width && item.height ? item.width + ' × ' + item.height : ''; }
function readParams() {
  return Object.fromEntries(Object.keys(defaults).map(key => [key, $(key).type === 'checkbox' ? $(key).checked : Number($(key).value)]));
}
function renderWeights() {
  document.querySelectorAll('.weight input').forEach(input => {
    const percent = Math.round(input.value * 100) + '%';
    document.querySelector('output[for="' + input.id + '"]').textContent = percent;
    input.style.setProperty('--fill', percent);
  });
}
function paramValue(key, value) {
  if (typeof value === 'boolean') return value ? '开启' : '关闭';
  return key.endsWith('_step') ? value + ' 秒' : Math.round(value * 100) + '%';
}
async function api(url, body, method = 'POST') {
  if (!hasBackendTarget()) {
    openBackendPanel(false);
    throw new Error('请先在上方填写选片后端地址并连接。');
  }
  const baseHeaders = body === undefined ? {} : {'Content-Type': 'application/json'};
  const options = body === undefined ? {headers: authHeaders()}
    : {method, headers: authHeaders(baseHeaders), body: JSON.stringify(body)};
  let response;
  try { response = await fetch(apiUrl(url), options); }
  catch { throw new Error(backend.apiBase ? '无法连接选片后端服务，请检查地址和网络。' : '无法连接本机选片服务。'); }
  const data = await response.json().catch(() => ({}));
  if (response.status === 401) {
    backend.authRequired = true;
    backend.state = 'auth_required';
    openBackendPanel(true);
    const error = new Error(data.error || '访问口令无效或未填写，请在上方输入口令。');
    error.status = 401;
    throw error;
  }
  if (!response.ok) {
    const error = new Error(data.error || '选片服务返回错误（' + response.status + '）。');
    error.status = response.status;
    throw error;
  }
  return data;
}

let cloudConfig = {configured: false, source: 'none'};
let cloudPending = false;
function updateCloudControls() {
  const typing = !!$('cloud-key').value.trim();
  $('cloud-key').disabled = cloudPending;
  $('cloud-save').disabled = cloudPending || !typing;
  $('cloud-test').disabled = cloudPending || typing || !cloudConfig.configured;
  $('cloud-clear').hidden = cloudConfig.source !== 'session';
  $('cloud-clear').disabled = cloudPending;
  $('cloud_review').disabled = state.busy || cloudPending || !cloudConfig.configured || typing;
  if (!cloudConfig.configured || typing) $('cloud_review').checked = false;
}
function showCloudConfig(config) {
  cloudConfig = config;
  const labels = {
    session: '已保存到本次服务，重启拾帧后需重新填写。',
    environment: '正在使用本机环境变量提供的 Key。',
    none: '尚未配置。填写后点「保存 Key」，有效期为本次服务。'
  };
  $('cloud-config-status').textContent = labels[config.source] || labels.none;
}
async function cloudOperation(kind) {
  if (cloudPending) return;
  cloudPending = true;
  const feedback = $('cloud-feedback');
  feedback.textContent = kind === 'test' ? '正在用测试图验证 Qwen4-Max…' : '';
  feedback.hidden = !feedback.textContent;
  feedback.classList.remove('failed');
  updateCloudControls();
  try {
    const route = '/api/cloud-review/config';
    if (kind === 'test') {
      await api('/api/cloud-review/test', {});
      feedback.textContent = '测试通过，Qwen4-Max 已返回测试图结果。';
    } else {
      const config = kind === 'save' ? await api(route, {api_key: $('cloud-key').value.trim()})
        : kind === 'clear' ? await api(route, {}, 'DELETE') : await api(route);
      showCloudConfig(config);
      if (kind !== 'load') $('cloud-key').value = '';
      if (kind === 'save') feedback.textContent = '已保存。可以测试连接，再勾选本次复核。';
      if (kind === 'clear') {
        $('cloud_review').checked = false;
        feedback.textContent = '已清除本次填写的 Key。';
      }
    }
  } catch (error) {
    feedback.textContent = error.message;
    feedback.classList.add('failed');
    if (kind === 'load') $('cloud-config-status').textContent = '暂时无法读取配置。';
  } finally {
    cloudPending = false;
    feedback.hidden = !feedback.textContent;
    updateCloudControls();
  }
}
$('cloud-key').addEventListener('input', () => { $('cloud-feedback').hidden = true; updateCloudControls(); });
$('cloud-key-form').addEventListener('submit', event => { event.preventDefault(); cloudOperation('save'); });
$('cloud-test').addEventListener('click', () => cloudOperation('test'));
$('cloud-clear').addEventListener('click', () => cloudOperation('clear'));
window.addEventListener('pagehide', () => { $('cloud-key').value = ''; $('cloud_review').checked = false; });
function feedback(percent, message, indeterminate = false) {
  $('feedback').hidden = false;
  $('progress-stage').textContent = message;
  const value = Math.min(100, Math.max(0, Math.round(Number(percent) || 0)));
  $('progress-value').textContent = indeterminate ? '' : value + '%';
  if (indeterminate) $('progress-bar').removeAttribute('value');
  else $('progress-bar').value = value;
}
function showError(message, action) {
  $('error-message').textContent = message;
  $('error-box').hidden = false;
  $('retry').hidden = !action;
  retryAction = action;
}
let stepQueue = Promise.resolve();
const player = {key: '', url: '', generation: 0, serial: 0, navigation: 0, duration: 0, time: 0, native: false,
  touched: false, mode: 'cover', timer: null, abort: null, stillURL: null, sample: null, source: null};

function playerNote(message = '') {
  $('player-status').textContent = message;
  $('player-status').hidden = !message;
}
function playerClock() {
  const range = $('playhead');
  range.max = String(player.duration || 1);
  range.value = String(player.time);
  range.style.setProperty('--fill', (player.duration ? player.time / player.duration * 100 : 0) + '%');
  range.setAttribute('aria-valuetext', timecode(player.time, true));
  const milliseconds = Math.max(0, Math.round(player.time * 1000));
  $('current-time').textContent = timecode(milliseconds / 1000) + '.' + String(milliseconds % 1000).padStart(3, '0');
  $('total-time').textContent = timecode(player.duration);
  range.disabled = !player.duration;
  $('step-back').disabled = !player.duration || player.time <= 0;
  $('step-forward').disabled = !player.duration;
  $('save-frame').disabled = !player.duration;
  $('play-pause').disabled = !player.native;
  const playing = !$('hero-video').paused;
  $('play-pause').querySelector('use').setAttribute('href', playing ? '#i-pause' : '#i-play');
  $('play-pause').setAttribute('aria-label', playing ? '暂停原片' : '播放原片');
  $('play-pause').title = playing ? '暂停原片' : '播放原片';
}
function playerView(mode) {
  player.mode = mode;
  $('hero-poster').hidden = mode !== 'cover' || !player.sample?.preview;
  $('hero-video').hidden = mode !== 'native';
  $('exact-frame').hidden = mode !== 'still';
  $('photo-caption').hidden = mode !== 'cover' || !player.sample;
  document.querySelector('.focus-corners').hidden = mode !== 'cover';
}
function stopFrameRequest() {
  player.serial++;
  clearTimeout(player.timer); player.timer = null;
  player.abort?.abort(); player.abort = null;
}
function setCover(sample) {
  const source = state.source, local = source?.kind === 'local';
  const archived = source?.kind === 'archive';
  const key = archived ? 'archive-' + source.id : local ? state.localURL : sample?.id;
  $('cover-type').textContent = source ? '当前样片' : '项目样片';
  if (key && key === player.key) { player.source = source; return; }
  stopFrameRequest(); player.generation++;
  const video = $('hero-video');
  video.pause();
  if (player.stillURL) URL.revokeObjectURL(player.stillURL);
  const rawUrl = archived ? source.video : local ? state.localURL : sample && (sample.video || '/api/samples/' + encodeURIComponent(sample.id) + '/video');
  const url = local ? rawUrl : mediaUrl(rawUrl);
  Object.assign(player, {key, url: url ? new URL(url, document.baseURI).href : '', sample, source,
    time: Number(sample?.preview_time) || 0, duration: archived && !source.available ? 0 : Number(source?.duration || sample?.duration) || 0,
    native: false, touched: false, stillURL: null});
  playerNote();
  $('exact-frame').removeAttribute('src');
  if (sample?.preview) {
    $('hero-poster').src = mediaUrl(sample.preview);
    $('cover-name').textContent = displayName(sample.name);
    $('cover-time').textContent = frameDimensions(sample);
  }
  playerView((local || (archived && source.available)) ? 'native' : 'cover');
  if (archived && !source.available) playerNote('这条记录的原片当前不可用，仍可打开已保存的照片。');
  if (local) playerNote('正在载入原片预览…');
  video.preload = local ? 'auto' : 'metadata';
  if (url) video.src = url; else video.removeAttribute('src');
  video.load(); playerClock();
}
function seekNative(time) {
  if (!player.native) return;
  const video = $('hero-video');
  try { video.currentTime = Math.max(0, Math.min(time, video.duration)); } catch { /* Metadata may be changing. */ }
}
async function frameEndpoint() {
  const source = player.source;
  if (source?.kind === 'archive' && source.frame) return source.frame;
  if (source?.kind === 'local') {
    if (!source.id) await registerSource(source);
    return '/api/sources/' + encodeURIComponent(source.id) + '/frame';
  }
  if (player.sample) return '/api/samples/' + encodeURIComponent(player.sample.id) + '/frame';
  throw new Error('请先选择视频。');
}
async function fetchStill(time, step, generation, signal) {
  const source = player.source;
  const hadId = source?.id;
  const get = async () => {
    const endpoint = await frameEndpoint();
    if (player.generation !== generation || signal.aborted) throw new DOMException('已切换画面', 'AbortError');
    return fetch(apiUrl(endpoint) + '?' + new URLSearchParams({t: String(time), step: String(step)}), {signal, headers: authHeaders()});
  };
  let response = await get();
  if (response.status === 404 && source?.kind === 'local' && hadId && player.generation === generation) {
    if (source.id === hadId) delete source.id;
    response = await get();
  }
  if (!response.ok) throw new Error('当前帧暂时无法读取，请再拖动时间线重试。');
  return response;
}
async function exactFrame(time, step = 0) {
  if (!player.key) return;
  stopFrameRequest();
  const generation = player.generation, serial = player.serial, navigation = player.navigation;
  const controller = new AbortController();
  player.abort = controller;
  try {
    const response = await fetchStill(time, step, generation, controller.signal);
    const blob = await response.blob();
    if (generation !== player.generation || serial !== player.serial || navigation !== player.navigation) return;
    const actual = response.headers.get('X-Frame-Time');
    const duration = Number(response.headers.get('X-Video-Duration'));
    if (duration > 0) player.duration = duration;
    player.time = actual !== null && Number.isFinite(Number(actual)) ? Number(actual) : time;
    if (player.stillURL) URL.revokeObjectURL(player.stillURL);
    player.stillURL = URL.createObjectURL(blob);
    $('exact-frame').src = player.stillURL;
    seekNative(player.time);
    playerView('still'); playerClock();
    playerNote(player.native ? '' : '当前格式支持拖动和逐帧查看。');
  } catch (e) {
    if (e.name !== 'AbortError' && generation === player.generation && serial === player.serial)
      playerNote(e.message || '无法读取当前帧。');
  } finally { if (controller === player.abort) player.abort = null; }
}
function scrub(time, final = false) {
  if (!player.key) return;
  const video = $('hero-video');
  video.pause(); player.touched = true; player.navigation++;
  player.time = Math.max(0, Math.min(player.duration, time));
  if (player.native) { seekNative(player.time); playerView('native'); }
  playerClock();
  if (final) { exactFrame(player.time); return; }
  if (!player.native && !player.timer) {
    player.timer = setTimeout(() => { player.timer = null; exactFrame(Number($('playhead').value)); }, 120);
  } else if (player.native) stopFrameRequest();
}
function stepFrame(direction) {
  $('hero-video').pause(); player.touched = true;
  const generation = player.generation, navigation = player.navigation;
  stepQueue = stepQueue.then(() => {
    if (generation === player.generation && navigation === player.navigation) return exactFrame(player.time, direction);
  });
}
async function togglePlayback() {
  const video = $('hero-video');
  if (!player.native) return;
  player.touched = true; player.navigation++; stopFrameRequest();
  if (!video.paused) { video.pause(); return; }
  if (video.ended || player.time >= player.duration) player.time = 0;
  const generation = player.generation;
  seekNative(player.time);
  playerView('native');
  try { await video.play(); if (generation === player.generation) playerNote(); }
  catch { if (generation === player.generation) playerNote('无法播放原片，可以拖动时间线或逐帧查看。'); }
  playerClock();
}
async function saveCurrentFrame() {
  const generation = player.generation, time = player.time;
  try {
    const endpoint = await frameEndpoint();
    if (generation !== player.generation) return;
    const link = elem('a');
    link.href = mediaUrl(endpoint + '?' + new URLSearchParams({t: String(time), step: '0', download: '1'}));
    link.download = '拾帧-' + time.toFixed(3) + 's.jpg';
    document.body.append(link); link.click(); link.remove();
  } catch (e) { if (generation === player.generation) playerNote(e.message); }
}
function nativeCurrent() {
  return !!player.url && $('hero-video').currentSrc === player.url;
}
const video = $('hero-video');
video.addEventListener('loadedmetadata', () => {
  if (!nativeCurrent()) return;
  player.native = true;
  if (Number.isFinite(video.duration)) player.duration = video.duration;
  if (player.source?.kind === 'local' && !player.source.id)
    Object.assign(player.source, {width: video.videoWidth, height: video.videoHeight, duration: player.duration});
  seekNative(player.time);
  if (!player.sample || (player.sample.preview_time == null && !player.touched)) playerView('native');
  playerNote();
  playerClock(); renderControls();
});
video.addEventListener('timeupdate', () => {
  if (nativeCurrent() && !video.paused && player.mode === 'native') {
    player.time = video.currentTime; playerClock();
  }
});
video.addEventListener('pause', () => { if (nativeCurrent()) playerClock(); });
video.addEventListener('play', () => { if (nativeCurrent()) playerClock(); });
video.addEventListener('ended', () => {
  if (nativeCurrent()) { player.time = Math.min(video.currentTime, player.duration); playerClock(); }
});
video.addEventListener('error', () => {
  if (!player.key || !nativeCurrent()) return;
  player.native = false; playerClock(); playerNote('正在准备逐帧预览…');
  if (player.source?.kind === 'local' || (player.touched && player.mode !== 'still')) exactFrame(player.time);
  else playerNote('当前格式支持拖动和逐帧查看。');
});
$('playhead').addEventListener('input', e => scrub(Number(e.target.value)));
$('playhead').addEventListener('change', e => scrub(Number(e.target.value), true));
$('playhead').addEventListener('keydown', e => {
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); stepFrame(e.key === 'ArrowLeft' ? -1 : 1); }
});
$('play-pause').addEventListener('click', togglePlayback);
$('step-back').addEventListener('click', () => stepFrame(-1));
$('step-forward').addEventListener('click', () => stepFrame(1));
$('save-frame').addEventListener('click', saveCurrentFrame);
$('locate-frame').addEventListener('click', () => {
  const frame = state.lightFrames[state.lightIndex];
  if (!frame) return;
  $('lightbox').close(); $('preview-pane').scrollIntoView({block:'center'});
  scrub(frame.time, true); $('playhead').focus({preventScroll:true});
});
function renderControls() {
  const source = state.source;
  const unavailable = source?.kind === 'archive' && !source.available;
  const label = unavailable ? '选择本地视频' : state.busy ? '处理中…' : !source ? '选择本地视频' : state.current ? '重新选片' : '开始选片';
  $('main-action').querySelector('span').textContent = label;
  $('main-action').querySelector('use').setAttribute('href', source ? '#i-aperture' : '#i-folder');
  $('alternate-action').hidden = !source && !state.samples.length;
  $('alternate-action').textContent = source ? '更换视频' : '试用这段样片';
  $('main-action').disabled = $('alternate-action').disabled = state.busy;
  $('param-fields').disabled = $('reset').disabled = state.busy;
  updateCloudControls();
  $('rerun').hidden = !state.current || unavailable;
  $('rerun').disabled = state.busy;
  document.querySelectorAll('.sample').forEach(button => { button.disabled = state.busy; });
  $('hero-hint').textContent = source ? [source.name, frameDimensions(source), source.duration ? timecode(source.duration) : ''].filter(Boolean).join(' · ') : '也可以将视频拖到这里';
}
function choose(source) {
  if (state.busy) return;
  if (state.localURL) URL.revokeObjectURL(state.localURL);
  state.localURL = source.kind === 'local' ? URL.createObjectURL(source.file) : null;
  state.source = source;
  state.current = state.previous = null;
  state.compare = false;
  $('results').hidden = $('live-preview').hidden = true;
  $('sample-section').hidden = false;
  $('error-box').hidden = $('feedback').hidden = true;
  resetArchive();
  const url = new URL(location.href);
  ['run', 'action', 'stage', 'page'].forEach(key => url.searchParams.delete(key));
  history.replaceState(null, '', url);
  setCover(source.sample);
  renderControls();
}
function chooseFile(file) {
  if (!file || state.busy) return;
  choose({kind: 'local', file, name: file.name});
  run();
}
function chooseSample(sample) {
  if (state.busy) return;
  if ($('library').open) $('library').close();
  if (state.source?.sample?.id !== sample.id) choose({kind: 'sample', sample, name: sample.name, width: sample.width, height: sample.height, duration: sample.duration});
  run();
}
function sampleCard(sample) {
  const button = elem('button', 'sample');
  button.type = 'button'; button.disabled = state.busy;
  button.setAttribute('aria-label', '用当前参数分析样片：' + displayName(sample.name));
  const wrap = elem('div', 'sample-pic');
  if (sample.preview) {
    const img = elem('img');
    img.alt = ''; img.loading = 'lazy'; img.src = mediaUrl(sample.preview);
    if (sample.height > sample.width) img.classList.add('vertical-cover');
    img.addEventListener('error', () => { img.hidden = true; }, {once: true});
    wrap.append(img);
  }
  wrap.append(elem('span', 'badge-time', timecode(sample.duration)));
  button.append(wrap, elem('span', 'sample-title', displayName(sample.name)), elem('span', 'sample-category', categoryName(sample.category)));
  button.addEventListener('click', () => chooseSample(sample));
  return button;
}
function library(category = '') {
  const cats = [...new Set(state.samples.map(item => categoryName(item.category)))];
  const items = category ? state.samples.filter(item => categoryName(item.category) === category) : state.samples;
  $('library-count').textContent = '共 ' + state.samples.length + ' 段视频';
  $('category-filters').replaceChildren();
  for (const option of ['', ...cats]) {
    const button = elem('button', '', option || '全部');
    button.type = 'button'; button.setAttribute('aria-pressed', String(option === category));
    button.addEventListener('click', () => library(option));
    $('category-filters').append(button);
  }
  $('library-grid').replaceChildren(...items.map(sampleCard));
  if (!items.length) $('library-grid').append(elem('p', 'muted', state.libraryError ? '样片库暂时无法读取。' : '还没有可用样片。'));
}
async function loadSamples() {
  try {
    const data = await api('/api/samples');
    state.samples = data.samples || []; state.libraryError = false;
    const summary = state.samples.length > 3 ? state.samples.slice(1, 4) : state.samples.slice(0, 3);
    $('sample-grid').replaceChildren(...summary.map(sampleCard));
    if (!summary.length) $('sample-grid').append(elem('p', 'muted', '还没有项目样片，可以从本地选择视频。'));
    if (!state.source) setCover(state.samples[0]);
    renderControls();
  } catch {
    state.libraryError = true;
    const message = elem('p', 'muted', '暂时无法读取样片。 ');
    const retry = elem('button', 'subtle-button', '重新读取');
    retry.addEventListener('click', loadSamples); message.append(retry);
    $('sample-grid').replaceChildren(message);
  }
}
function upload(file, report) {
  if (!hasBackendTarget()) {
    openBackendPanel(false);
    return Promise.reject(new Error('请先在上方填写选片后端地址并连接。'));
  }
  return new Promise((resolve, reject) => {
    const req = new XMLHttpRequest();
    req.open('POST', apiUrl('/api/sources?filename=' + encodeURIComponent(file.name)));
    req.setRequestHeader('Content-Type', 'application/octet-stream');
    if (backend.token) req.setRequestHeader('Authorization', 'Bearer ' + backend.token);
    req.responseType = 'json';
    req.upload.onprogress = e => { if (e.lengthComputable) report(100 * e.loaded / e.total, '正在导入本地视频'); };
    req.upload.onload = () => report(0, '正在读取视频信息', true);
    req.onload = () => {
      if (req.status >= 200 && req.status < 300 && req.response?.id) resolve(req.response);
      else if (req.status === 401) {
        backend.authRequired = true; backend.state = 'auth_required'; openBackendPanel(true);
        reject(new Error(req.response?.error || '访问口令无效或未填写，请在上方输入口令。'));
      } else reject(new Error(req.response?.error || '导入失败（' + req.status + '）。'));
    };
    req.onerror = () => reject(new Error('上传中断，请检查选片后端服务后重试。'));
    req.send(file);
  });
}
async function registerSource(source) {
  if (source.registration) return source.registration;
  const report = (p, message, pending = false) => {
    if (state.source !== source) return;
    if (state.busy) feedback(p, message, pending);
    else playerNote(message + (pending ? '' : ' ' + Math.round(p) + '%'));
  };
  source.registration = (async () => {
    const info = source.kind === 'local' ? await upload(source.file, report) : await api('/api/sources', {sample_id: source.sample.id});
    Object.assign(source, info);
    if (player.source === source && info.duration > 0) { player.duration = info.duration; playerClock(); renderControls(); }
  })();
  try { await source.registration; } finally { delete source.registration; }
}
async function run() {
  if (!state.source || state.busy) return;
  const source = state.source;
  const params = readParams();
  $('cloud_review').checked = false;
  state.busy = true;
  resetArchive();
  $('live-preview').hidden = false;
  $('results').hidden = $('sample-section').hidden = true;
  $('error-box').hidden = true;
  feedback(0, source.id ? '正在创建选片任务' : '正在导入视频', true);
  renderControls();
  let jobId = null;
  try {
    const existingId = source.id;
    if (!existingId) await registerSource(source);
    const start = () => api('/api/jobs', {source_id: source.id, params});
    let job;
    try { job = await start(); }
    catch (e) {
      if (!existingId || source.kind === 'archive' || e.status !== 404) throw e;
      delete source.id;
      feedback(0, '正在重新导入上轮视频', true);
      await registerSource(source);
      job = await start();
    }
    jobId = job.id;
    startArchive(jobId);
    await watch(jobId, params);
  } catch (e) {
    finishError(e, jobId, params);
  }
}
function finishError(error, jobId, params) {
  state.busy = false;
  $('feedback').hidden = true;
  if (!jobId) {
    $('results').hidden = !state.current;
    $('live-preview').hidden = true;
    $('sample-section').hidden = !!state.current;
  }
  const canResume = jobId && !error.finished && error.status !== 404;
  const canRerun = state.source && (state.source.kind !== 'archive' || state.source.available);
  showError(error.message || '本轮选片失败。', canResume ? () => resume(jobId, params) : canRerun ? run : null);
  renderControls();
}
async function resume(jobId, params) {
  if (state.busy) return;
  state.busy = true; $('error-box').hidden = true;
  renderControls(); feedback(0, '正在读取选片进度', true);
  try { await watch(jobId, params); } catch (e) { finishError(e, jobId, params); }
}
async function watch(jobId, params, firstJob = null) {
  for (;;) {
    const job = firstJob || await api('/api/jobs/' + encodeURIComponent(jobId));
    firstJob = null;
    updateArchive(job);
    if (job.state === 'error' || job.state === 'interrupted') {
      const e = new Error(job.error || '本轮分析已中断，已保存的阶段照片仍可查看。');
      e.finished = true; throw e;
    }
    if (job.state === 'done') {
      if (!job.result) throw new Error('本轮结果暂时无法读取。');
      state.previous = state.current;
      state.current = {id: jobId, result: job.result, params: job.params || params, legacy: job.legacy};
      state.compare = false; state.busy = false;
      $('error-box').hidden = $('feedback').hidden = $('sample-section').hidden = true;
      $('results').hidden = false;
      $('result-title').textContent = job.legacy ? '已保存的精选画面' : '全片精选';
      $('analysis-info').open = false;
      renderResult(); renderControls();
      if (!state.previous) findPrevious(job);
      return;
    }
    feedback(job.percent, job.stage || '等待开始选片', job.state === 'queued');
    await new Promise(resolve => setTimeout(resolve, 320));
  }
}
function frameCard(frames, index, context = {}) {
  const item = frames[index], button = elem('button', 'frame');
  button.type = 'button';
  button.setAttribute('aria-label', [context.badge, context.preview ? '查看分析预览' : '查看原图', exactTime(item.time)].filter(Boolean).join('，'));
  const picture = elem('span', 'frame-pic'), img = elem('img');
  img.src = mediaUrl(item.thumbnail || item.url); img.loading = 'lazy'; img.alt = '';
  picture.append(img);
  if (context.badge) picture.append(elem('span', 'frame-stage-badge', context.badge));
  const meta = elem('span', 'frame-meta');
  meta.append(elem('strong', '', exactTime(item.time)));
  if (Number.isFinite(item.score) && !context.preview) {
    const score = elem('small', 'frame-score', Math.round(item.score) + ' 分');
    score.title = '照片综合评分'; meta.append(score);
  }
  const notes = [context.preview ? item.status : '', ...(item.reasons || []).slice(0, 2)].filter(Boolean);
  button.append(picture, meta, elem('span', 'frame-caption', notes.join(' · ')));
  button.addEventListener('click', () => openFrame(frames, index, context));
  return button;
}
function renderFrames(id, frames, legacy = false) {
  $(id).replaceChildren(...frames.map((f, i) => {
    const wrapper = elem('div');
    const badge = legacy ? '' : i === 0 ? '全片首选' : '备选 ' + i;
    wrapper.append(frameCard(frames, i, {badge, label: '原尺寸照片'}));
    if (id === 'current-gallery' && f.action_id) {
      const link = elem('a', 'action-link', '查看这个片段的取舍');
      link.href = archiveLink({action: f.action_id}, 'actions');
      link.addEventListener('click', e => { if (!e.metaKey && !e.ctrlKey) { e.preventDefault(); selectAction(f.action_id, true); } });
      wrapper.append(link);
    }
    return wrapper;
  }));
}
function renderResult() {
  const {result, params} = state.current;
  const frames = result.frames || [];
  const modeText = ({deep: 'Qwen 已复核', fallback: '已使用快速结果', fast: '快速选片'})[result.review?.mode] || '快速选片';
  $('result-meta').textContent = [frames.length + ' 张照片', modeText, Number.isFinite(result.elapsed) ? '本轮用时 ' + result.elapsed.toFixed(1) + ' 秒' : ''].filter(Boolean).join(' · ');
  $('result-note').textContent = result.note || (!frames.length ? '本段视频没有可导出的画面。' : '');
  $('result-note').hidden = !$('result-note').textContent;
  $('download-all').hidden = !result.zip || !frames.length;
  if (result.zip) $('download-all').href = mediaUrl(result.zip);
  $('compare').hidden = !state.previous;
  $('compare').setAttribute('aria-pressed', String(state.compare));
  $('compare').lastChild.textContent = state.compare ? '收起对照' : '对照上轮';
  $('comparison').hidden = !state.compare; $('current-gallery').hidden = state.compare;
  if (state.compare && state.previous) {
    const prior = state.previous;
    const changes = Object.keys(defaults).filter(k => (prior.params[k] ?? defaults[k]) !== (params[k] ?? defaults[k])).map(k => paramNames[k] + ' ' + paramValue(k, prior.params[k] ?? defaults[k]) + ' → ' + paramValue(k, params[k] ?? defaults[k]));
    const matched = frames.filter(f => (prior.result.frames || []).some(p => Math.abs(f.time - p.time) < 0.001)).length;
    $('param-diff').textContent = (changes.join('，') || '两轮参数相同') + '。本轮有 ' + matched + ' 张与上轮时间点相同。';
    renderFrames('previous-frames', prior.result.frames || [], prior.legacy); renderFrames('current-frames', frames, state.current.legacy);
  } else renderFrames('current-gallery', frames, state.current.legacy);
  renderCloudResults(result);
  const stats = result.stats || {};
  $('stat-summary').textContent = Object.entries({coarse: '全片粗采', dense: '片段加密', fine: '邻帧精挑', reviewed: '大图复核', cache_hits: '复用缓存'}).filter(([key]) => stats[key] != null).map(([key, name]) => name + ' ' + stats[key] + ' 帧').join(' · ');
  $('audio-summary').textContent = result.audio?.summary || '';
  const details = $('analysis-info');
  details.querySelectorAll('.generated-detail').forEach(p => p.remove());
  renderAudioDetails(details, result.audio);
  if (result.review?.sent?.length || result.review?.raw || result.review?.fallback) {
    details.append(modelTrace(result.review));
  }
  if (result.review?.summary) details.append(elem('p', 'generated-detail', result.review.summary));
  if (result.segments?.length) {
    const p = elem('p', 'generated-detail', '进入加密的片段');
    const list = elem('ul', 'generated-detail');
    result.segments.forEach(s => list.append(elem('li', '', [timecode(s.start, true) + ' 至 ' + timecode(s.end, true), s.reason].filter(Boolean).join(' · '))));
    details.append(p, list);
  }
  const peaks = [...(result.audio?.peaks || [])].sort((a, b) => b.score - a.score).slice(0, 4).sort((a,b) => a.time - b.time);
  if (peaks.length) {
    const list = elem('ul', 'generated-detail');
    peaks.forEach(p => list.append(elem('li', '', timecode(p.time, true) + ' · ' + p.reason)));
    details.append(elem('p', 'generated-detail', '声音线索'), list);
  }
}
function renderAudioDetails(container, audio) {
  if (!audio) return;
  const asr = audio.asr;
  if (asr) {
    const blocks = asr.blocks || [];
    const models = [...new Set((blocks.length ? blocks : [asr]).map(b => [b.model, b.engine].filter(Boolean).join(' · ')).filter(Boolean))];
    if (models.length) {
      const fields = [models.join('，'), asr.language, Number.isFinite(asr.elapsed_seconds) ? '识别用时 ' + asr.elapsed_seconds.toFixed(1) + ' 秒' : ''];
      container.append(elem('p', 'generated-detail', '语音识别模型　' + fields.filter(Boolean).join(' · ')));
    }
    if (asr.fallback) container.append(elem('p', 'generated-detail', asr.fallback));
    if (asr.attempts?.length || blocks.length) {
      const trace = elem('details', 'transcript generated-detail');
      trace.append(elem('summary', '', '查看本机语音模型运行明细'));
      for (const model of asr.attempts || []) {
        const status = {used:'已使用', failed:'失败', started:'已尝试'}[model.status] || model.status;
        trace.append(elem('p', '', [model.model, status, model.path, model.error].filter(Boolean).join(' · ')));
      }
      if (blocks.length) {
        const list = elem('ul');
        blocks.forEach(b => list.append(elem('li', '', [exactTime(b.start) + '–' + exactTime(b.end), b.model, b.language].filter(Boolean).join(' · '))));
        trace.append(list);
      }
      container.append(trace);
    }
  } else if (audio.mode === 'speech+acoustic') {
    container.append(elem('p', 'generated-detail', '这次运行没有保存语音识别模型名称。'));
  }
  if (!Array.isArray(audio.transcript)) return;
  const panel = elem('details', 'transcript generated-detail');
  panel.append(elem('summary', '', '带时间的对白（' + audio.transcript.length + ' 段）'));
  container.append(panel);
  panel.addEventListener('toggle', () => {
    if (!panel.open || panel.children.length > 1) return;
    if (!audio.transcript.length) { panel.append(elem('p', '', '本轮没有保存可辨认的对白。')); return; }
    const list = elem('ol', 'transcript-list');
    for (const line of audio.transcript) {
      const item = elem('li'), when = [exactTime(line.start), exactTime(line.end)].join('–');
      if (state.source && (state.source.kind !== 'archive' || state.source.available)) {
        const seek = elem('button', 'transcript-time', when); seek.type = 'button';
        seek.setAttribute('aria-label', '定位到对白 ' + when);
        seek.onclick = () => {
          $('preview-pane').scrollIntoView({block:'center'}); scrub(line.start, true);
          $('playhead').focus({preventScroll:true});
        };
        item.append(seek);
      } else item.append(elem('span', 'transcript-time', when));
      if (line.uncertain) item.append(elem('small', 'uncertain', '识别存疑'));
      if (line.usable === false) item.append(elem('small', 'uncertain', '未用于提议动作'));
      item.append(elem('p', '', line.text)); list.append(item);
    }
    panel.append(list);
  });
}
function modelTrace(audit) {
  const box = elem('details', 'round-candidates generated-detail');
  box.append(elem('summary', '', '视觉模型输入与返回记录'));
  const sent = (audit.sent || []).map(f => [f.slot, f.action_id, f.pts_us].filter(v => v != null && v !== '').join('／'));
  const returned = (audit.returned || []).map((slot, i) => [slot, audit.returned_pts_us?.[i]].filter(v => v != null).join('／'));
  box.append(elem('p', '', '输入格号／动作／帧 ID：' + (sent.join('，') || '无')),
    elem('p', '', '返回格号／帧 ID：' + (returned.join('，') || '无')));
  if (audit.raw) box.append(elem('p', '', '模型原始回复：' + audit.raw));
  if (audit.fallback) box.append(elem('p', '', audit.summary || audit.reason || '本轮采用画面评分。'));
  return box;
}
function openFrame(frames, index, context = {}) {
  state.lightFrames = frames; state.lightIndex = index; state.lightContext = context;
  paintLight();
  if (!$('lightbox').open) $('lightbox').showModal();
}
function paintLight() {
  const frames = state.lightFrames, index = state.lightIndex, f = frames[index];
  if (!f) return;
  const ctx = state.lightContext, position = (ctx.offset || 0) + index;
  const total = ctx.group ? ctx.group.total : frames.length;
  const kind = ctx.preview ? '分析预览' : '原尺寸照片';
  $('light-title').textContent = [ctx.label || kind, (position + 1) + ' / ' + total].join(' · ');
  const lightUrl = mediaUrl(f.url);
  if ($('light-image').getAttribute('src') !== lightUrl) $('light-image').src = lightUrl;
  $('light-image').alt = '原片 ' + exactTime(f.time) + ' 的' + kind;
  const dimensions = ctx.preview ? (f.preview_width && f.preview_height ? f.preview_width + ' × ' + f.preview_height : '') : frameDimensions(f);
  $('light-meta').textContent = [exactTime(f.time), kind, dimensions, f.pts_us == null ? '' : '帧 ID ' + f.pts_us].filter(Boolean).join(' · ');
  $('light-reasons').textContent = [f.role, f.status, ...(f.reasons || []), ctx.group ? frameOutcome(f.pts_us, ctx.group.key) : ''].filter(Boolean).join(' · ');
  $('locate-frame').hidden = !state.source || (state.source.kind === 'archive' && !state.source.available);
  $('download-one').hidden = !!ctx.preview;
  if (ctx.preview) $('download-one').removeAttribute('href'); else $('download-one').href = mediaUrl(f.download || f.url);
  document.querySelector('.light-prev').disabled = position <= 0;
  document.querySelector('.light-next').disabled = position >= total - 1;
}
async function moveLight(step) {
  const ctx = state.lightContext;
  if (ctx.group) {
    try { await moveStageLight(step); }
    catch (e) { $('light-reasons').textContent = e.message; }
    return;
  }
  state.lightIndex = Math.max(0, Math.min(state.lightFrames.length - 1, state.lightIndex + step));
  paintLight();
}

$('video-file').addEventListener('change', event => { chooseFile(event.target.files[0]); event.target.value = ''; });
$('main-action').addEventListener('click', () => state.source && (state.source.kind !== 'archive' || state.source.available) ? run() : $('video-file').click());
$('alternate-action').addEventListener('click', () => state.source ? $('video-file').click() : state.samples[0] && chooseSample(state.samples[0]));
$('rerun').addEventListener('click', run);
$('retry').addEventListener('click', () => retryAction?.());
$('reset').addEventListener('click', () => {
  for (const [key, value] of Object.entries(defaults)) {
    if (typeof value === 'boolean') $(key).checked = value;
    else $(key).value = String(value);
  }
  renderWeights();
});
document.querySelectorAll('.weight input').forEach(input => input.addEventListener('input', renderWeights));
$('compare').addEventListener('click', () => { state.compare = !state.compare; renderResult(); });
document.querySelectorAll('[data-open-library]').forEach(b => b.addEventListener('click', () => { library(); $('library').showModal(); }));
document.querySelectorAll('[data-close]').forEach(b => b.addEventListener('click', () => $(b.dataset.close).close()));
document.querySelectorAll('dialog').forEach(dialog => dialog.addEventListener('click', e => { if (e.target !== dialog) return; const r = dialog.getBoundingClientRect(); if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close(); }));
document.querySelector('.light-prev').addEventListener('click', () => moveLight(-1));
document.querySelector('.light-next').addEventListener('click', () => moveLight(1));
$('lightbox').addEventListener('keydown', event => {
  if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') { event.preventDefault(); moveLight(event.key === 'ArrowLeft' ? -1 : 1); }
});
const drop = $('drop-zone');
let dragDepth = 0;
drop.addEventListener('dragenter', e => { e.preventDefault(); if (!state.busy && [...e.dataTransfer.types].includes('Files')) { dragDepth++; drop.classList.add('dragging'); } });
drop.addEventListener('dragleave', e => { e.preventDefault(); if (--dragDepth <= 0) { dragDepth = 0; drop.classList.remove('dragging'); } });
drop.addEventListener('dragover', e => { e.preventDefault(); e.dataTransfer.dropEffect = state.busy ? 'none' : 'copy'; });
drop.addEventListener('drop', e => { e.preventDefault(); dragDepth = 0; drop.classList.remove('dragging'); chooseFile(e.dataTransfer.files[0]); });
['dragover','drop'].forEach(name => window.addEventListener(name, e => { if ([...e.dataTransfer.types].includes('Files')) e.preventDefault(); }));

$('backend-toggle').addEventListener('click', () => {
  backend.panelOpen = !backend.panelOpen;
  renderBackendPanel();
});
$('backend-collapse').addEventListener('click', () => {
  backend.panelOpen = false;
  renderBackendPanel();
});
$('backend-form').addEventListener('submit', async event => {
  event.preventDefault();
  const rawBase = $('backend-url').value.trim();
  const normalized = normalizeApiBase(rawBase);
  if (rawBase && !normalized) {
    const feedbackNode = $('backend-feedback');
    feedbackNode.textContent = '请输入合法的 http:// 或 https:// 地址。';
    feedbackNode.classList.add('failed');
    feedbackNode.hidden = false;
    return;
  }
  const token = $('backend-token').value.trim();
  $('backend-save').disabled = true;
  try {
    const ok = await verifyBackendConnection(normalized, token, {save: true});
    if (ok) {
      $('error-box').hidden = true;
      await Promise.all([loadSamples(), cloudOperation('load')]);
      const initialRun = new URLSearchParams(location.search).get('run');
      if (initialRun && !state.current) restoreRun(initialRun);
    }
  } finally {
    $('backend-save').disabled = false;
  }
});
$('backend-clear').addEventListener('click', () => {
  backend.apiBase = normalizeApiBase(window.SHIZHEN_CONFIG?.apiBase) || '';
  backend.token = '';
  backend.state = isLocalHost ? 'connected' : (backend.apiBase ? 'unconfigured' : 'unconfigured');
  try {
    localStorage.removeItem(STORAGE_API_BASE);
    localStorage.removeItem(STORAGE_TOKEN);
  } catch { /* ignore */ }
  $('backend-url').value = backend.apiBase;
  $('backend-token').value = '';
  $('backend-feedback').textContent = '已清除本地保存的后端配置。';
  $('backend-feedback').classList.remove('failed');
  $('backend-feedback').hidden = false;
  renderBackendPanel();
});

async function bootWorkbench() {
  initBackendConfig();
  renderWeights();
  renderControls();
  renderBackendPanel();
  if (!hasBackendTarget()) {
    $('sample-grid').replaceChildren(elem('p', 'muted', '连接选片后端后，可上传视频或浏览服务端样片库。'));
    $('cloud-config-status').textContent = '连接选片后端后可读取云端复核配置。';
    return;
  }
  const ok = await verifyBackendConnection(backend.apiBase, backend.token, {save: false, quiet: sameOriginBackend && !backend.apiBase && !backend.token});
  if (!ok) {
    $('sample-grid').replaceChildren(elem('p', 'muted', '请先在上方完成后端连接与口令验证。'));
    $('cloud-config-status').textContent = '等待连接选片后端。';
    return;
  }
  loadSamples();
  cloudOperation('load');
  const initialRun = new URLSearchParams(location.search).get('run');
  if (initialRun) restoreRun(initialRun);
}

