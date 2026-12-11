'use strict';

const el = id => document.getElementById(id);
let session = null;
let detail = null;
let screen = 'landing';
let toastTimer = 0;
let pointerStart = null;
let lastCard = null;

function invoke(method, ...args) {
  if (!window.Native || typeof window.Native[method] !== 'function') {
    toast('请在拾帧 Android 应用中打开。');
    return false;
  }
  try {
    window.Native[method](...args);
    return true;
  } catch (error) {
    toast('这次操作没有完成，请重试。');
    return false;
  }
}

function toast(message) {
  clearTimeout(toastTimer);
  el('toast').textContent = String(message);
  el('toast').hidden = false;
  toastTimer = setTimeout(() => { el('toast').hidden = true; }, 3600);
}

function formatTime(ms, precise = false) {
  const n = Math.max(0, Math.round(Number(ms) || 0));
  const seconds = Math.floor(n / 1000);
  const pad = v => String(v).padStart(2, '0');
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor(seconds / 60) % 60;
  const base = (hours ? hours + ':' + pad(minutes) : minutes) + ':' + pad(seconds % 60);
  return precise ? base + '.' + String(n % 1000).padStart(3, '0') : base;
}

function showScreen(value) {
  screen = value;
  for (const id of ['landing', 'review', 'detail']) el(id).hidden = value !== id;
  document.body.classList.toggle('detail-open', value === 'detail');
  window.scrollTo(0, 0);
}

function newSession(event) {
  if (event.sessionId == null) return;
  el('confirm').hidden = true;
  el('toast').hidden = true;
  clearTimeout(toastTimer);
  detail = null;
  lastCard = null;
  el('detail-img').removeAttribute('src');
  session = {
    id: String(event.sessionId), name: String(event.name || '本地视频'),
    durationMs: Number(event.durationMs) || 0, candidates: [], groups: [], group: 0, progress: 0,
    done: false, error: '', saved: new Set(), saving: new Set(), gridSignature: ''
  };
  el('grid').replaceChildren();
  showScreen('review');
  renderReview();
}

function renderReview() {
  if (!session || screen !== 'review') return;
  const {candidates, progress, done, error, durationMs} = session;
  el('count').firstChild.nodeValue = candidates.length + ' ';
  el('file-info').textContent = session.name + (durationMs > 0 ? ' · ' + formatTime(durationMs) : '');
  el('scan-status').classList.toggle('complete', done && !error);
  el('scan-status').classList.toggle('failed', Boolean(error));
  el('scan-text').textContent = error || (done ? '分析完成' : candidates.length ? (progress >= 0.72 ? '正在细看精彩短动作，可先选片' : '正在继续寻找自然表情，可先选片') : '正在扫描视频');
  const percent = Math.min(100, Math.max(0, Math.round(progress * 100)));
  el('scan-percent').textContent = done || error ? '' : percent + '%';
  el('progress-track').hidden = done || Boolean(error);
  el('progress-track').setAttribute('aria-valuenow', String(percent));
  el('progress-bar').style.width = percent + '%';
  el('empty').hidden = candidates.length > 0;
  el('empty-label').textContent = error ? '可以换一段视频再试。' : done ? '这段视频里没有找到合适的候选照片。' : '正在寻找第一张候选照片…';
  el('grid-hint').hidden = candidates.length === 0;
  el('groups').hidden = session.groups.length < 2;
  el('group-number').textContent = (session.group + 1) + ' / ' + session.groups.length;
  el('prior-group').disabled = session.group === 0;
  el('next-group').disabled = session.group + 1 >= session.groups.length;
  const signature = JSON.stringify(candidates.map(frame => [frame.index, frame.timeMs, frame.url]));
  if (signature === session.gridSignature) return;
  session.gridSignature = signature;
  const fragment = document.createDocumentFragment();
  for (const [position, frame] of candidates.entries()) {
    const card = document.createElement('button');
    card.className = 'card';
    card.dataset.index = String(frame.index);
    card.setAttribute('aria-label', '查看第 ' + (position + 1) + ' 张，视频 ' + formatTime(frame.timeMs, true));
    const img = document.createElement('img');
    img.alt = '';
    img.draggable = false;
    if (frame.url) img.src = frame.url;
    const stamp = document.createElement('span');
    stamp.className = 'stamp';
    stamp.textContent = formatTime(frame.timeMs, true);
    card.append(img, stamp);
    card.addEventListener('click', () => openDetail(frame));
    fragment.appendChild(card);
  }
  el('grid').replaceChildren(fragment);
}

function updateResults(event) {
  if (Array.isArray(event.candidates)) {
    const seen = new Set();
    session.candidates = event.candidates.filter(frame => {
      if (!frame || !Number.isSafeInteger(frame.index) || seen.has(frame.index)) return false;
      seen.add(frame.index);
      return true;
    }).slice(0, 12);
  }
  if (typeof event.progress === 'number' && Number.isFinite(event.progress)) {
    session.progress = Math.max(session.progress, Math.min(1, event.progress));
  }
  if (event.done) {
    session.done = true;
    session.progress = 1;
    session.groups = [session.candidates, ...(event.moreGroups || [])];
  }
  if (detail && session.candidates.some(frame => !detail.initialCandidates.has(frame.index))) {
    el('new-candidates').hidden = false;
    el('back').setAttribute('aria-label', '返回候选列表，有新候选');
  }
  renderReview();
}

function switchGroup(direction) {
  if (!session || !session.done) return;
  const next = session.group + direction;
  if (next < 0 || next >= session.groups.length) return;
  session.group = next;
  session.candidates = session.groups[next];
  renderReview();
  window.scrollTo(0, 0);
  const first = el('grid').querySelector('button');
  if (first) first.focus({preventScroll: true});
}

function openDetail(frame) {
  if (!session) return;
  lastCard = {index: frame.index, scroll: window.scrollY};
  detail = {
    base: frame.index, index: frame.index, offset: 0, requestedOffset: 0,
    timeMs: frame.timeMs, loaded: false, pending: true, atStart: false, atEnd: false,
    focusing: false, focusPending: false, loadFailed: false,
    initialCandidates: new Set(session.candidates.map(candidate => candidate.index))
  };
  el('new-candidates').hidden = true;
  el('back').setAttribute('aria-label', '返回候选列表');
  const img = el('detail-img');
  img.alt = '候选照片，视频 ' + formatTime(frame.timeMs, true);
  if (frame.url) img.src = frame.url;
  else img.removeAttribute('src');
  showScreen('detail');
  renderDetail();
  if (!invoke('openFrame', session.id, frame.index)) {
    detail.pending = false;
    detail.loadFailed = true;
    renderDetail();
  }
}

function displayDetail(event) {
  if (!detail || screen !== 'detail' || Number(event.baseIndex) !== detail.base) return;
  const requested = Number(event.requestedOffset == null ? event.offset || 0 : event.requestedOffset);
  if (requested !== detail.requestedOffset || !Number.isSafeInteger(event.index) || !event.url) return;
  const view = detail;
  const preview = new Image();
  preview.onload = () => {
    if (detail !== view || requested !== view.requestedOffset) return;
    el('detail-img').src = event.url;
    Object.assign(view, {
      index: event.index, offset: Number(event.offset) || 0, timeMs: Number(event.timeMs) || 0,
      loaded: true, pending: false, atStart: !!event.atStart, atEnd: !!event.atEnd, loadFailed: false
    });
    el('detail-img').alt = '视频 ' + formatTime(view.timeMs, true) + ' 的画面';
    renderDetail();
  };
  preview.onerror = () => {
    if (detail !== view || requested !== view.requestedOffset) return;
    view.pending = false;
    view.loadFailed = !view.loaded;
    renderDetail();
    toast('照片预览加载失败，可以重试。');
  };
  preview.src = event.url;
}

function renderDetail() {
  if (!detail || !session) return;
  const d = detail;
  el('detail-time').textContent = formatTime(d.timeMs, true);
  el('offset').textContent = d.offset === 0 ? '推荐帧' : (d.offset > 0 ? '+' : '−') + Math.abs(d.offset) + ' 帧';
  const freeze = !d.loaded || d.pending || d.focusPending;
  el('previous').disabled = freeze || d.atStart;
  el('next').disabled = freeze || d.atEnd;
  el('focus').disabled = freeze;
  el('focus').setAttribute('aria-pressed', String(d.focusing));
  el('stage').classList.toggle('targeting', d.focusing);
  const status = d.focusPending ? '正在确认主角…' : d.focusing ? '点一下照片中她的脸，指定为主角' :
    d.pending ? '正在读取画面…' : d.loadFailed ? '点一下画面重试' : '';
  el('photo-status').textContent = status;
  el('photo-status').hidden = !status;
  const saved = session.saved.has(d.index), saving = session.saving.has(d.index);
  el('save').disabled = saved || saving || freeze;
  el('save-text').textContent = saved ? '已导出' : saving ? '正在导出…' : '导出原片';
  el('save-icon').firstElementChild.setAttribute('href', saved ? '#i-check' : '#i-save');
}

function shift(direction) {
  if (!session || !detail || !detail.loaded || detail.pending || detail.focusPending) return;
  if ((direction < 0 && detail.atStart) || (direction > 0 && detail.atEnd)) return;
  detail.focusing = false;
  detail.requestedOffset = detail.offset + direction;
  detail.pending = true;
  renderDetail();
  if (!invoke('shiftFrame', session.id, detail.base, detail.requestedOffset)) {
    detail.pending = false;
    renderDetail();
  }
}

function save() {
  if (!session || !detail || el('save').disabled) return;
  session.saving.add(detail.index);
  renderDetail();
  if (!invoke('saveFrame', session.id, detail.index)) {
    session.saving.delete(detail.index);
    renderDetail();
  }
}

function tappedStage(event) {
  if (!detail || !session || detail.focusPending) return;
  if (detail.loadFailed && !detail.pending) {
    detail.requestedOffset = 0;
    detail.pending = true;
    if (!invoke('openFrame', session.id, detail.base)) detail.pending = false;
    renderDetail();
    return;
  }
  if (!detail.focusing || !detail.loaded) return;
  const image = el('detail-img');
  const box = image.getBoundingClientRect();
  const scale = Math.min(box.width / image.naturalWidth, box.height / image.naturalHeight);
  const width = image.naturalWidth * scale, height = image.naturalHeight * scale;
  if (!(width > 0 && height > 0)) return;
  const x = (event.clientX - box.left - (box.width - width) / 2) / width;
  const y = (event.clientY - box.top - (box.height - height) / 2) / height;
  if (x < 0 || x > 1 || y < 0 || y > 1) { toast('请点在照片中她的脸上。'); return; }
  detail.focusPending = true;
  detail.focusing = false;
  renderDetail();
  if (!invoke('focusFace', session.id, detail.index, x, y)) {
    detail.focusPending = false;
    renderDetail();
  }
}

function toGrid() {
  detail = null;
  pointerStart = null;
  el('detail-img').removeAttribute('src');
  showScreen('review');
  renderReview();
  if (lastCard) {
    window.scrollTo(0, lastCard.scroll);
    const tile = el('grid').querySelector('[data-index="' + lastCard.index + '"]');
    if (tile) tile.focus({preventScroll: true});
  }
}

function toLanding() {
  session = null;
  detail = null;
  pointerStart = null;
  lastCard = null;
  el('confirm').hidden = true;
  el('toast').hidden = true;
  clearTimeout(toastTimer);
  el('grid').replaceChildren();
  el('detail-img').removeAttribute('src');
  showScreen('landing');
  el('pick').focus({preventScroll: true});
}

function showConfirm() {
  el('confirm').hidden = false;
  el('keep').focus();
}

function closeConfirm() {
  el('confirm').hidden = true;
  el('leave').focus({preventScroll: true});
}

function onError(event) {
  const message = String(event.message || '处理失败，请重试。');
  if (!session || event.action === 'pick') { toast(message); return; }
  if (event.action === 'save') {
    if (Number.isSafeInteger(event.index)) session.saving.delete(event.index);
    else session.saving.clear();
    toast(message);
    renderDetail();
  } else if (event.action === 'detail' || event.action === 'focus') {
    if (detail) {
      if (event.baseIndex != null && Number(event.baseIndex) !== detail.base) return;
      if (event.requestedOffset != null && Number(event.requestedOffset) !== detail.requestedOffset) return;
      detail.pending = false;
      detail.focusPending = false;
      if (event.action === 'detail') detail.loadFailed = !detail.loaded;
      renderDetail();
    }
    toast(message);
  } else {
    session.error = message;
    renderReview();
    toast(message);
  }
}

window.receiveNative = function(event) {
  if (!event || typeof event !== 'object') return;
  if (event.type === 'start') { newSession(event); return; }
  if (event.sessionId != null && (!session || String(event.sessionId) !== session.id)) return;
  if (event.type === 'error') { onError(event); return; }
  if (!session) return;
  switch (event.type) {
    case 'results': updateResults(event); break;
    case 'detail': displayDetail(event); break;
    case 'saved':
      session.saving.delete(event.index);
      session.saved.add(event.index);
      toast(event.album ? '已保存到相册 · ' + event.album : '照片已保存到相册');
      renderDetail();
      break;
    case 'focus':
      if (detail) { detail.focusPending = false; detail.focusing = false; renderDetail(); }
      if (event.message) toast(event.message);
      break;
    case 'cancelled': toLanding(); break;
  }
};

window.handleBack = function() {
  if (!el('confirm').hidden) { closeConfirm(); return true; }
  if (screen === 'detail') {
    if (detail && detail.focusing) { detail.focusing = false; renderDetail(); }
    else toGrid();
    return true;
  }
  if (screen === 'review') { showConfirm(); return true; }
  return false;
};

el('pick').onclick = el('replace').onclick = () => invoke('pickVideo');
el('leave').onclick = showConfirm;
el('prior-group').onclick = () => switchGroup(-1);
el('next-group').onclick = () => switchGroup(1);
el('keep').onclick = closeConfirm;
el('exit').onclick = () => { invoke('cancelScan'); toLanding(); };
el('confirm').onclick = event => { if (event.target === el('confirm')) closeConfirm(); };
el('back').onclick = toGrid;
el('previous').onclick = () => shift(-1);
el('next').onclick = () => shift(1);
el('save').onclick = save;
el('focus').onclick = () => {
  if (!detail) return;
  detail.focusing = !detail.focusing;
  renderDetail();
};
el('stage').addEventListener('pointerdown', event => {
  if (!event.isPrimary) return;
  pointerStart = {id: event.pointerId, x: event.clientX, y: event.clientY};
  el('stage').setPointerCapture(event.pointerId);
});
el('stage').addEventListener('pointerup', event => {
  const start = pointerStart;
  pointerStart = null;
  if (!start || start.id !== event.pointerId || !detail) return;
  const dx = event.clientX - start.x, dy = event.clientY - start.y;
  if (Math.abs(dx) > 36 && Math.abs(dx) > Math.abs(dy) * 1.4 && !detail.focusing) shift(dx < 0 ? 1 : -1);
  else if (Math.hypot(dx, dy) < 12) tappedStage(event);
});
el('stage').addEventListener('pointercancel', () => { pointerStart = null; });
document.addEventListener('keydown', event => {
  if (!el('confirm').hidden && event.key === 'Tab') {
    event.preventDefault();
    (document.activeElement === el('keep') ? el('exit') : el('keep')).focus();
  } else if (event.key === 'Escape' && window.handleBack()) event.preventDefault();
  else if (screen === 'detail' && event.key === 'ArrowLeft') shift(-1);
  else if (screen === 'detail' && event.key === 'ArrowRight') shift(1);
});
