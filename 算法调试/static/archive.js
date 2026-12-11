'use strict';

const stageNames = {coarse: '全片粗筛', scout: '神态扫描', dense: '片段加密', expression: '神态逐帧回看', fine: '邻帧精选', reviewed: '原图复核'};
const pageSize = 24;
let archive = null;

function archiveLink(changes = {}, fragment = location.hash.slice(1)) {
  const url = new URL(location.href);
  for (const [key, value] of Object.entries(changes)) {
    if (value == null || value === '') url.searchParams.delete(key);
    else url.searchParams.set(key, String(value));
  }
  url.hash = fragment;
  return url.pathname + url.search + url.hash;
}
function formatDate(value) {
  const date = new Date(value);
  if (!value || !Number.isFinite(date.getTime())) return value || '';
  return date.toLocaleString('zh-CN', {hour12: false});
}
function resetArchive() {
  archive = null;
  $('stage-tabs').replaceChildren(); $('live-gallery').replaceChildren();
  $('stage-info').hidden = $('stage-pages').hidden = true;
  $('stage-note').textContent = '正在准备第一批画面…'; $('stage-note').hidden = false;
  $('live-meta').textContent = '';
  $('actions').hidden = $('jump-actions').hidden = $('jump-results').hidden = true;
}
function startArchive(id, restore = false) {
  resetArchive();
  const params = restore ? new URLSearchParams(location.search) : new URLSearchParams();
  const key = Object.hasOwn(stageNames, params.get('stage')) ? params.get('stage') : 'coarse';
  archive = {id, groups: {}, key, requestedAction: params.get('action'), actions: [], selected: null,
    actionSignature: '', roundWinners: {}, finalRanks: new Map(), resultKnown: false,
    anchor: restore ? location.hash.slice(1) : ''};
  for (const [k, label] of Object.entries(stageNames)) {
    const button = elem('button', 'stage-tab');
    button.type = 'button'; button.dataset.stage = k; button.setAttribute('aria-controls', 'live-gallery');
    button.append(elem('span', '', label), elem('strong', '', '0'));
    button.addEventListener('click', () => selectStage(k));
    $('stage-tabs').append(button);
    const wanted = k === key ? Number(params.get('page')) - 1 : 0;
    archive.groups[k] = {key: k, button, total: 0, pages: new Map(), page: Number.isSafeInteger(wanted) ? Math.max(0, wanted) : 0};
  }
  if (!restore) history.replaceState(null, '', archiveLink({run: id, stage: null, page: null, action: null}, ''));
  $('live-preview').hidden = false; $('stage-tabs').hidden = false; $('stage-info').hidden = false;
  showStage();
}
function selectStage(key) {
  if (!archive || archive.key === key) return;
  archive.key = key;
  const group = archive.groups[key];
  history.replaceState(null, '', archiveLink({stage: key, page: group.page + 1}, 'live-preview'));
  showStage();
}
function getPage(group, index) {
  if (!group.pages.has(index)) group.pages.set(index, {offset: index * pageSize, frames: [], nodes: [], pending: null});
  return group.pages.get(index);
}
function changePage(value) {
  if (!archive) return;
  const group = archive.groups[archive.key];
  group.page = Math.max(0, Math.min(value, Math.ceil(group.total / pageSize) - 1));
  history.replaceState(null, '', archiveLink({stage: group.key, page: group.page + 1}, 'live-preview'));
  showStage();
}
function showStage() {
  const group = archive.groups[archive.key];
  for (const [k, g] of Object.entries(archive.groups)) {
    g.button.setAttribute('aria-pressed', String(k === group.key));
  }
  $('live-gallery').replaceChildren(...getPage(group, group.page).nodes);
  updateStageView();
}
function updateStageView() {
  const group = archive.groups[archive.key], page = getPage(group, group.page);
  $('stage-heading').textContent = stageNames[group.key] + '看过的所有帧';
  $('stage-count').textContent = group.total + ' 张分析预览';
  const count = Math.max(1, Math.ceil(group.total / pageSize));
  $('stage-pages').hidden = count <= 1;
  $('stage-page-label').textContent = '第 ' + (group.page + 1) + ' / ' + count + ' 页';
  $('stage-prev').disabled = group.page === 0;
  $('stage-next').disabled = group.page + 1 >= count;
  $('stage-note').hidden = !!page.frames.length;
  $('stage-note').textContent = group.total ? '正在读取阶段照片…' : archive.terminal ? '这次运行没有保存该阶段的候选。' : '正在等待这一阶段的首批照片…';
  fillPage(archive, group, page).catch(e => {
    if (!archive || group !== archive.groups[archive.key] || page !== getPage(group, group.page)) return;
    const retry = elem('button', 'subtle-button', '重新读取');
    retry.onclick = updateStageView;
    $('stage-note').hidden = false; $('stage-note').replaceChildren(e.message + ' ', retry);
  });
}
async function fillPage(view, group, page) {
  if (page.pending) return page.pending;
  if (page.offset + page.frames.length >= Math.min(page.offset + pageSize, group.total)) return;
  page.pending = (async () => {
    const path = '/api/jobs/' + encodeURIComponent(view.id) + '/stages/' + group.key;
    const isActive = () => archive.groups[archive.key] === group && page === getPage(group, group.page);
    while (archive === view && page.frames.length < pageSize && page.offset + page.frames.length < group.total) {
      const start = page.offset + page.frames.length, end = Math.min(page.offset + pageSize, group.total);
      const data = await api(path + '?' + new URLSearchParams({offset: start, limit: end - start}));
      if (archive !== view) return;
      if (!data.frames?.length) throw new Error('暂时读不到这批已归档的照片。');
      const active = isActive();
      for (const f of data.frames) {
        const i = page.frames.length;
        page.frames.push(f);
        const node = frameCard(page.frames, i, {preview: true, label: stageNames[group.key], group, offset: page.offset});
        node.dataset.pts = f.pts_us;
        const badge = elem('span', 'frame-stage-badge', frameOutcome(f.pts_us, group.key));
        badge.hidden = !badge.textContent; node.querySelector('.frame-pic').append(badge);
        page.nodes.push(node);
        if (active) $('live-gallery').append(node);
      }
    }
    if (archive === view && isActive()) $('stage-note').hidden = true;
    if ($('lightbox').open && state.lightContext.group === group) paintLight();
  })();
  try { await page.pending; } finally { page.pending = null; }
}
async function moveStageLight(step) {
  const initial = state.lightContext, index = state.lightIndex;
  const group = initial.group, target = (initial.offset || 0) + index + step;
  if (target < 0 || target >= group.total) return;
  const pageIndex = Math.floor(target / pageSize), page = getPage(group, pageIndex);
  await fillPage(archive, group, page);
  if (!$('lightbox').open || state.lightContext !== initial || state.lightIndex !== index) return;
  const nextIndex = target - page.offset;
  if (nextIndex >= page.frames.length) return;
  if (group.page !== pageIndex) { group.page = pageIndex; showStage(); }
  openFrame(page.frames, nextIndex, {...initial, offset: page.offset});
}
function frameOutcome(pts, stage) {
  if (!archive) return '';
  const rank = archive.finalRanks.get(pts);
  if (rank != null) return rank === 1 ? '全片首选' : '全片备选 ' + (rank - 1);
  const winners = archive.roundWinners[stage];
  if (winners?.has(pts)) return '本轮片段代表';
  return archive.resultKnown ? '未入选全片' : '';
}
function refreshOutcomes() {
  for (const group of Object.values(archive.groups)) {
    for (const page of group.pages.values()) {
      page.nodes.forEach((node, i) => {
        const badge = node.querySelector('.frame-stage-badge');
        badge.textContent = frameOutcome(page.frames[i].pts_us, group.key); badge.hidden = !badge.textContent;
      });
    }
  }
}
function updateArchive(job) {
  if (!archive || job.id !== archive.id) return;
  archive.terminal = !['queued', 'running'].includes(job.state);
  $('live-meta').textContent = [job.source?.name, job.selection_policy || job.result?.selection_policy || '历史人像版', formatDate(job.created_at),
    Number.isFinite(job.first_batch_seconds) ? '首批出图 ' + job.first_batch_seconds.toFixed(1) + ' 秒' : ''].filter(Boolean).join(' · ');
  const trace = job.result?.review?.expression_review;
  if (trace) {
    const status = trace.error || trace.scan?.reason || '';
    $('live-meta').textContent += ' · 神态候选 ' + trace.branch_count + ' 组' + (status ? ' · ' + status : '');
  }
  $('jump-results').hidden = job.state !== 'done';
  if (['live-preview', 'actions', 'results'].includes(archive.anchor)) {
    const view = archive;
    requestAnimationFrame(() => {
      const target = view.anchor && $(view.anchor);
      if (archive === view && target && !target.hidden) {
        target.scrollIntoView({block: 'start'}); view.anchor = '';
      }
    });
  }
  if (job.legacy) {
    $('stage-tabs').hidden = $('stage-info').hidden = $('stage-pages').hidden = true;
    $('stage-note').hidden = false;
    $('stage-note').textContent = '旧记录保存了最终精选和采样统计，阶段候选照片与动作取舍未归档。';
    return;
  }
  for (const [k, group] of Object.entries(archive.groups)) {
    group.total = Number(job.stages?.[k]) || 0;
    if (k === 'scout' || k === 'expression') {
      group.button.hidden = !group.total && !job.selection_policy?.startsWith('日常选片 v3');
    }
    group.button.querySelector('strong').textContent = String(group.total);
  }
  const current = archive.groups[archive.key];
  if (archive.terminal && current.page > 0 && current.page >= Math.ceil(current.total / pageSize)) {
    current.page = Math.max(0, Math.ceil(current.total / pageSize) - 1);
    showStage();
  } else updateStageView();
  const actions = job.actions || job.result?.actions || [];
  const signature = JSON.stringify(actions.map(a => [a.id, a.representative_pts_us, a.rounds.map(r => [r.stage, r.winner_pts_us, r.cloud_review])]));
  const ended = job.state === 'done';
  if (archive.actionSignature !== signature || archive.resultKnown !== ended) {
    archive.actions = actions; archive.actionSignature = signature; archive.resultKnown = ended;
    archive.finalRanks = new Map((job.result?.frames || []).map((f, i) => [f.pts_us, i + 1]));
    archive.roundWinners = {};
    for (const a of actions) {
      for (const r of a.rounds) {
        if (r.winner_pts_us == null) continue;
        (archive.roundWinners[r.stage] ||= new Set()).add(r.winner_pts_us);
      }
    }
    refreshOutcomes(); updateActionChoices();
    if ($('lightbox').open && state.lightContext.group) paintLight();
  }
}
function actionFrame(pts) {
  const url = '/api/jobs/' + encodeURIComponent(archive.id) + '/preview/' + pts + '.jpg';
  return {pts_us: pts, time: pts / 1000000, url, thumbnail: url};
}
function cloudVerdict(review) {
  if (review.status === 'error') return '本组复核未完成';
  if (review.decision === 'skip') return '云端建议整组跳过';
  if (review.decision === 'tie') return '云端认为候选接近，建议保留上一轮';
  return review.choice_pts_us === review.local_pts_us ? '云端与本地选中同一帧' : '云端建议另一帧';
}
function cloudGroup(review, title, expanded = false) {
  const panel = elem('details', 'cloud-group');
  panel.open = expanded;
  panel.append(elem('summary', '', title + ' · ' + cloudVerdict(review)));
  if (review.reason) panel.append(elem('p', 'round-reason', review.reason));
  const base = '/api/jobs/' + encodeURIComponent(archive.id) + '/cloud-images/' + review.group_no + '/';
  const candidates = (review.candidates || []).map(candidate => {
    const pts = candidate.pts_us;
    const roles = [];
    if (pts === review.local_pts_us) roles.push('本地选择');
    if (review.status === 'ok' && pts === review.choice_pts_us) {
      roles.push(review.decision === 'tie' ? '云端建议保留' : '云端选择');
    }
    if (pts === review.previous_pts_us) roles.push('上一轮代表');
    const role = roles.join(' · ') || '对照候选';
    return {pts_us: pts, time: pts / 1000000, url: base + pts + '/full', role, hasCrop: candidate.has_crop};
  });
  const crops = candidates.filter(f => f.hasCrop).map(f => ({...f, url: base + f.pts_us + '/crop'}));
  const grid = elem('div', 'frame-grid cloud-frames');
  for (const [i, frame] of candidates.entries()) {
    const column = elem('div');
    column.append(frameCard(candidates, i, {preview:true, badge:frame.role, label:'云端复核整图'}));
    if (frame.hasCrop) {
      const crop = elem('button', 'action-link', '查看送审局部');
      crop.type = 'button';
      crop.addEventListener('click', () => openFrame(crops, crops.findIndex(f => f.pts_us === frame.pts_us), {preview:true, label:'云端复核局部'}));
      column.append(crop);
    }
    grid.append(column);
  }
  if (candidates.length) panel.append(grid);
  const usage = review.usage;
  const stats = [Number.isFinite(review.elapsed_seconds) ? '耗时 ' + review.elapsed_seconds.toFixed(1) + ' 秒' : '',
    Number.isFinite(usage?.prompt_tokens) ? '输入 ' + usage.prompt_tokens + ' tokens' : '',
    Number.isFinite(usage?.completion_tokens) ? '输出 ' + usage.completion_tokens + ' tokens' : ''].filter(Boolean);
  if (stats.length) panel.append(elem('p', 'muted', stats.join(' · ')));
  return panel;
}
function renderCloudResults(result) {
  const report = result.review?.cloud_review;
  const host = $('cloud-results');
  host.hidden = !report;
  if (!report) return;
  const groups = $('cloud-results-groups');
  groups.replaceChildren();
  const summary = report.groups ? '复核 ' + report.groups + ' 组，成功 ' + report.succeeded + ' 组，失败 ' + report.failed + ' 组。全片精选沿用本地选择。'
    : '本次没有需要云端对照的候选组。';
  const skipped = Math.max(0, Math.min(4, report.eligible_groups || 0) - report.groups);
  const cutoff = report.cutoff_reason ? '其余 ' + skipped + ' 组已跳过。' + report.cutoff_reason : '';
  $('cloud-results-summary').textContent = [summary, cutoff].filter(Boolean).join(' ');
  for (const a of result.actions || []) {
    for (const r of a.rounds || []) {
      if (!r.cloud_review) continue;
      const title = [exactTime(a.start) + '–' + exactTime(a.end), a.label].filter(Boolean).join(' · ');
      groups.append(cloudGroup(r.cloud_review, title, !groups.childElementCount));
    }
  }
}
function updateActionChoices() {
  const items = archive.actions;
  $('jump-actions').hidden = $('actions').hidden = !items.length;
  if (!items.length) return;
  $('actions-meta').textContent = '本轮共提议 ' + items.length + ' 个片段。选择片段可逐轮对照代表画面。';
  const select = $('action-picker');
  const options = new Map(Array.from(select.options, o => [o.value, o]));
  for (const a of items) {
    const option = options.get(a.id) || document.createElement('option');
    option.value = a.id;
    const cues = [...new Set((a.directives || []).map(e => e.family))].join('、');
    const label = [exactTime(a.start) + '–' + exactTime(a.end), a.expression_phase ? a.label : cues ? '语音提示「' + cues + '」' : a.label, a.id].filter(Boolean).join(' · ');
    if (label !== option.textContent) option.textContent = label;
    if (!option.isConnected) select.append(option);
    options.delete(a.id);
  }
  for (const old of options.values()) old.remove();
  const id = [archive.requestedAction, archive.selected, items[0].id].find(id => items.some(a => a.id === id));
  if (id === archive.requestedAction) archive.requestedAction = null;
  selectAction(id);
}
function selectAction(id, navigate = false) {
  const action = archive?.actions.find(a => a.id === id);
  if (!action) return;
  const pane = $('action-detail');
  if (archive.selected !== id) {
    archive.selected = id; archive.roundRows = new Map();
    archive.summary = elem('div', 'action-summary');
    archive.representative = elem('div', 'action-representative');
    archive.description = elem('div', 'action-description');
    archive.reason = elem('p', 'action-reason'); archive.evidence = elem('p', 'muted');
    archive.summaryTag = elem('strong', 'action-state');
    archive.description.append(archive.summaryTag, archive.reason, archive.evidence);
    archive.summary.append(archive.representative, archive.description);
    archive.roundList = elem('ol', 'round-list');
    pane.replaceChildren(archive.summary, archive.roundList);
    archive.currentPts = undefined;
  }
  $('action-picker').value = id;
  const winner = action.representative_pts_us;
  const rank = winner == null ? null : archive.finalRanks.get(winner);
  archive.summaryTag.textContent = winner == null ? '当前还没有确认的代表' :
    [archive.resultKnown ? '片段最终代表' : '片段当前代表', exactTime(winner / 1000000),
      rank === 1 ? '全片首选' : rank ? ('全片备选 ' + (rank - 1)) : archive.resultKnown ? '未入选全片' : ''].filter(Boolean).join(' · ');
  archive.reason.textContent = action.reason || '';
  const evidence = (action.evidence || []).map(e => typeof e === 'string' ? e : e.reason || e.text || e.label || '').filter(Boolean);
  const phase = action.expression_phase;
  if (phase) evidence.push('回看 ' + exactTime(phase.window.start) + '–' + exactTime(phase.window.end) +
    '，最初的神态代表在 ' + exactTime(phase.anchor_pts_us / 1000000));
  if (action.final_exclusion) evidence.push(action.final_exclusion);
  const similar = action.album_content?.similar_selected_pts_us;
  if (rank == null && similar != null && action.album_content.repeat_score >= .70) {
    evidence.push('与已选 ' + exactTime(similar / 1000000) + ' 的主体或局部取景相近');
  }
  const joint = action.cross_action_evidence;
  if (joint && Number.isFinite(joint.bonus) && joint.bonus > 0) {
    evidence.push('跨动作比较时，这张距最近的「' + joint.cue + '」提示 ' +
      joint.nearest_seconds.toFixed(3) + ' 秒，结合' + (joint.visible_action > 0 ? '逐帧确认的动作和姿态变化' : '同镜头内的姿态变化') +
      '增加 ' + joint.bonus.toFixed(1) + ' 分。');
  }
  archive.evidence.textContent = [...new Set(evidence.filter(e => e !== action.reason))].join(' · ');
  archive.evidence.hidden = !archive.evidence.textContent;
  if (archive.currentPts !== winner) {
    archive.representative.replaceChildren();
    if (winner != null) archive.representative.append(frameCard([actionFrame(winner)], 0, {preview:true, label:'片段代表'}));
    archive.representative.hidden = winner == null; archive.currentPts = winner;
  }
  for (const r of action.rounds) {
    const previous = archive.roundRows.get(r.stage);
    const sig = JSON.stringify(r);
    if (previous?.signature === sig) continue;
    const row = makeRound(r);
    if (previous) previous.node.replaceWith(row); else archive.roundList.append(row);
    archive.roundRows.set(r.stage, {signature: sig, node: row});
  }
  if (navigate) {
    history.replaceState(null, '', archiveLink({action: id}, 'actions'));
    $('actions').scrollIntoView({block: 'start'});
  }
}
function makeRound(r) {
  const row = elem('li', 'round'), heading = elem('div', 'round-head');
  const decisions = {initial: '初选代表', keep: '保留上一张', replace: '换成新帧', none: '未确认代表'};
  heading.append(elem('h3', '', stageNames[r.stage] || r.stage), elem('strong', 'round-decision', decisions[r.decision] || r.decision));
  row.dataset.decision = r.decision; row.append(heading);
  const images = new Map();
  if (r.previous_pts_us != null) images.set(r.previous_pts_us, '上一轮代表');
  if (r.previous_pts_us != null && r.challenger_pts_us != null && !images.has(r.challenger_pts_us)) images.set(r.challenger_pts_us, '本轮挑战帧');
  if (r.winner_pts_us != null) {
    const role = images.get(r.winner_pts_us);
    images.set(r.winner_pts_us, role ? role + ' · 胜出' : '本轮代表');
  }
  if (images.size) {
    const frames = Array.from(images, ([pts, role]) => ({...actionFrame(pts), role}));
    const grid = elem('div', 'round-pair');
    Array.from(images.values()).forEach((role, i) => grid.append(frameCard(frames, i, {preview:true, label:stageNames[r.stage] + '取舍', badge:role})));
    row.append(grid);
  }
  if (r.reason) row.append(elem('p', 'round-reason', r.reason));
  const blinkPairs = Object.entries(r.blink_comparison || {});
  if (blinkPairs.length) {
    const [closed, open] = blinkPairs.find(([t]) => Number(t) === r.previous_pts_us) || blinkPairs[0];
    row.append(elem('p', 'muted', '短暂眨眼对照：' + exactTime(Number(closed) / 1000000) +
      ' 闭眼，' + exactTime(open / 1000000) + ' 为同镜头的睁眼候选。'));
  }
  if (r.moment_comparison) {
    row.append(elem('p', 'muted', '同镜头、同一人物的 ' + r.moment_comparison.compared +
      ' 张还比较了可见动作形成后是否持续，以及局部和整图画质。'));
  }
  if (r.model) row.append(modelTrace(r.model));
  if (r.cloud_review) row.append(cloudGroup(r.cloud_review, 'Qwen4-Max 复核'));
  const candidates = r.candidate_pts_us || [];
  if (candidates.length) {
    const details = elem('details', 'round-candidates');
    const summary = elem('summary', '', '查看本轮 ' + candidates.length + ' 张参与比较的照片' + (r.resolution ? ' · ' + r.resolution : ''));
    details.append(summary); row.append(details);
    details.addEventListener('toggle', () => {
      if (!details.open || details.children.length > 1) return;
      const grid = elem('div', 'frame-grid stage-grid');
      const frames = candidates.map(pts => {
        const frame = actionFrame(pts), score = r.candidate_scores?.[pts];
        if (Number.isFinite(score)) frame.status = '本轮同条件评分 ' + score.toFixed(1);
        return frame;
      });
      frames.forEach((f,i) => grid.append(frameCard(frames, i, {preview:true, label:stageNames[r.stage] + '片段候选',
        badge: f.pts_us === r.winner_pts_us ? '本轮代表' : ''})));
      details.append(grid);
    });
  }
  return row;
}
function restoreParams(saved) {
  Object.entries({...defaults, ...saved}).forEach(([key, value]) => {
    const control = $(key);
    if (!control) return;
    if (key === 'cloud_review') control.checked = false;
    else if (control.type === 'checkbox') control.checked = !!value;
    else {
      if (control.tagName === 'SELECT' && !Array.from(control.options).some(o => o.value === String(value))) {
        control.add(new Option(String(value), String(value)));
      }
      control.value = String(value);
    }
  });
  renderWeights();
}
async function restoreRun(id) {
  state.busy = true; renderControls(); feedback(0, '正在打开运行记录', true);
  try {
    const job = await api('/api/jobs/' + encodeURIComponent(id));
    state.source = {...job.source, kind: 'archive'};
    setCover(null); restoreParams(job.params); startArchive(job.id, true);
    $('sample-section').hidden = true;
    await watch(id, job.params, job);
  } catch (e) {
    if (archive?.id === id) finishError(e, id, state.source ? readParams() : defaults);
    else {
      state.busy = false; $('feedback').hidden = true; renderControls();
      showError(e.message, () => restoreRun(id));
    }
  }
}
async function findPrevious(job) {
  try {
    const {runs} = await api('/api/history');
    const index = runs.findIndex(r => r.id === job.id);
    if (index < 0) return;
    const prior = runs.slice(index + 1).find(r => r.state === 'done' && r.source?.id && r.source.id === job.source?.id);
    if (!prior || state.current?.id !== job.id) return;
    const previous = await api('/api/jobs/' + encodeURIComponent(prior.id));
    if (!previous.result || state.current?.id !== job.id || state.previous) return;
    state.previous = {id: previous.id, params: previous.params || previous.result.params, result:previous.result, legacy:previous.legacy};
    $('compare').hidden = false;
  } catch { /* A history lookup is optional for reviewing the current result. */ }
}
async function loadHistory() {
  $('history-count').textContent = '正在读取本机记录…'; $('history-list').replaceChildren();
  try {
    const {runs} = await api('/api/history');
    $('history-count').textContent = '共 ' + runs.length + ' 次运行，按视频归档';
    const groups = new Map();
    for (const run of runs) {
      const s = run.source || {}, key = s.id || run.id;
      let group = groups.get(key);
      if (!group) {
        group = elem('section', 'history-group');
        group.append(elem('h3', '', s.name || '未知视频'));
        groups.set(key, group);
      }
      const link = elem('a', 'history-run');
      link.href = archiveLink({run:run.id, stage:null, page:null, action:null}, 'live-preview');
      const text = elem('span');
      text.append(elem('strong', '', formatDate(run.created_at) || run.id),
        elem('small', '', ['粗采 ' + run.params.coarse_step + ' 秒', '加密 ' + run.params.dense_step + ' 秒',
          '精选 ' + run.params.fine_step + ' 秒', run.params.deep_review ? '本机模型复核' : '',
          run.params.cloud_review ? 'Qwen4-Max 云端复核' : '',
          Number.isFinite(run.elapsed) ? '用时 ' + run.elapsed.toFixed(1) + ' 秒' : ''].filter(Boolean).join(' · ')));
      const status = {done:'已完成', running:'处理中', queued:'等待中', error:'已中断', interrupted:'已中断'};
      link.append(text, elem('span', 'history-status', [run.selection_policy || '历史人像版', status[run.state] || run.state].join(' · ')));
      group.append(link);
    }
    $('history-list').replaceChildren(...groups.values());
    if (!runs.length) $('history-list').append(elem('p', 'muted', '还没有选片记录。'));
  } catch (e) {
    $('history-count').textContent = e.message;
    const retry = elem('button', 'tool-button', '重新读取'); retry.onclick = loadHistory;
    $('history-list').replaceChildren(retry);
  }
}
$('stage-prev').onclick = () => changePage(archive.groups[archive.key].page - 1);
$('stage-next').onclick = () => changePage(archive.groups[archive.key].page + 1);
$('action-picker').onchange = e => selectAction(e.target.value, true);
$('open-history').onclick = () => { $('history').showModal(); loadHistory(); };
renderWeights(); renderControls(); loadSamples(); cloudOperation('load');
const initialRun = new URLSearchParams(location.search).get('run');
if (initialRun) restoreRun(initialRun);
