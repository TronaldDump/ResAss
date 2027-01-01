/* 科研助手 · 本地测试台（多轮会话 + 数据视图） */
'use strict';

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

const state = {
  view: 'chat',
  sessions: [],
  current: null,
  streaming: false,
  loaded: new Set(),
  raw: '',
  mode: 'ask',        // ask = 只回答; write = 写进 .tex
};

/* ---------------- 基础 ---------------- */
async function api(path, opts) {
  const res = await fetch(path, Object.assign({ headers: { 'Accept': 'application/json' } }, opts));
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) { }
    throw new Error(`${res.status} ${detail}`);
  }
  return res.json();
}

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
}[c]));

const num = (n) => (n ?? 0).toLocaleString('zh-CN');

/* token 数显示: 800 -> 800, 6200 -> 6.2k, 24000 -> 24k */
const fmtTok = (n) => {
  const v = Number(n || 0);
  if (!v) return '0';
  if (v < 1000) return String(Math.round(v));
  if (v < 10000) return (v / 1000).toFixed(1).replace(/\.0$/, '') + 'k';
  return Math.round(v / 1000) + 'k';
};

/* 上下文用量的一行摘要(显示在回答下方 / 会话列表) */
function ctxText(c) {
  if (!c || !c.est_tokens) return '';
  return `上下文 ${fmtTok(c.est_tokens)} tok`
    + (c.summary_version ? ` · 摘要 v${c.summary_version}` : '');
}

/* 悬停详情: 历史/预算/实际 prompt/压缩了几轮 */
function ctxTitle(c) {
  if (!c || !c.est_tokens) return '';
  const bits = [`历史 ${num(c.est_tokens)} tok`];
  if (c.budget) bits.push(`预算 ${num(c.budget)}`);
  if (c.prompt_tokens) bits.push(`实际 prompt ${num(c.prompt_tokens)} tok`);
  else if (c.prompt_est) bits.push(`整份 prompt ≈${num(c.prompt_est)} tok`);
  bits.push(`逐字 ${c.verbatim_turns || 0} 轮`);
  if (c.covered_turns) bits.push(`已压缩 ${c.covered_turns} 轮`);
  return bits.join(' · ');
}

let toastTimer = null;
function toast(msg, ok) {
  const el = $('#toast');
  el.textContent = msg;
  el.classList.toggle('ok', !!ok);
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), ok ? 3000 : 5000);
}

function scrollBottom() {
  const box = $('#messages');
  if (box) box.scrollTop = box.scrollHeight;
}

/* ---------------- 健康状态 ---------------- */
async function loadHealth() {
  try {
    const h = await api('/api/health');
    const parts = [];
    parts.push(h.backend === 'postgres' ? 'Postgres' : 'JSON 回退');
    parts.push(h.qdrant ? 'Qdrant 在线' : 'Qdrant 离线');
    parts.push(h.model);
    $('#backend-line').textContent = parts.join(' · ');
    $('#backend-line').style.color = (h.backend === 'postgres' && h.qdrant)
      ? 'var(--muted)' : 'var(--warn)';
  } catch (e) {
    $('#backend-line').textContent = '接口异常';
    $('#backend-line').style.color = 'var(--bad)';
  }
}

/* ---------------- 会话列表 ---------------- */
function renderSessions() {
  const box = $('#session-list');
  $('#session-count').textContent = state.sessions.length ? `(${state.sessions.length})` : '';
  if (!state.sessions.length) {
    box.innerHTML = '<div class="hint" style="padding:8px 10px">还没有会话，点「＋ 新对话」开始</div>';
    return;
  }
  box.innerHTML = state.sessions.map((s) => `
    <div class="session-item ${s.id === state.current ? 'active' : ''}" data-id="${esc(s.id)}">
      <div class="t">
        <div class="title">${esc(s.title || '未命名对话')}</div>
        <div class="sub" title="${esc(ctxTitle(s.ctx))}">${esc(s.updated_at)} · ${num(s.messages)} 条${s.ctx && s.ctx.est_tokens ? ` · ${fmtTok(s.ctx.est_tokens)} tok` : ''}</div>
      </div>
      <button class="del" data-del="${esc(s.id)}" title="删除">✕</button>
    </div>`).join('');

  box.querySelectorAll('.session-item').forEach((el) => {
    el.addEventListener('click', (ev) => {
      if (ev.target.closest('[data-del]')) return;
      openSession(el.dataset.id).catch((e) => toast(e.message));
    });
  });
  box.querySelectorAll('[data-del]').forEach((btn) => {
    btn.addEventListener('click', async (ev) => {
      ev.stopPropagation();
      if (!confirm('删除这个会话及其全部消息？')) return;
      try {
        await api(`/api/sessions/${btn.dataset.del}`, { method: 'DELETE' });
        if (state.current === btn.dataset.del) clearChat();
        await loadSessions();
      } catch (e) { toast(e.message); }
    });
  });
}

async function loadSessions(autoOpen = false) {
  const data = await api('/api/sessions');
  state.sessions = data.items || [];
  renderSessions();
  if (autoOpen && !state.current && state.sessions.length) {
    await openSession(state.sessions[0].id);
  }
}

async function newSession() {
  if (state.streaming) { toast('正在生成回答，稍等'); return; }
  const s = await api('/api/sessions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title: '' }),
  });
  state.sessions.unshift(s);
  state.current = s.id;
  renderSessions();
  renderHeader(s.title, '0 条消息');
  renderMessages([]);
  hideCtx();
  switchView('chat');
  $('#ask-q').focus();
}

async function openSession(id) {
  if (state.streaming) { toast('正在生成回答，稍等'); return; }
  const data = await api(`/api/sessions/${id}`);
  state.current = id;
  renderHeader(data.session.title, `${data.messages.length} 条消息`);
  renderMessages(data.messages);
  renderSessions();
  loadContext().catch(() => { });
  loadApprovals().catch(() => { });
  switchView('chat');
}

function renderHeader(title, sub) {
  $('#chat-title').textContent = title || '未命名对话';
  $('#chat-sub').textContent = sub || '问一个需要文献支撑的问题，回答会带页码引用';
}

function clearChat() {
  state.current = null;
  state.sessions = state.sessions.filter((s) => s.id !== state.current);
  renderHeader('新对话', '');
  renderMessages([]);
  hideCtx();
  renderSessions();
}

/* ---------------- 消息渲染 ---------------- */
function messageNode(role, content, meta, at) {
  if (meta && meta.kind === 'receipt') return receiptNode(content, at);
  if (meta && meta.kind === 'draft') return draftMessageNode(content, meta, at);
  const wrap = document.createElement('div');
  wrap.className = `msg ${role}`;
  const who = role === 'user' ? '你' : '助手';
  wrap.innerHTML = `<div class="who">${who}${at ? ' · ' + esc(at) : ''}</div>
    <div class="bubble"><div class="content"></div></div>`;
  const contentEl = wrap.querySelector('.content');
  contentEl.innerHTML = role === 'assistant' ? mdRender(content) : format(content);
  if (role === 'assistant') {
    const details = evidenceBlock(meta);
    if (details) wrap.querySelector('.bubble').appendChild(details);
    if (meta && (meta.elapsed || meta.ctx)) {
      const m = document.createElement('div');
      m.className = 'meta';
      const bits = [];
      if (meta.elapsed) bits.push(`${meta.elapsed}s`);
      if (meta.chars) bits.push(`${num(meta.chars)} 字`);
      if (meta.ctx) bits.push(ctxText(meta.ctx));
      m.textContent = bits.join(' · ');
      m.title = ctxTitle(meta.ctx);
      wrap.querySelector('.bubble').appendChild(m);
    }
  }
  return wrap;
}

function evidenceBlock(meta) {
  if (!meta || (!meta.hits || !meta.hits.length)) return null;
  const details = document.createElement('details');
  details.className = 'evidence';
  details.innerHTML = `<summary>依据 · ${meta.hits.length} 个切片 / ${(meta.refs || []).length} 篇文献</summary>`;
  (meta.hits || []).forEach((h) => {
    const div = document.createElement('div');
    div.className = 'hit';
    const page = h.page || 1;
    div.innerHTML = `<div class="top">#${h.n} · 相似度 ${h.score} · 第 ${h.page}${h.page_end ? '-' + h.page_end : ''} 页`
      + `<button class="hit-pdf" data-pdf="${esc(h.source)}" data-page="${esc(page)}">原文 PDF</button></div>
      <div class="src">${esc(h.source)}</div>
      <div class="head">${esc(h.head)}…</div>`;
    details.appendChild(div);
  });
  (meta.refs || []).forEach((r) => {
    const div = document.createElement('div');
    div.className = 'ref';
    div.innerHTML = `<div class="intext">${esc(r.intext)}</div><div>${esc(r.apa)}</div>`;
    details.appendChild(div);
  });
  return details;
}

function format(text) {
  return esc(text || '').replace(/\*\*([^*\n]{1,80})\*\*/g, '<strong>$1</strong>');
}

/* markdown 渲染入口: render.js 没加载成功时退回旧的纯文本格式, 别整页崩 */
function mdRender(text) {
  if (window.MD && typeof window.MD.render === 'function') return window.MD.render(text);
  return format(text);
}

/* 流式渲染: 每 120ms 最多重排一次 markdown(逐字重排会卡) */
function renderStream(el, text) {
  const now = Date.now();
  if (now - (el._mdAt || 0) < 120) return;
  el._mdAt = now;
  el.innerHTML = mdRender(text);
}

/* ---------------- PDF 预览（浏览器内置阅读器） ---------------- */
function pdfUrl(scope, name, page, v) {
  const segs = String(name || '').split('/').map(encodeURIComponent).join('/');
  const q = v ? `?v=${v}` : '';
  const frag = page ? `#page=${page}&view=FitH` : '';
  return `/api/pdf/${scope}/${segs}${q}${frag}`;
}

function openPdf(name, page, scope, v) {
  const sc = scope || 'papers';
  const p = parseInt(page, 10) || 1;
  const url = pdfUrl(sc, name, p, v);
  $('#pdf-title').textContent = `${name} · 第 ${p} 页`;
  $('#pdf-title').title = name;
  $('#pdf-open').href = url;
  $('#pdf-panel').classList.remove('hidden');
  if ($('#pdf-frame').getAttribute('src') !== url) $('#pdf-frame').setAttribute('src', url);
}

/* 成稿 PDF: 有没有、是不是比正文旧 */
async function refreshDraftPdf() {
  try {
    const d = await api('/api/drafts');
    state.draftPdf = d.pdf || null;
    const chip = $('#draft-pdf');
    if (!state.draftPdf) { chip.classList.add('hidden'); return; }
    chip.classList.remove('hidden');
    chip.textContent = state.draftPdf.stale ? '成稿 PDF（旧）' : '成稿 PDF';
    chip.classList.toggle('pending', !!state.draftPdf.stale);
    const when = new Date(state.draftPdf.mtime * 1000).toLocaleString('zh-CN');
    chip.title = state.draftPdf.stale
      ? `编译于 ${when}，比正文旧 —— 点开预览，或在写稿卡片里点「编译并预览」`
      : `编译于 ${when}`;
  } catch (_) { /* 后端没起来时静默 */ }
}

async function compileAndPreview(btn) {
  const old = btn ? btn.textContent : '';
  if (btn) { btn.disabled = true; btn.textContent = '编译中…'; }
  try {
    const r = await api('/api/drafts/compile', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    if (!r.ok) {
      const why = (r.errors && r.errors[0]) || r.error || '未知原因';
      toast(`编译失败：${why}`);
      if (r.log_tail) console.warn('[latex]', r.log_tail);
      return null;
    }
    toast(`编译完成（${r.seconds}s，${r.runs} 遍，${num(Math.round(r.bytes / 1024))} KB）`, true);
    await refreshDraftPdf();
    openPdf(r.pdf, 1, 'drafts', r.mtime);
    return r;
  } catch (e) {
    toast(`编译失败：${e.message}`);
    return null;
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = old; }
  }
}

function closePdf() {
  $('#pdf-panel').classList.add('hidden');
  $('#pdf-frame').removeAttribute('src');
}

function bindPdfDelegation() {
  document.addEventListener('click', (ev) => {
    const btn = ev.target.closest('[data-pdf]');
    if (!btn) return;
    ev.preventDefault();
    openPdf(btn.dataset.pdf, btn.dataset.page, btn.dataset.scope);
  });
  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape' && !$('#pdf-panel').classList.contains('hidden')) {
      closePdf();
    }
  });
  $('#pdf-close').addEventListener('click', closePdf);
  $('#draft-pdf').addEventListener('click', () => {
    if (!state.draftPdf) { toast('还没有编译稿，先在写稿卡片里编译一次'); return; }
    openPdf(state.draftPdf.file || 'main.pdf', 1, 'drafts', state.draftPdf.mtime);
  });
}

function receiptNode(text, at) {
  const wrap = document.createElement('div');
  wrap.className = 'receipt-row';
  const bad = /〔执行失败〕|〔已拒绝〕/.test(text || '');
  wrap.innerHTML = `<div class="receipt ${bad ? 'bad' : 'ok'}">
      <span class="r-icon">${bad ? '✕' : '✓'}</span>
      <span class="r-text">${esc(text)}</span>
      ${at ? `<span class="r-at">${esc(at)}</span>` : ''}
    </div>`;
  return wrap;
}

/* ---------------- 写稿: 文稿卡片 / 全文 ---------------- */
const MODE_LABEL = { append: '续写一小节', rewrite: '整章重写', new: '新建一章' };
const ACTION_LABEL = { created: '新建', overwritten: '覆盖', edited: '插入' };

function draftMessageNode(content, meta, at) {
  const wrap = document.createElement('div');
  wrap.className = 'msg assistant';
  wrap.innerHTML = `<div class="who">助手 · 写稿${at ? ' · ' + esc(at) : ''}</div>
    <div class="bubble"><div class="content"></div></div>`;
  wrap.querySelector('.content').innerHTML = format(content);
  wrap.querySelector('.bubble').appendChild(draftCard(meta));
  return wrap;
}

function draftCard(d) {
  const executed = d.status === 'executed';
  const pending = d.status === 'pending';
  const lint = d.lint || [];
  const audit = d.audit || null;
  const auditBad = audit && audit.ok === false;

  const cls = executed ? (lint.length || auditBad ? 'warn' : '')
    : (pending ? 'warn' : 'bad');
  const label = executed ? '已写入' : (pending ? '等待确认' : '未写入');

  const box = document.createElement('div');
  box.className = 'draft-card';
  const actionTxt = ACTION_LABEL[d.action] || d.action || '';
  const bits = [actionTxt, `${num(d.chars)} 字`, d.elapsed ? `${d.elapsed}s` : '']
    .filter(Boolean).join(' · ');

  let html = `<div class="dc-head">
      <span class="dc-badge ${cls}">${label}</span>
      <span class="dc-file">${esc(d.file || '')}</span>
      <span class="dc-meta">${esc(bits)}</span>
    </div>
    <div class="dc-sum">${esc(d.summary || '')}</div>`;

  if (pending) {
    html += `<div class="dc-warn">覆盖已有文件要你点头：审批卡片在本轮消息下方。</div>`;
  }
  if (lint.length) {
    html += `<div class="dc-warn">lint 警告（LaTeX 可能编译不过）：<ul>`
      + lint.map((w) => `<li>${esc(w)}</li>`).join('') + '</ul></div>';
  }
  if (audit) {
    const nums = audit.skipped ? esc(audit.skipped)
      : `幽灵引用 ${audit.ghosts}（疑似 ${audit.suspicious || 0}）· 孤立条目 ${audit.orphans} · 未转义 & ${audit.ampersand}`;
    html += `<div class="dc-warn"${auditBad ? '' : ' style="color:var(--muted)"'}>
      ${auditBad ? '引用审计未通过：' : '引用审计：'}${nums}</div>`;
    const gh = audit.ghost_samples || [];
    if (gh.length) {
      html += `<div class="dc-warn">正文引用了文末文献表里没有的来源（需补 \\bibitem）：`
        + gh.map((g) => `<code>${esc(g)}</code>`).join('、') + '</div>';
    }
  }
  if (d.extra) {
    const e = d.extra;
    html += `<div class="dc-warn"${e.ok ? ' style="color:var(--muted)"' : ''}>
      主文件 \\input 装配${e.ok ? '完成' : '失败（新章还没被主文件引入）'}</div>`;
  }
  html += `<div class="dc-foot">
      <button class="ghost" data-full>查看全文</button>
      ${executed ? '<button class="ghost" data-compile>编译并预览成稿</button>' : ''}
      ${d.backup ? `<span class="hint">备份 ${esc(String(d.backup).split(/[\\/]/).pop())}</span>` : ''}
      <span class="hint">${esc(d.draft_dir || '')}</span>
    </div><pre class="dc-pre hidden"></pre>`;

  box.innerHTML = html;
  const pre = box.querySelector('.dc-pre');
  const btn = box.querySelector('[data-full]');
  const cbtn = box.querySelector('[data-compile]');
  if (cbtn) cbtn.addEventListener('click', () => compileAndPreview(cbtn));
  if (!executed) btn.remove();
  else {
    let loaded = false;
    btn.addEventListener('click', async () => {
      pre.classList.toggle('hidden');
      if (loaded || pre.classList.contains('hidden')) return;
      btn.disabled = true;
      try {
        const url = '/api/drafts/' + String(d.file).split('/').map(encodeURIComponent).join('/');
        const r = await api(url);
        pre.textContent = r.content || '（空文件）';
        loaded = true;
      } catch (e) {
        pre.textContent = `读取失败：${e.message}`;
      } finally {
        btn.disabled = false;
      }
    });
  }
  return box;
}

/* ---------------- 人在环中: 行动菜单 / 审批卡片 ---------------- */
let ACTIONS_CACHE = null;

async function loadActions() {
  if (!ACTIONS_CACHE) {
    const d = await api('/api/actions');
    ACTIONS_CACHE = d.items || [];
  }
  return ACTIONS_CACHE;
}

async function toggleActionMenu() {
  const menu = $('#act-menu');
  if (!menu.classList.contains('hidden')) { menu.classList.add('hidden'); return; }
  const items = await loadActions();
  menu.innerHTML = items.length
    ? items.map((a) => `
      <button class="act-item" data-act="${esc(a.name)}" title="${esc(a.note || '')}">
        <span class="t">${esc(a.title)}</span>
        <span class="r risk-${esc(a.risk)}">${esc(a.kind)}</span>
      </button>`).join('')
    : '<div class="hint" style="padding:8px 10px">没有可用动作</div>';
  menu.classList.remove('hidden');
  menu.querySelectorAll('[data-act]').forEach((b) => {
    b.addEventListener('click', () => {
      menu.classList.add('hidden');
      runAction(b.dataset.act).catch((e) => toast(e.message));
    });
  });
}

async function runAction(name) {
  if (state.streaming) { toast('正在生成回答，稍等'); return; }
  if (!state.current) { await newSession(); if (!state.current) return; }
  toast('正在准备…', true);
  const out = await api(`/api/sessions/${state.current}/actions/${name}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ args: {} }),
  });
  if (out.status === 'pending') {
    toast('已提交审批，等待你确认', true);
  } else {
    toast(out.result && out.result.ok ? '已执行' : '执行失败，见会话里的收据', !!out.result?.ok);
  }
  await refreshChat();
}

async function loadApprovals() {
  if (!state.current) return;
  const d = await api(`/api/sessions/${state.current}/approvals`);
  const items = (d.items || []).filter((a) => a.status === 'pending' && !a.expired);
  const box = $('#messages');
  if (!box) return;
  items.forEach((a) => box.appendChild(approvalCard(a)));
  if (items.length) scrollBottom();
}

function approvalCard(a) {
  const wrap = document.createElement('div');
  wrap.className = 'approval';
  wrap.innerHTML = `
    <div class="bubble approval-card risk-${esc(a.risk)}">
      <div class="ap-head">
        <span class="ap-badge">需要你确认</span>
        <span class="ap-risk">${esc(a.risk)} · ${esc(a.kind)} · ${esc(a.created_at)}</span>
      </div>
      <div class="ap-title">${esc(a.title || a.action)}</div>
      <div class="ap-summary">${esc(a.summary)}</div>
      <details class="ap-preview"><summary>预览详情</summary><pre></pre></details>
      <div class="ap-actions">
        <button class="ghost" data-reject>拒绝</button>
        <button class="primary" data-approve>同意并执行</button>
        <span class="hint">${esc(a.expires_at)} 前有效</span>
      </div>
    </div>`;
  wrap.querySelector('pre').textContent = a.preview || '（无详情）';
  wrap.querySelector('[data-approve]')
    .addEventListener('click', () => decideApproval(a.id, 'approve', wrap));
  wrap.querySelector('[data-reject]')
    .addEventListener('click', () => decideApproval(a.id, 'reject', wrap));
  return wrap;
}

async function decideApproval(id, decision, node) {
  node.querySelectorAll('button').forEach((b) => { b.disabled = true; });
  try {
    await api(`/api/approvals/${id}/decide`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ decision }),
    });
    toast(decision === 'reject' ? '已拒绝' : '已执行', true);
    await refreshChat();
    refreshDraftPdf();
    loadContext().catch(() => { });
  } catch (e) {
    toast(`处理失败：${e.message}`);
    node.querySelectorAll('button').forEach((b) => { b.disabled = false; });
  }
}

async function refreshChat() {
  if (!state.current) return;
  const data = await api(`/api/sessions/${state.current}`);
  renderHeader(data.session.title, `${data.messages.length} 条消息`);
  renderMessages(data.messages);
  await loadApprovals();
}

function renderMessages(list) {
  const box = $('#messages');
  box.innerHTML = '';
  if (!list || !list.length) {
    box.innerHTML = `<div class="empty-state" id="chat-empty">
      <div class="big">◈</div>
      <p>从一个问题开始。每条回答都会标注命中的原文切片与页码，可展开核对。</p>
      <div class="samples">
        <button data-sample="有哪些文献讨论了这一研究问题？">有哪些文献讨论了这一研究问题？</button>
        <button data-sample="如何比较这些研究使用的方法？">如何比较这些研究使用的方法？</button>
        <button data-sample="目前这个领域存在哪些主要争议？">目前这个领域存在哪些主要争议？</button>
      </div></div>`;
    bindSamples();
    return;
  }
  list.forEach((m) => box.appendChild(messageNode(m.role, m.content, m.meta, m.at)));
  scrollBottom();
}

function bindSamples() {
  $$('.samples button').forEach((b) => {
    b.addEventListener('click', () => {
      if (b.dataset.mode) setMode(b.dataset.mode);
      $('#ask-q').value = b.dataset.sample;
      send();
    });
  });
}

/* ---------------- 发送 ---------------- */
async function send() {
  if (state.streaming) return;
  const question = $('#ask-q').value.trim();
  if (!question) { toast(state.mode === 'write' ? '先写一句要写什么' : '先写一个问题'); return; }
  if (state.mode === 'write') return sendWrite(question);

  if (!state.current) {
    await newSession();
    if (!state.current) return;
  }
  const topK = Math.max(1, Math.min(30, parseInt($('#ask-k').value || '8', 10)));
  const box = $('#messages');
  const empty = $('#chat-empty');
  if (empty) empty.remove();

  box.appendChild(messageNode('user', question, null, nowHM()));
  $('#ask-q').value = '';

  const wrap = document.createElement('div');
  wrap.className = 'msg assistant';
  wrap.innerHTML = `<div class="who">助手</div>
    <div class="bubble"><div class="content"></div>
    <div class="typing"><i></i><i></i><i></i> 检索并生成中…</div></div>`;
  box.appendChild(wrap);
  const contentEl = wrap.querySelector('.content');
  const typing = wrap.querySelector('.typing');
  scrollBottom();

  state.streaming = true;
  $('#ask-go').disabled = true;
  state.raw = '';
  let meta = null;

  try {
    const res = await fetch(`/api/sessions/${state.current}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, top_k: topK }),
    });
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const block = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        const ev = parseEvent(block);
        if (!ev) continue;
        if (ev.event === 'meta') {
          meta = ev.data;
          if (meta.hits && meta.hits.length) {
            typing.innerHTML = `已检索到 ${meta.hits.length} 个切片（${meta.elapsed_retrieve}s），生成中…`;
          }
        } else if (ev.event === 'token') {
          state.raw += ev.data.text || '';
          renderStream(contentEl, state.raw);
          scrollBottom();
        } else if (ev.event === 'done') {
          finalize();
          meta = Object.assign({}, meta, { elapsed: ev.data.elapsed, chars: ev.data.chars });
          typing.remove();
          const det = evidenceBlock(meta);
          if (det) wrap.querySelector('.bubble').appendChild(det);
          const m = document.createElement('div');
          m.className = 'meta';
          const bits = [`${ev.data.elapsed}s`, `${num(ev.data.chars)} 字`];
          if (ev.data.ctx) bits.push(ctxText(ev.data.ctx));
          m.textContent = bits.join(' · ');
          m.title = ctxTitle(ev.data.ctx);
          wrap.querySelector('.bubble').appendChild(m);
          refreshSessionsOnly();
          // 后台压缩在本轮结束后才开始：先刷一次看欠账，再等它跑完刷一次
          loadContext().catch(() => { });
          setTimeout(() => loadContext().catch(() => { }), 8000);
        } else if (ev.event === 'error') {
          typing.remove();
          const err = document.createElement('div');
          err.className = 'meta';
          err.style.color = 'var(--bad)';
          err.textContent = `出错：${ev.data.message || ''}`;
          wrap.querySelector('.bubble').appendChild(err);
        }
      }
    }
  } catch (e) {
    toast(`提问失败：${e.message}`);
    typing.remove();
  } finally {
    state.streaming = false;
    $('#ask-go').disabled = false;
    if (!meta) typing.remove();
    scrollBottom();
  }

  function finalize() {
    contentEl.innerHTML = mdRender(state.raw);
  }
}

async function sendWrite(instruction) {
  if (state.streaming) return;
  if (!instruction) { toast('先写一句要写什么'); return; }
  if (!state.current) {
    await newSession();
    if (!state.current) return;
  }

  const topK = Math.max(1, Math.min(12, parseInt($('#ask-k').value || '8', 10)));
  const box = $('#messages');
  const empty = $('#chat-empty');
  if (empty) empty.remove();

  box.appendChild(messageNode('user', instruction, null, nowHM()));
  $('#ask-q').value = '';

  const wrap = document.createElement('div');
  wrap.className = 'msg assistant';
  wrap.innerHTML = `<div class="who">助手 · 写稿</div>
    <div class="bubble">
      <div class="plan-line hidden"></div>
      <div class="content"></div>
      <div class="typing"><i></i><i></i><i></i> 选章并检索中…</div>
    </div>`;
  box.appendChild(wrap);
  const contentEl = wrap.querySelector('.content');
  const planEl = wrap.querySelector('.plan-line');
  const typing = wrap.querySelector('.typing');
  scrollBottom();

  state.streaming = true;
  $('#ask-go').disabled = true;
  let raw = '';
  let out = null;

  try {
    const res = await fetch(`/api/sessions/${state.current}/write`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ instruction, top_k: topK }),
    });
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const block = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        const ev = parseEvent(block);
        if (!ev) continue;
        if (ev.event === 'plan') {
          planEl.classList.remove('hidden');
          planEl.innerHTML = `目标 <b>${esc(ev.data.file)}</b> · `
            + `${esc(MODE_LABEL[ev.data.mode] || ev.data.mode)} · ${esc(ev.data.reason || '')}`
            + (ev.data.fallback ? ' <span style="color:var(--warn)">（工作区已回退）</span>' : '');
          typing.innerHTML = '检索文献切片…';
        } else if (ev.event === 'meta') {
          const n = (ev.data.hits || []).length;
          typing.innerHTML = `已取到 ${n} 个切片，写作中…`;
        } else if (ev.event === 'token') {
          raw += ev.data.text || '';
          contentEl.textContent = raw;
          scrollBottom();
        } else if (ev.event === 'done') {
          out = ev.data;
          if (ev.data.body) { raw = ev.data.body; contentEl.textContent = raw; }
        } else if (ev.event === 'error') {
          typing.remove();
          const err = document.createElement('div');
          err.className = 'meta';
          err.style.color = 'var(--bad)';
          err.textContent = `写稿失败：${ev.data.message || ''}`;
          wrap.querySelector('.bubble').appendChild(err);
        }
      }
    }
  } catch (e) {
    toast(`写稿失败：${e.message}`);
  } finally {
    state.streaming = false;
    $('#ask-go').disabled = false;
    typing.remove();
  }

  if (out) {
    contentEl.innerHTML = mdRender(raw);
    wrap.querySelector('.bubble').appendChild(draftCard(out));
    refreshSessionsOnly();
    refreshDraftPdf();
    loadContext().catch(() => { });
    if (out.status === 'pending') loadApprovals().catch(() => { });
  }
  scrollBottom();
}

/* 问答 / 写稿 模式 */
function setMode(mode) {
  state.mode = mode === 'write' ? 'write' : 'ask';
  $$('#mode-switch button').forEach((b) =>
    b.classList.toggle('active', b.dataset.mode === state.mode));
  const q = $('#ask-q');
  q.placeholder = state.mode === 'write'
    ? '写什么？例如「在第四章补充一小节识别策略」——会检索文献并写进 proposal/ 的 .tex'
    : '输入问题…（Ctrl+Enter 发送）';
  $('#ask-go').textContent = state.mode === 'write' ? '写稿' : '发送';
}

function parseEvent(block) {
  let event = 'message';
  const data = [];
  block.split('\n').forEach((line) => {
    if (line.startsWith('event:')) event = line.slice(6).trim();
    else if (line.startsWith('data:')) data.push(line.slice(5).trim());
  });
  if (!data.length) return null;
  try { return { event, data: JSON.parse(data.join('\n')) }; } catch (_) { return null; }
}

function nowHM() {
  const d = new Date();
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

async function refreshSessionsOnly() {
  try {
    const data = await api('/api/sessions');
    state.sessions = data.items || [];
    renderSessions();
    const cur = state.sessions.find((s) => s.id === state.current);
    if (cur) renderHeader(cur.title, `${cur.messages} 条消息`);
  } catch (_) { }
}

/* ---------------- 上下文压缩状态（harness） ---------------- */
const DIGEST_LABELS = { topics: '主题', entities: '文献/材料', constraints: '约束', open: '未决' };
const DIGEST_FIELDS = { topics: 'q', entities: 'name' };

async function loadContext() {
  if (!state.current) { hideCtx(); return null; }
  const c = await api(`/api/sessions/${state.current}/context`);
  state.ctx = c;
  renderCtxChip(c);
  if (!$('#ctx-panel').classList.contains('hidden')) renderCtxPanel(c);
  return c;
}

function hideCtx() {
  $('#ctx-chip').classList.add('hidden');
  $('#ctx-panel').classList.add('hidden');
}

function renderCtxChip(c) {
  const chip = $('#ctx-chip');
  if (!c || !c.turns) { chip.classList.add('hidden'); return; }
  chip.classList.remove('hidden');
  const used = (c.est_tokens / 1000).toFixed(1);
  const budget = Math.round(c.budget_tokens / 1000);
  const v = c.summary_version ? ` · 摘要 v${c.summary_version}` : '';
  chip.textContent = `上下文 ${c.turns} 轮${v} · ${used}k/${budget}k`;
  chip.classList.toggle('compressed', c.summary_version > 0);
  chip.classList.toggle('pending', c.gap_turns > 0);
  chip.title = `逐字 ${c.verbatim_turns}/${c.keep_turns ?? '?'} 轮 · 已压缩 ${c.covered_turns} 轮 · 欠账 ${c.gap_turns} 轮`
    + (c.model_ctx ? ` · 模型窗口 ${fmtTok(c.model_ctx)} tok` : '')
    + '\\n（预算只约束历史；模型窗口不参与裁剪）';
}

function renderCtxPanel(c) {
  const stat = (label, value) =>
    `<div class="stat">${esc(label)} <b>${esc(value)}</b></div>`;
  $('#ctx-stats').innerHTML = [
    stat('总轮次', c.turns),
    stat('已压缩', `${c.covered_turns} 轮`),
    stat('逐字', `${c.verbatim_turns} / ${c.keep_turns ?? '?'} 轮`),
    stat('欠账', `${c.gap_turns} 轮`),
    stat('历史 token', `${num(c.est_tokens)} / ${num(c.budget_tokens)}`),
    c.model_ctx ? stat('模型窗口', `${fmtTok(c.model_ctx)} tok`) : '',
    stat('摘要版本', c.summary_version ? `v${c.summary_version}` : '—'),
    stat('压缩耗时', c.latency_ms ? `${(c.latency_ms / 1000).toFixed(1)}s` : '—'),
    stat('状态', c.need_compress ? '待压缩'
      : (c.summary_version ? (c.fallback ? '已就绪（机械兜底）' : '已就绪') : '未触发')),
  ].join('');

  const d = c.digest || {};
  const rows = [];
  Object.keys(DIGEST_LABELS).forEach((key) => {
    (d[key] || []).forEach((it) => {
      const text = it[DIGEST_FIELDS[key] || 'text'] || '';
      if (!text) return;
      rows.push(`<div class="d-row"><span class="d-key">${esc(DIGEST_LABELS[key])}</span>${esc(text)}`
        + (it.turn ? `<span class="d-turn">第${esc(it.turn)}轮</span>` : '')
        + (it.note ? ` <span class="d-note">— ${esc(it.note)}</span>` : '') + '</div>');
    });
  });
  $('#ctx-digest').innerHTML = rows.join('')
    || '<span class="hint">还没有档案（会话太短，未触发压缩）</span>';
  $('#ctx-summary').textContent = c.summary
    || '还没有摘要（会话太短，未触发压缩）';
  $('#ctx-block').textContent = c.context_block
    || '（本轮 system 里没有压缩上下文）';
}

async function recompact() {
  if (!state.current) { toast('当前没有会话'); return; }
  const btn = $('#ctx-recompact');
  btn.disabled = true;
  btn.textContent = '压缩中…';
  try {
    const r = await api(`/api/sessions/${state.current}/recompact`, { method: 'POST' });
    if (r.compressed) {
      toast(`已重建摘要 v${r.version} · ${(r.latency_ms / 1000).toFixed(1)}s`, true);
    } else {
      toast(r.reason || '无需压缩', true);
    }
    await loadContext();
  } catch (e) {
    toast(`重建失败：${e.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = '重建摘要';
  }
}

/* ---------------- 数据视图 ---------------- */
async function loadOverview() {
  const o = await api('/api/overview');
  const cards = [
    ['论文', o.papers, 'papers 表'],
    ['切片', o.chunks, `Qdrant ${num(o.vector_points)} 点`],
    ['引用', o.citations.total, `已核证 ${o.citations.verified} / 待补 ${o.citations.todo}`],
    ['回答缓存', o.cache.rows, `累计命中 ${num(o.cache.hits)}`],
    ['抓取历史', o.history, 'fetch_attempts'],
    ['人工清单', o.manual, 'manual_queue'],
    ['运行', o.runs, 'runs'],
  ];
  $('#cards').innerHTML = cards.map(([label, value, sub]) => `
    <div class="card"><div class="label">${esc(label)}</div>
      <div class="value">${num(value)}</div><div class="sub">${esc(sub)}</div></div>`).join('');
  const entries = Object.entries(o.by_status || {});
  const max = Math.max(1, ...entries.map(([, v]) => v));
  $('#status-dist').innerHTML = entries.length
    ? entries.map(([k, v]) => `<div class="bar"><span>${esc(k)}</span>
        <em style="width:${Math.round((v / max) * 220)}px"></em>
        <span style="width:auto">${v}</span></div>`).join('')
    : '<span class="hint">暂无数据</span>';
}

async function loadPapers() {
  const q = encodeURIComponent($('#papers-q').value.trim());
  const status = encodeURIComponent($('#papers-status').value);
  const data = await api(`/api/papers?q=${q}&status=${status}&limit=300`);
  $('#papers-info').textContent = `共 ${num(data.total)} 篇`;
  $('#papers-body').innerHTML = data.items.map((p) => `
    <tr><td><div class="path">${esc(p.rel_path)}</div></td>
      <td class="num">${num(p.chunks)}</td>
      <td>${statusPill(p.status)}</td>
      <td class="mono">${esc(p.sha256)}</td>
      <td class="mono">${esc(p.ingested_at)}</td>
      <td><button class="ghost" data-pdf="${esc(p.rel_path)}" data-page="1">PDF</button></td></tr>`).join('')
    || emptyRow(6, '没有匹配的文献');
}

function statusPill(s) {
  const map = { ingested: ['ok', '已入库'], missing: ['warn', '已移走'],
                rejected: ['bad', '已拒收'], staged: ['warn', '待入库'] };
  const [cls, label] = map[s] || ['', s];
  return `<span class="pill ${cls}">${esc(label)}</span>`;
}

function emptyRow(cols, text) {
  return `<tr><td colspan="${cols}" class="hint">${esc(text)}</td></tr>`;
}

async function loadCitations() {
  const q = encodeURIComponent($('#cites-q').value.trim());
  const un = $('#cites-unverified').checked ? 'true' : 'false';
  const data = await api(`/api/citations?q=${q}&only_unverified=${un}&limit=300`);
  $('#cites-info').textContent = `共 ${num(data.total)} 条`;
  $('#cites-body').innerHTML = data.items.map((c) => {
    const pills = [];
    pills.push(c.verified ? '<span class="pill ok">已核证</span>'
                          : '<span class="pill warn">待核证</span>');
    if (c.auto) pills.push('<span class="pill">自动登记</span>');
    if (c.todo) pills.push(`<span class="pill bad">${esc(c.todo)}</span>`);
    return `<tr><td><div class="path">${esc(c.source)}</div></td>
      <td class="mono">${esc(c.intext)}</td>
      <td>${pills.join(' ')}</td>
      <td class="mono" title="${esc(c.gbt)}">${esc((c.gbt || '').slice(0, 110))}${(c.gbt || '').length > 110 ? '…' : ''}</td></tr>`;
  }).join('') || emptyRow(4, '没有匹配的引用');
}

async function loadRuns() {
  const data = await api('/api/runs?limit=30');
  $('#runs-body').innerHTML = data.items.map((r) => `
    <tr><td class="mono">${esc(r.created_at)}</td>
      <td>${esc(r.question)}</td>
      <td>${runPill(r.status)}</td>
      <td class="mono">${r.usage && r.usage.elapsed ? r.usage.elapsed + 's' : ''}</td>
      <td><button class="ghost" data-run="${esc(r.id)}">事件</button></td></tr>`).join('')
    || emptyRow(5, '还没有运行记录');
  $$('#runs-body button[data-run]').forEach((b) =>
    b.addEventListener('click', () => loadEvents(b.dataset.run)));
}

function runPill(s) {
  const map = { done: ['ok', '完成'], failed: ['bad', '失败'],
                running: ['warn', '进行中'], waiting_approval: ['warn', '待审批'] };
  const [cls, label] = map[s] || ['', s];
  return `<span class="pill ${cls}">${esc(label)}</span>`;
}

async function loadEvents(runId) {
  const data = await api(`/api/runs/${runId}/events`);
  $('#events-box').classList.remove('hidden');
  $('#events-run').textContent = runId.slice(0, 8);
  $('#events').innerHTML = data.items.map((e) => `
    <div class="ev"><b>#${e.seq} ${esc(e.type)}</b>
      <span>${esc(JSON.stringify(e.payload))}</span></div>`).join('')
    || '<span class="hint">无事件</span>';
}

/* ---------------- 视图切换 ---------------- */
const loaders = {
  overview: loadOverview,
  papers: loadPapers,
  citations: loadCitations,
  runs: loadRuns,
};

function switchView(name) {
  state.view = name;
  $$('.view').forEach((v) => v.classList.toggle('active', v.id === `view-${name}`));
  $$('.side-foot [data-view]').forEach((b) =>
    b.classList.toggle('active', b.dataset.view === name));
  if (loaders[name] && !state.loaded.has(name)) {
    state.loaded.add(name);
    loaders[name]().catch((e) => toast(e.message));
  }
}

/* ---------------- 绑定 ---------------- */
function bind() {
  $('#new-chat').addEventListener('click', () => newSession().catch((e) => toast(e.message)));
  $('#del-chat').addEventListener('click', async () => {
    if (!state.current) { toast('当前没有会话'); return; }
    if (!confirm('删除当前会话及其全部消息？')) return;
    try {
      await api(`/api/sessions/${state.current}`, { method: 'DELETE' });
      clearChat();
      await loadSessions();
    } catch (e) { toast(e.message); }
  });

  $$('.side-foot [data-view]').forEach((b) =>
    b.addEventListener('click', () => switchView(b.dataset.view)));
  $('#refresh-health').addEventListener('click', () => {
    loadHealth(); toast('已刷新状态');
  });

  $('#ask-go').addEventListener('click', () => send().catch((e) => toast(e.message)));
  $('#ask-q').addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') send();
  });
  $$('#mode-switch button').forEach((b) =>
    b.addEventListener('click', () => setMode(b.dataset.mode)));
  setMode('ask');

  $('#ctx-chip').addEventListener('click', async () => {
    const panel = $('#ctx-panel');
    if (panel.classList.toggle('hidden') === false) {
      try { renderCtxPanel(await loadContext()); } catch (e) { toast(e.message); }
    }
  });
  $('#ctx-close').addEventListener('click', () => $('#ctx-panel').classList.add('hidden'));
  $('#ctx-recompact').addEventListener('click', () => recompact());

  $('#act-btn').addEventListener('click', (ev) => {
    ev.stopPropagation();
    toggleActionMenu().catch((e) => toast(e.message));
  });
  document.addEventListener('click', (ev) => {
    const menu = $('#act-menu');
    if (menu && !menu.classList.contains('hidden') && !ev.target.closest('.act-wrap')) {
      menu.classList.add('hidden');
    }
  });

  $('#papers-refresh').addEventListener('click', () => loadPapers().catch((e) => toast(e.message)));
  $('#papers-q').addEventListener('input', debounce(() => loadPapers().catch((e) => toast(e.message)), 300));
  $('#papers-status').addEventListener('change', () => loadPapers().catch((e) => toast(e.message)));
  $('#cites-refresh').addEventListener('click', () => loadCitations().catch((e) => toast(e.message)));
  $('#cites-q').addEventListener('input', debounce(() => loadCitations().catch((e) => toast(e.message)), 300));
  $('#cites-unverified').addEventListener('change', () => loadCitations().catch((e) => toast(e.message)));
  $('#runs-refresh').addEventListener('click', () => loadRuns().catch((e) => toast(e.message)));

  bindSamples();
  bindPdfDelegation();
}

function debounce(fn, ms) {
  let t = null;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

/* ---------------- 启动 ---------------- */
bind();
loadHealth();
loadSessions(true).catch((e) => toast(e.message));
refreshDraftPdf();
setInterval(loadHealth, 30000);
