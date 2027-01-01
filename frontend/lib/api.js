// 前端唯一的后端入口：所有请求都集中在这里，页面不直接拼 URL。
import { streamSSE } from './sse';

export const API_BASE = (
  process.env.NEXT_PUBLIC_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/+$/, '');

export const TOKEN_KEY = 'resass.token';
let authToken = '';

export function setAuthToken(token) {
  authToken = token || '';
}

export function getAuthToken() {
  return authToken;
}

function authHeaders() {
  return authToken ? { Authorization: `Bearer ${authToken}` } : {};
}

function onUnauthorized() {
  authToken = '';
  if (typeof window !== 'undefined') {
    try {
      window.localStorage.removeItem(TOKEN_KEY);
    } catch {
      /* ignore */
    }
    window.dispatchEvent(new Event('resass:unauthorized'));
  }
}

export class ApiError extends Error {
  constructor(message, status = 0, payload = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.payload = payload;
  }
}

async function errorMessage(res) {
  const text = await res.text();
  try {
    const data = JSON.parse(text);
    const detail = data?.detail;
    if (typeof detail === 'string') return detail;
    if (detail && typeof detail === 'object') {
      return detail.message || JSON.stringify(detail);
    }
    return JSON.stringify(data);
  } catch {
    return text || `HTTP ${res.status}`;
  }
}

async function request(path, { method = 'GET', body, headers } = {}) {
  const init = {
    method,
    headers: { ...authHeaders(), ...(headers || {}) },
  };
  if (body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    if (res.status === 401) onUnauthorized();
    throw new ApiError(await errorMessage(res), res.status);
  }
  if (res.status === 204) return null;
  return res.json();
}

export const api = {
  // ---- 认证 ----
  login: (username, password) =>
    request('/api/auth/login', {
      method: 'POST',
      body: { username, password },
    }),
  register: (username, password, displayName = '') =>
    request('/api/auth/register', {
      method: 'POST',
      body: {
        username,
        password,
        display_name: displayName,
      },
    }),
  me: () => request('/api/auth/me'),
  logout: () => request('/api/auth/logout', { method: 'POST' }),

  // ---- 系统 ----
  health: () => request('/api/health'),
  stats: () => request('/api/stats'),
  publicConfig: () => request('/api/config'),

  // ---- 会话 ----
  bootstrap: (activeId = '') =>
    request(
      `/api/sessions/bootstrap${
        activeId ? `?active_id=${encodeURIComponent(activeId)}` : ''
      }`,
    ),
  listSessions: (limit = 100) => request(`/api/sessions?limit=${limit}`),
  createSession: (title = '') =>
    request('/api/sessions', { method: 'POST', body: { title } }),
  getSession: (id) => request(`/api/sessions/${encodeURIComponent(id)}`),
  renameSession: (id, title) =>
    request(`/api/sessions/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: { title },
    }),
  deleteSession: (id) =>
    request(`/api/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  getContext: (id) =>
    request(`/api/sessions/${encodeURIComponent(id)}/context`),
  recompact: (id) =>
    request(`/api/sessions/${encodeURIComponent(id)}/recompact`, {
      method: 'POST',
    }),
  getDocument: (id) =>
    request(`/api/sessions/${encodeURIComponent(id)}/document`),
  updateDocument: (id, body) =>
    request(`/api/sessions/${encodeURIComponent(id)}/document`, {
      method: 'PUT',
      body,
    }),
  listHumanRequests: (id, status = 'pending') =>
    request(
      `/api/sessions/${encodeURIComponent(id)}/human-requests` +
        `?status=${encodeURIComponent(status)}`,
    ),

  // ---- 检索 ----
  search: (query, topK = 8) =>
    request('/api/search', {
      method: 'POST',
      body: { query, top_k: topK },
    }),

  // ---- 论文 ----
  listPapers: (q = '') =>
    request(`/api/papers${q ? `?q=${encodeURIComponent(q)}` : ''}`),
  uploadPaper: async (file) => {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`${API_BASE}/api/papers/upload`, {
      method: 'POST',
      headers: authHeaders(),
      body: form,
    });
    if (!res.ok) {
      if (res.status === 401) onUnauthorized();
      throw new ApiError(await errorMessage(res), res.status);
    }
    return res.json();
  },
  getJob: (id) => request(`/api/papers/jobs/${encodeURIComponent(id)}`),
  listJobs: () => request('/api/papers/jobs'),
};

export function askStream(sessionId, body, signal) {
  return streamSSE(
    `${API_BASE}/api/sessions/${encodeURIComponent(sessionId)}/ask`,
    body,
    signal,
    authHeaders(),
  );
}

export function resumeHumanStream(
  sessionId,
  requestId,
  answer,
  signal,
) {
  return streamSSE(
    `${API_BASE}/api/sessions/${encodeURIComponent(sessionId)}` +
      `/human-requests/${encodeURIComponent(requestId)}/resume`,
    { answer },
    signal,
    authHeaders(),
  );
}

export function pdfUrl(name) {
  return `${API_BASE}/api/papers/pdf?name=${encodeURIComponent(name)}`;
}

export async function fetchPdfBlob(name) {
  const res = await fetch(pdfUrl(name), { headers: authHeaders() });
  if (!res.ok) {
    if (res.status === 401) onUnauthorized();
    throw new ApiError(await errorMessage(res), res.status);
  }
  return res.blob();
}
