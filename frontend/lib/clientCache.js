// 浏览器端首屏快照。
//
// 只缓存“上一次真实看到的内容”，用于刷新/重新打开页面时先显示，
// 随后由接口重新校验并覆盖；它不替代服务端数据。
// 所有按用户隔离的数据都带用户 id，退出登录时统一清理。

export const ACTIVE_SESSION_KEY = 'resass.activeSession';

const USER_CACHE_KEY = 'resass.user.v1';
const CHAT_CACHE_PREFIX = 'resass.chat.v1.';
const CHAT_CACHE_VERSION = 1;
const MAX_SESSIONS = 100;
const MAX_MESSAGES = 30;
const MAX_SERIALIZED_CHARS = 1_200_000;

function getStorage() {
  if (typeof window === 'undefined') return null;
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

function readJson(key, fallback) {
  const store = getStorage();
  if (!store) return fallback;
  try {
    const raw = store.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

function writeJson(key, value) {
  const store = getStorage();
  if (!store) return false;
  try {
    store.setItem(key, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}

function removeKey(key) {
  const store = getStorage();
  if (!store) return;
  try {
    store.removeItem(key);
  } catch {
    /* 隐私模式/存储被禁用时忽略 */
  }
}

function chatKey(userId) {
  return `${CHAT_CACHE_PREFIX}${userId}`;
}

// ---- 当前用户 -----------------------------------------------------------
export function readCachedUser() {
  const user = readJson(USER_CACHE_KEY, null);
  if (!user || typeof user !== 'object') return null;
  if (!user.id || !user.username) return null;
  return user;
}

export function writeCachedUser(user) {
  if (!user || !user.id || !user.username) return false;
  return writeJson(USER_CACHE_KEY, {
    id: user.id,
    username: user.username,
    display_name: user.display_name || user.username,
    is_admin: Boolean(user.is_admin),
  });
}

export function clearUserCaches() {
  removeKey(USER_CACHE_KEY);
  removeKey(ACTIVE_SESSION_KEY);

  const store = getStorage();
  if (!store) return;
  try {
    const keys = [];
    for (let i = 0; i < store.length; i += 1) {
      const key = store.key(i);
      if (key && key.startsWith(CHAT_CACHE_PREFIX)) keys.push(key);
    }
    keys.forEach((key) => store.removeItem(key));
  } catch {
    /* 清理失败不影响当前会话 */
  }
}

// ---- 当前会话标记 -------------------------------------------------------
export function readActiveSessionId() {
  const store = getStorage();
  if (!store) return '';
  try {
    return store.getItem(ACTIVE_SESSION_KEY) || '';
  } catch {
    return '';
  }
}

export function saveActiveSessionId(id) {
  const store = getStorage();
  if (!store || !id) return;
  try {
    store.setItem(ACTIVE_SESSION_KEY, String(id));
  } catch {
    /* 隐私模式/存储被禁用时忽略 */
  }
}

// ---- 会话/消息快照 ------------------------------------------------------
function cleanSessions(sessions) {
  if (!Array.isArray(sessions)) return [];
  return sessions
    .filter((item) => item && typeof item === 'object' && item.id)
    .slice(0, MAX_SESSIONS);
}

function cleanSession(session) {
  if (!session || typeof session !== 'object' || !session.id) return null;
  return session;
}

function cleanMeta(meta) {
  const source = meta && typeof meta === 'object' ? meta : {};
  const out = {};
  if (Array.isArray(source.hits)) out.hits = source.hits;
  if (Array.isArray(source.refs)) out.refs = source.refs;
  if (source.ctx && typeof source.ctx === 'object') out.ctx = source.ctx;
  if (Array.isArray(source.tools)) out.tools = source.tools;
  if (typeof source.mode === 'string') out.mode = source.mode;
  if (source.error) out.error = source.error;
  return out;
}

function cleanMessages(messages) {
  if (!Array.isArray(messages)) return [];
  const out = [];
  for (const message of messages) {
    if (!message || (message.role !== 'user' && message.role !== 'assistant')) {
      continue;
    }
    if (typeof message.content !== 'string' || !message.content) continue;
    // 正在流式生成的消息不写入快照，避免下次恢复出一个半截回答。
    if (message.meta?.streaming) continue;
    if (message.id === undefined || message.id === null) continue;
    out.push({
      id: message.id,
      role: message.role,
      content: message.content,
      meta: cleanMeta(message.meta),
      ...(message.created_at ? { created_at: message.created_at } : {}),
    });
  }
  return out.slice(-MAX_MESSAGES);
}

export function readChatCache(userId) {
  if (!userId) return null;
  const payload = readJson(chatKey(userId), null);
  if (
    !payload ||
    payload.version !== CHAT_CACHE_VERSION ||
    String(payload.userId) !== String(userId)
  ) {
    return null;
  }
  const sessions = cleanSessions(payload.sessions);
  const messages = cleanMessages(payload.messages);
  const session = cleanSession(payload.session);
  const currentId = typeof payload.currentId === 'string' ? payload.currentId : '';
  if (!sessions.length && !messages.length && !session) return null;
  return { sessions, currentId, session, messages };
}

export function writeChatCache(userId, snapshot) {
  if (!userId || !snapshot) return false;
  const sessions = cleanSessions(snapshot.sessions);
  const messages = cleanMessages(snapshot.messages);
  const session = cleanSession(snapshot.session);
  const currentId = typeof snapshot.currentId === 'string' ? snapshot.currentId : '';
  if (!sessions.length && !messages.length && !session) return false;

  const store = getStorage();
  if (!store) return false;
  const payload = {
    version: CHAT_CACHE_VERSION,
    userId: String(userId),
    savedAt: Date.now(),
    currentId,
    session,
    sessions,
    messages,
  };
  try {
    let serialized = JSON.stringify(payload);
    // 超过预算时优先丢弃较老的消息；会话列表保留，避免刷新后侧栏变空。
    while (serialized.length > MAX_SERIALIZED_CHARS && payload.messages.length > 4) {
      payload.messages = payload.messages.slice(2);
      serialized = JSON.stringify(payload);
    }
    if (serialized.length > MAX_SERIALIZED_CHARS) return false;
    store.setItem(chatKey(userId), serialized);
    return true;
  } catch {
    return false;
  }
}
