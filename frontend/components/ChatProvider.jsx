'use client';

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';

import { useAuth } from '@/components/AuthProvider';
import { api, askStream, resumeHumanStream } from '@/lib/api';
import {
  readActiveSessionId,
  readChatCache,
  saveActiveSessionId,
  writeChatCache,
} from '@/lib/clientCache';

const ChatContext = createContext(null);
const ChatStatusContext = createContext({ busy: false, currentId: '' });

/**
 * 对话状态放在根布局级 Provider 里，而不是放在 app/page.jsx。
 *
 * 原因：Next.js 切到 /library 或 /search 时页面组件会卸载；如果 SSE 循环和
 * messages 状态在页面组件里，正在生成的回答会随卸载一起丢掉。Provider 位于
 * root layout，跨路由不卸载，因此：
 *   - 切走再回来，messages/token/busy 都还在；
 *   - 后台继续读 SSE，完成后照常落库并更新状态；
 *   - 顶栏可以显示“生成中”提示。
 */
export function ChatProvider({ children }) {
  const { user } = useAuth();
  const userId = user?.id || '';
  const [initialCache] = useState(() =>
    userId ? readChatCache(userId) : null,
  );
  const [sessions, setSessions] = useState(initialCache?.sessions || []);
  const [currentId, setCurrentId] = useState(initialCache?.currentId || '');
  const [session, setSession] = useState(initialCache?.session || null);
  const [messages, setMessages] = useState(initialCache?.messages || []);
  const [question, setQuestion] = useState('');
  const [topK, setTopK] = useState(8);
  const [mode, setMode] = useState('auto');
  const [busy, setBusy] = useState(false);
  const [booting, setBooting] = useState(!initialCache);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [ctx, setCtx] = useState(null);
  const [showCtx, setShowCtx] = useState(false);
  const [compacting, setCompacting] = useState(false);
  const [doc, setDoc] = useState(null);
  const [docLoading, setDocLoading] = useState(false);
  const [docSaving, setDocSaving] = useState(false);
  const [docError, setDocError] = useState('');
  const [showDoc, setShowDoc] = useState(false);
  const [pendingHuman, setPendingHuman] = useState(null);
  const [humanLoading, setHumanLoading] = useState(false);

  const currentIdRef = useRef(initialCache?.currentId || '');
  const busyRef = useRef(false);
  const bootedRef = useRef(false);
  const bootingRef = useRef(false);
  const hasCacheRef = useRef(Boolean(initialCache));
  const interactionRef = useRef(0);
  const loadSeqRef = useRef(0);
  const showCtxRef = useRef(false);
  const docSeqRef = useRef(0);
  const humanSeqRef = useRef(0);
  const pendingHumanRef = useRef(null);

  useEffect(() => {
    currentIdRef.current = currentId;
  }, [currentId]);

  useEffect(() => {
    busyRef.current = busy;
  }, [busy]);

  useEffect(() => {
    showCtxRef.current = showCtx;
  }, [showCtx]);

  const updatePendingHuman = useCallback((request) => {
    pendingHumanRef.current = request || null;
    setPendingHuman(request || null);
  }, []);

  const fetchPendingHuman = useCallback(async (id) => {
    const seq = ++humanSeqRef.current;
    setHumanLoading(true);
    try {
      const data = await api.listHumanRequests(id);
      if (humanSeqRef.current !== seq || currentIdRef.current !== id) {
        return null;
      }
      const item = (data.items || [])[0] || null;
      updatePendingHuman(item);
      return item;
    } catch {
      if (humanSeqRef.current === seq
          && currentIdRef.current === id) {
        updatePendingHuman(null);
      }
      return null;
    } finally {
      if (humanSeqRef.current === seq) setHumanLoading(false);
    }
  }, [updatePendingHuman]);

  useEffect(() => {
    const id = currentId;
    if (!id) {
      docSeqRef.current += 1;
      setDoc(null);
      setDocLoading(false);
      setDocError('');
      return undefined;
    }
    const seq = ++docSeqRef.current;
    setDoc(null);
    setDocLoading(true);
    setDocError('');
    let active = true;
    api.getDocument(id)
      .then((data) => {
        if (!active || docSeqRef.current !== seq
            || currentIdRef.current !== id) return;
        setDoc(data);
      })
      .catch((err) => {
        if (!active || docSeqRef.current !== seq
            || currentIdRef.current !== id) return;
        setDoc(null);
        setDocError(err.message || String(err));
      })
      .finally(() => {
        if (!active || docSeqRef.current !== seq) return;
        setDocLoading(false);
      });
    return () => {
      active = false;
    };
  }, [currentId]);

  useEffect(() => {
    const id = currentId;
    if (!id) {
      humanSeqRef.current += 1;
      updatePendingHuman(null);
      setHumanLoading(false);
      return undefined;
    }
    fetchPendingHuman(id);
    return undefined;
  }, [currentId, fetchPendingHuman, updatePendingHuman]);

  useEffect(() => {
    if (!userId || busy) return;
    // 没有缓存也没有完成首轮启动时，不要写入空快照。
    if (!bootedRef.current && !hasCacheRef.current) return;
    const timer = setTimeout(() => {
      writeChatCache(userId, { sessions, currentId, session, messages });
    }, 350);
    return () => clearTimeout(timer);
  }, [userId, busy, sessions, currentId, session, messages]);

  const loadContext = useCallback(async (id) => {
    try {
      const data = await api.getContext(id);
      if (currentIdRef.current === id) setCtx(data);
    } catch {
      if (currentIdRef.current === id) setCtx(null);
    }
  }, []);

  const markInteraction = useCallback(() => {
    interactionRef.current += 1;
  }, []);

  const applySessionDetail = useCallback((id, detail) => {
    const changed = currentIdRef.current !== id;
    currentIdRef.current = id;
    setCurrentId(id);
    setSession(detail?.session || null);
    setMessages(detail?.messages || []);
    setError('');
    setNotice('');
    setCtx(null);
    if (changed) {
      setDoc(null);
      setDocError('');
      setDocLoading(true);
      humanSeqRef.current += 1;
      updatePendingHuman(null);
      setHumanLoading(true);
    }
    saveActiveSessionId(id);
  }, [updatePendingHuman]);

  const refreshSessions = useCallback(async () => {
    const data = await api.listSessions();
    const items = data.items || [];
    setSessions(items);
    const id = currentIdRef.current;
    if (id) {
      const mine = items.find((item) => item.id === id);
      if (mine) setSession((prev) => ({ ...(prev || {}), ...mine }));
    }
    return items;
  }, []);

  const loadSession = useCallback(async (id) => {
    const seq = ++loadSeqRef.current;
    const data = await api.getSession(id);
    // 快速切换会话时，只接受最后一次请求的结果。
    if (loadSeqRef.current !== seq) return false;
    applySessionDetail(id, data);
    return true;
  }, [applySessionDetail]);

  const ensureBooted = useCallback(async () => {
    if (bootedRef.current || bootingRef.current) return;
    bootingRef.current = true;
    if (!hasCacheRef.current) setBooting(true);
    const interactionAtStart = interactionRef.current;
    try {
      // 一次请求拿回会话列表和当前会话消息，替代原来的两级串行请求。
      const activeId = currentIdRef.current || readActiveSessionId();
      const data = await api.bootstrap(activeId);
      if (interactionRef.current !== interactionAtStart) {
        // 用户在后台校验期间已经自己切换/发消息，不能再用旧响应覆盖。
        bootedRef.current = true;
        return;
      }
      const items = data.items || [];
      if (!items.length) {
        const created = await api.createSession();
        if (interactionRef.current !== interactionAtStart) {
          bootedRef.current = true;
          return;
        }
        setSessions([created]);
        applySessionDetail(created.id, { session: created, messages: [] });
      } else {
        setSessions(items);
        const active = data.active;
        if (active?.session) {
          applySessionDetail(active.session.id, active);
        } else {
          // 防御异常响应：有列表但没给 active，就退回第一条。
          applySessionDetail(items[0].id, {
            session: items[0],
            messages: [],
          });
        }
      }
      bootedRef.current = true;
    } catch (err) {
      setError(err.message || String(err));
    } finally {
      bootingRef.current = false;
      setBooting(false);
    }
  }, [applySessionDetail]);

  const selectSession = useCallback(async (id) => {
    if (busyRef.current || id === currentIdRef.current) return;
    markInteraction();
    try {
      await loadSession(id);
    } catch (err) {
      setError(err.message || String(err));
    }
  }, [loadSession, markInteraction]);

  const createSession = useCallback(async () => {
    if (busyRef.current) return;
    markInteraction();
    loadSeqRef.current += 1;
    try {
      const created = await api.createSession();
      await refreshSessions();
      applySessionDetail(created.id, { session: created, messages: [] });
    } catch (err) {
      setError(err.message || String(err));
    }
  }, [refreshSessions, applySessionDetail, markInteraction]);

  const deleteSession = useCallback(async (target) => {
    if (busyRef.current) return;
    if (!window.confirm(`删除会话「${target.title || '新对话'}」及其全部消息？`)) {
      return;
    }
    markInteraction();
    loadSeqRef.current += 1;
    try {
      await api.deleteSession(target.id);
      const items = await refreshSessions();
      if (target.id === currentIdRef.current) {
        if (items.length) {
          await loadSession(items[0].id);
        } else {
          const created = await api.createSession();
          await refreshSessions();
          applySessionDetail(created.id, { session: created, messages: [] });
        }
      }
    } catch (err) {
      setError(err.message || String(err));
    }
  }, [refreshSessions, loadSession, applySessionDetail, markInteraction]);

  const consumeAssistantStream = useCallback(async ({
    sid,
    stream,
    assistantTempId,
    userTempId = null,
    streamMode,
  }) => {
    let draft = '';
    let draftFrame = 0;
    let sawDone = false;
    let human = null;

    const flushDraft = () => {
      draftFrame = 0;
      setMessages((prev) =>
        prev.map((message) =>
          message.id === assistantTempId
            ? {
                ...message,
                content: draft,
                meta: message.meta.agentStatus
                  ? { ...message.meta, agentStatus: '' }
                  : message.meta,
              }
            : message,
        ),
      );
    };
    const scheduleDraftFlush = () => {
      if (draftFrame) return;
      draftFrame = window.requestAnimationFrame(flushDraft);
    };
    const cancelDraftFlush = () => {
      if (!draftFrame) return;
      window.cancelAnimationFrame(draftFrame);
      draftFrame = 0;
    };

    try {
      for await (const event of stream) {
        if (event.event === 'meta') {
          const data = event.data || {};
          setMessages((prev) =>
            prev.map((message) => {
              if (userTempId && message.id === userTempId
                  && data.user_message_id) {
                return { ...message, id: data.user_message_id };
              }
              if (message.id === assistantTempId) {
                return {
                  ...message,
                  meta: {
                    ...message.meta,
                    hits: data.hits || [],
                    refs: data.refs || [],
                  },
                };
              }
              return message;
            }),
          );
        } else if (event.event === 'agent') {
          const payload = event.data || {};
          setMessages((prev) =>
            prev.map((message) => {
              if (message.id !== assistantTempId) return message;
              const meta = { ...message.meta };
              if (payload.phase === 'tool_result') {
                meta.agentStatus = '';
                meta.tools = [
                  ...(meta.tools || []),
                  {
                    tool: payload.tool,
                    label: payload.label,
                    summary: payload.summary,
                  },
                ];
              } else if (payload.phase === 'tool_call') {
                meta.agentStatus = `正在${payload.label || payload.tool}…`;
              } else if (payload.phase === 'thinking') {
                meta.agentStatus = payload.message || '正在判断是否需要检索…';
              } else if (payload.phase === 'fallback') {
                meta.agentStatus = payload.message || 'Agent 不可用，回退检索…';
              }
              return { ...message, meta };
            }),
          );
        } else if (event.event === 'token') {
          draft += event.data.text || '';
          scheduleDraftFlush();
        } else if (event.event === 'document') {
          if (event.data?.session_id === sid) {
            docSeqRef.current += 1;
            setDoc(event.data);
            setDocLoading(false);
            setDocError('');
          }
        } else if (event.event === 'human_required') {
          const request = event.data || null;
          if (!request?.request_id) {
            throw new Error('人工请求格式无效');
          }
          human = request;
          humanSeqRef.current += 1;
          updatePendingHuman(request);
          setHumanLoading(false);
          cancelDraftFlush();
          setMessages((prev) =>
            prev
              .filter((message) => message.id !== assistantTempId)
              .map((message) => (
                userTempId && message.id === userTempId
                  && request.user_message_id
                  ? { ...message, id: request.user_message_id }
                  : message
              )),
          );
        } else if (event.event === 'done') {
          sawDone = true;
          humanSeqRef.current += 1;
          updatePendingHuman(null);
          setHumanLoading(false);
          cancelDraftFlush();
          setMessages((prev) =>
            prev.map((message) =>
              message.id === assistantTempId
                ? {
                    ...message,
                    id: event.data.message_id,
                    content: event.data.answer || draft,
                    meta: {
                      hits: event.data.hits || [],
                      refs: event.data.refs || [],
                      ctx: event.data.ctx,
                      usage: event.data.usage,
                      tools: event.data.tools || message.meta.tools || [],
                      agentTrace: event.data.agent_trace || [],
                      agentStatus: '',
                      mode: event.data.mode || streamMode,
                      streaming: false,
                    },
                  }
                : message,
            ),
          );
        } else if (event.event === 'error') {
          throw new Error(event.data?.message || '生成失败');
        }
      }
    } finally {
      cancelDraftFlush();
    }
    if (!sawDone && !human) {
      throw new Error('连接提前结束，本轮没有收到最终结果');
    }
    return { sawDone, human };
  }, [updatePendingHuman]);

  const send = useCallback(async (override) => {
    const text = (override ?? question).trim();
    if (!text || busyRef.current || !currentIdRef.current) return;
    if (pendingHumanRef.current) {
      setError('请先处理上方的章节选择或删除确认');
      return;
    }
    markInteraction();
    loadSeqRef.current += 1;
    const sid = currentIdRef.current;
    const userTempId = `tmp-u-${Date.now()}`;
    const assistantTempId = `tmp-a-${Date.now()}`;

    busyRef.current = true;
    setBusy(true);
    setQuestion('');
    setError('');
    setNotice('');
    setMessages((prev) => [
      ...prev,
      { id: userTempId, role: 'user', content: text, meta: {} },
      {
        id: assistantTempId,
        role: 'assistant',
        content: '',
        meta: { streaming: true },
      },
    ]);

    try {
      await consumeAssistantStream({
        sid,
        assistantTempId,
        userTempId,
        streamMode: mode,
        stream: askStream(sid, {
          question: text,
          top_k: topK,
          mode,
        }),
      });
      await refreshSessions();
      // 上下文面板没打开时不主动拉完整上下文；头部统计用会话列表里的 ctx。
      if (showCtxRef.current) {
        await loadContext(sid);
      } else {
        setCtx(null);
      }
    } catch (err) {
      setError(err.message || String(err));
      // 后端可能已落用户消息/失败说明，重新拉取保持前后端一致。
      try {
        const data = await api.getSession(sid);
        if (currentIdRef.current === sid) {
          setMessages(data.messages || []);
          setSession(data.session);
        }
      } catch {
        /* ignore */
      }
      await fetchPendingHuman(sid);
    } finally {
      busyRef.current = false;
      setBusy(false);
      setMessages((prev) =>
        prev.map((message) =>
          message.id === assistantTempId
            ? {
                ...message,
                meta: {
                  ...message.meta,
                  streaming: false,
                  agentStatus: '',
                },
              }
            : message,
        ),
      );
    }
  }, [
    question,
    topK,
    mode,
    refreshSessions,
    loadContext,
    markInteraction,
    consumeAssistantStream,
    fetchPendingHuman,
  ]);

  const resumeHuman = useCallback(async (answer) => {
    const request = pendingHumanRef.current;
    const sid = currentIdRef.current;
    if (!request || !sid || busyRef.current) return;
    markInteraction();
    loadSeqRef.current += 1;
    const requestId = request.request_id;
    const assistantTempId = `tmp-a-${Date.now()}`;
    const initialStatus = answer?.cancelled
      ? '正在取消本次操作…'
      : request.kind === 'section_choice'
        ? '正在按你的选择继续…'
        : '正在按你的确认继续…';

    busyRef.current = true;
    setBusy(true);
    setError('');
    setNotice('');
    humanSeqRef.current += 1;
    updatePendingHuman(null);
    setHumanLoading(false);
    setMessages((prev) => [
      ...prev,
      {
        id: assistantTempId,
        role: 'assistant',
        content: '',
        meta: { streaming: true, agentStatus: initialStatus },
      },
    ]);

    try {
      await consumeAssistantStream({
        sid,
        assistantTempId,
        streamMode: mode,
        stream: resumeHumanStream(sid, requestId, answer),
      });
      await refreshSessions();
      if (showCtxRef.current) {
        await loadContext(sid);
      } else {
        setCtx(null);
      }
    } catch (err) {
      setError(err.message || String(err));
      try {
        const data = await api.getSession(sid);
        if (currentIdRef.current === sid) {
          setMessages(data.messages || []);
          setSession(data.session);
        }
      } catch {
        /* ignore */
      }
      await fetchPendingHuman(sid);
    } finally {
      busyRef.current = false;
      setBusy(false);
      setMessages((prev) =>
        prev.map((message) =>
          message.id === assistantTempId
            ? {
                ...message,
                meta: {
                  ...message.meta,
                  streaming: false,
                  agentStatus: '',
                },
              }
            : message,
        ),
      );
    }
  }, [
    mode,
    markInteraction,
    updatePendingHuman,
    consumeAssistantStream,
    refreshSessions,
    loadContext,
    fetchPendingHuman,
  ]);

  const recompact = useCallback(async () => {
    const sid = currentIdRef.current;
    if (!sid || compacting) return;
    markInteraction();
    loadSeqRef.current += 1;
    setCompacting(true);
    setNotice('');
    try {
      const result = await api.recompact(sid);
      if (result.compressed) {
        setNotice(
          `已重建摘要 v${result.version}（${result.turns} 轮，${
            result.fallback ? '机械兜底' : '模型压缩'
          }，${result.latency_ms}ms）`,
        );
      } else {
        setNotice(result.reason || '当前无需压缩');
      }
      await loadContext(sid);
      await refreshSessions();
    } catch (err) {
      setError(err.message || String(err));
    } finally {
      setCompacting(false);
    }
  }, [compacting, loadContext, refreshSessions, markInteraction]);

  const openContext = useCallback(async () => {
    const sid = currentIdRef.current;
    if (!sid) return;
    markInteraction();
    setShowCtx(true);
    if (!ctx) await loadContext(sid);
  }, [ctx, loadContext, markInteraction]);

  const closeContext = useCallback(() => setShowCtx(false), []);

  const saveDocumentConfig = useCallback(async (patch) => {
    const sid = currentIdRef.current;
    if (!sid) return null;
    const seq = ++docSeqRef.current;
    setDocSaving(true);
    setDocError('');
    try {
      const data = await api.updateDocument(sid, patch);
      if (docSeqRef.current === seq && currentIdRef.current === sid) {
        setDoc(data);
      }
      return data;
    } catch (err) {
      if (docSeqRef.current === seq && currentIdRef.current === sid) {
        setDocError(err.message || String(err));
      }
      return null;
    } finally {
      if (docSeqRef.current === seq) {
        setDocSaving(false);
        setDocLoading(false);
      }
    }
  }, []);

  const clearDocumentError = useCallback(() => setDocError(''), []);
  const toggleDocumentPanel = useCallback(
    () => setShowDoc((open) => !open),
    [],
  );
  const closeDocumentPanel = useCallback(() => setShowDoc(false), []);

  const tokenCount = ctx?.est_tokens ?? session?.ctx?.est_tokens ?? 0;
  const summaryVersion = ctx?.summary_version ?? session?.ctx?.summary_version ?? 0;

  const value = {
    sessions,
    currentId,
    session,
    messages,
    question,
    topK,
    mode,
    busy,
    booting,
    error,
    notice,
    ctx,
    showCtx,
    compacting,
    doc,
    docLoading,
    docSaving,
    docError,
    showDoc,
    pendingHuman,
    humanLoading,
    tokenCount,
    summaryVersion,
    setQuestion,
    setTopK,
    setMode,
    setError,
    setNotice,
    ensureBooted,
    selectSession,
    createSession,
    deleteSession,
    send,
    recompact,
    openContext,
    closeContext,
    saveDocumentConfig,
    clearDocumentError,
    toggleDocumentPanel,
    closeDocumentPanel,
    resumeHuman,
  };

  const status = useMemo(() => ({ busy, currentId }), [busy, currentId]);

  return (
    <ChatContext.Provider value={value}>
      <ChatStatusContext.Provider value={status}>
        {children}
      </ChatStatusContext.Provider>
    </ChatContext.Provider>
  );
}

export function useChat() {
  const value = useContext(ChatContext);
  if (!value) throw new Error('useChat 必须在 ChatProvider 内使用');
  return value;
}

export function useChatStatus() {
  return useContext(ChatStatusContext);
}
