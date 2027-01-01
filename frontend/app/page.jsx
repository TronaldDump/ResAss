'use client';

import { useEffect, useRef } from 'react';

import Composer from '@/components/Composer';
import ContextPanel from '@/components/ContextPanel';
import DocumentPanel from '@/components/DocumentPanel';
import EmptyState from '@/components/EmptyState';
import HumanRequestCard from '@/components/HumanRequestCard';
import Icon from '@/components/Icon';
import MessageBubble from '@/components/MessageBubble';
import SessionList from '@/components/SessionList';
import { useChat } from '@/components/ChatProvider';
import { formatTokens } from '@/lib/format';

export default function ChatPage() {
  const {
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
  } = useChat();
  const bottomRef = useRef(null);

  // 状态在根布局的 ChatProvider 里；这里只负责首次进入时触发加载。
  useEffect(() => {
    ensureBooted();
  }, [ensureBooted]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, pendingHuman]);

  return (
    <div className={`chat-layout${showDoc ? ' with-document' : ''}`}>
      <SessionList
        sessions={sessions}
        currentId={currentId}
        onCreate={createSession}
        onSelect={selectSession}
        onDelete={deleteSession}
      />

      <section className="chat-main">
        <header className="chat-head">
          <div className="chat-title">
            <div className="eyebrow">当前会话</div>
            <h1>{session?.title?.trim() || '新对话'}</h1>
          </div>
          <div className="chat-head-actions">
            <button
              type="button"
              className={`btn small ghost doc-button${
                doc?.enabled ? ' is-on' : ''
              }${showDoc ? ' is-open' : ''}`}
              onClick={toggleDocumentPanel}
              disabled={!currentId}
              aria-expanded={showDoc}
              aria-controls="document-panel"
              title={showDoc ? '关闭 Markdown 文档面板' : '打开 Markdown 文档面板'}
            >
              <Icon name="document" size={16} />
              <span>文档</span>
              {doc?.enabled ? (
                <span className="doc-button-dot" aria-hidden="true" />
              ) : null}
            </button>
            <button
              type="button"
              className="btn small ghost"
              onClick={openContext}
              disabled={!currentId}
            >
              上下文 {formatTokens(tokenCount)} tok · 摘要 v{summaryVersion}
            </button>
          </div>
        </header>

        {error && (
          <div className="banner error">
            <span>{error}</span>
            <button type="button" onClick={() => setError('')}>
              ×
            </button>
          </div>
        )}
        {notice && (
          <div className="banner info">
            <span>{notice}</span>
            <button type="button" onClick={() => setNotice('')}>
              ×
            </button>
          </div>
        )}

        <div className="messages">
          {booting ? (
            <div className="loading">正在连接后端…</div>
          ) : messages.length === 0 ? (
            <EmptyState onPick={(sample) => setQuestion(sample)} />
          ) : (
            messages.map((message) => (
              <MessageBubble key={message.id} message={message} />
            ))
          )}
          {pendingHuman && (
            <HumanRequestCard
              request={pendingHuman}
              onAnswer={resumeHuman}
            />
          )}
          <div ref={bottomRef} />
        </div>

        <Composer
          value={question}
          onChange={setQuestion}
          onSend={() => send()}
          busy={busy}
          topK={topK}
          onTopKChange={setTopK}
          mode={mode}
          onModeChange={setMode}
          waitingForHuman={Boolean(pendingHuman)}
        />
      </section>

      {showDoc && (
        <DocumentPanel
          key={currentId}
          data={doc}
          loading={docLoading}
          saving={docSaving}
          error={docError}
          chatBusy={busy || Boolean(pendingHuman)}
          onClose={closeDocumentPanel}
          onSave={saveDocumentConfig}
          onClearError={clearDocumentError}
        />
      )}

      {showCtx && (
        <ContextPanel
          data={ctx}
          onClose={closeContext}
          onRecompact={recompact}
          compacting={compacting}
        />
      )}
    </div>
  );
}
