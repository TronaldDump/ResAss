'use client';

import Markdown from './Markdown';
import Evidence from './Evidence';
import { formatDate, formatTokens } from '@/lib/format';

export default function MessageBubble({ message }) {
  const isUser = message.role === 'user';
  const meta = message.meta || {};
  const streaming = Boolean(meta.streaming);
  const ctx = meta.ctx;

  if (isUser) {
    return (
      <div className="message user">
        <div className="bubble">{message.content}</div>
      </div>
    );
  }

  return (
    <div className="message assistant">
      <div className="avatar">R</div>
      <div className="message-body">
        <div className="message-meta">
          <span>ResAss</span>
          {message.created_at && <span>{formatDate(message.created_at)}</span>}
          {ctx && (
            <span className="ctx-chip">
              上下文 {formatTokens(ctx.est_tokens)} tok · 摘要 v{ctx.summary_version || 0}
            </span>
          )}
        </div>
        {meta.agentStatus && (
          <div className="agent-status">
            <span className="agent-dot" />
            {meta.agentStatus}
          </div>
        )}
        {meta.tools?.length > 0 && (
          <div className="agent-tools" aria-label="本轮工具调用">
            {meta.tools.map((item, index) => (
              <span className="agent-chip" key={`${item.tool}-${index}`}>
                <b>{item.label || item.tool}</b>
                {item.summary ? ` · ${item.summary}` : ''}
              </span>
            ))}
          </div>
        )}
        {message.content ? (
          <Markdown>{message.content}</Markdown>
        ) : (
          <div className="typing">
            <span />
            <span />
            <span />
          </div>
        )}
        {streaming && message.content ? <span className="cursor">▍</span> : null}
        {!streaming && <Evidence hits={meta.hits || []} refs={meta.refs || []} />}
        {meta.error && <div className="message-error">本轮未完成：{meta.error}</div>}
      </div>
    </div>
  );
}
