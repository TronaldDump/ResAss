'use client';

import Icon from '@/components/Icon';
import { formatDate, formatTokens } from '@/lib/format';

export default function SessionList({
  sessions,
  currentId,
  onCreate,
  onSelect,
  onDelete,
}) {
  return (
    <aside className="sidebar">
      <div className="sidebar-head">
        <h2>会话</h2>
        <button
          className="btn primary small new-chat"
          onClick={onCreate}
          type="button"
        >
          <Icon name="plus" size={15} />
          新对话
        </button>
      </div>
      <div className="session-list">
        {sessions.length === 0 && (
          <p className="sidebar-empty">还没有会话，点“新对话”开始。</p>
        )}
        {sessions.map((session) => {
          const active = session.id === currentId;
          const title = session.title?.trim() || '新对话';
          const tokens = session.ctx?.est_tokens;
          return (
            <div
              key={session.id}
              className={`session-item${active ? ' active' : ''}`}
              onClick={() => onSelect(session.id)}
              role="button"
              tabIndex={0}
              aria-current={active ? 'true' : undefined}
              onKeyDown={(event) => {
                if (event.key === 'Enter' || event.key === ' ') {
                  onSelect(session.id);
                }
              }}
            >
              <div className="session-main">
                <div className="session-title">{title}</div>
                <div className="session-sub">
                  {session.messages || 0} 条消息
                  {tokens ? ` · ${formatTokens(tokens)} tok` : ''}
                  {session.updated_at ? ` · ${formatDate(session.updated_at)}` : ''}
                </div>
              </div>
              <button
                type="button"
                className="icon-btn session-delete"
                title="删除会话"
                aria-label={`删除会话「${title}」`}
                onClick={(event) => {
                  event.stopPropagation();
                  onDelete(session);
                }}
              >
                <Icon name="trash" size={15} />
              </button>
            </div>
          );
        })}
      </div>
      <div className="sidebar-foot">
        <span>上下文 = 最近逐字 + 旧轮摘要 + 结构化档案</span>
      </div>
    </aside>
  );
}
