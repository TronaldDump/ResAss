'use client';

import Icon from '@/components/Icon';

function formatCount(value) {
  const number = Number(value) || 0;
  return number.toLocaleString('zh-CN');
}

function Meta({ badge, warn = false, icon }) {
  return (
    <div className="message-meta hitl-meta">
      <span>ResAss</span>
      <span className={`hitl-badge${warn ? ' warn' : ''}`}>
        <Icon name={icon} size={13} />
        {badge}
      </span>
    </div>
  );
}

function SectionChoiceCard({ payload, onAnswer }) {
  const choices = Array.isArray(payload.choices) ? payload.choices : [];
  const canCancel = payload.allow_cancel !== false;
  return (
    <div className="message assistant hitl-message">
      <div className="avatar">R</div>
      <div className="message-body hitl-card">
        <Meta badge="需要你的选择" icon="help" />
        <h3 className="hitl-title">{payload.title || '请选择要修改的章节'}</h3>
        {payload.prompt ? (
          <p className="hitl-prompt">{payload.prompt}</p>
        ) : null}
        <div className="hitl-choices">
          {choices.map((item) => {
            const isTop = !item.path || item.path === item.title;
            return (
              <button
                type="button"
                className="hitl-choice"
                key={item.id}
                onClick={() => onAnswer({ section_id: item.id })}
              >
                <span className="hitl-choice-head">
                  <span className="hitl-choice-title">{item.title}</span>
                  <span className="hitl-choice-meta">
                    {item.children_count > 0
                      ? `含 ${item.children_count} 个子节 · `
                      : ''}
                    {formatCount(item.chars)} 字
                  </span>
                </span>
                {!isTop ? (
                  <span className="hitl-choice-path">{item.path}</span>
                ) : null}
                {item.preview ? (
                  <span className="hitl-choice-preview">{item.preview}</span>
                ) : null}
              </button>
            );
          })}
        </div>
        {canCancel ? (
          <div className="hitl-actions">
            <button
              type="button"
              className="btn small ghost"
              onClick={() => onAnswer({ cancelled: true })}
            >
              取消，暂不修改
            </button>
          </div>
        ) : null}
      </div>
    </div>
  );
}

function DeleteConfirmCard({ payload, onAnswer }) {
  const sections = Array.isArray(payload.sections) ? payload.sections : [];
  const canCancel = payload.allow_cancel !== false;
  return (
    <div className="message assistant hitl-message">
      <div className="avatar">R</div>
      <div className="message-body hitl-card hitl-danger-card">
        <Meta badge="需要你的确认" warn icon="alert" />
        <h3 className="hitl-title">
          {payload.title || '确认批量删除章节？'}
        </h3>
        <p className="hitl-prompt">
          {payload.summary || '这个操作会删除多个章节。'}
        </p>
        {sections.length > 0 ? (
          <ul className="hitl-section-list">
            {sections.map((item) => (
              <li key={item.id}>
                <span className="hitl-section-title">
                  {item.path || item.title}
                </span>
                <span className="hitl-section-meta">
                  {item.subtree_sections > 1
                    ? `${item.subtree_sections} 节 / `
                    : ''}
                  {formatCount(item.subtree_chars)} 字
                </span>
              </li>
            ))}
          </ul>
        ) : null}
        <p className="hitl-note">
          只有点击「{payload.confirm_label || '确认删除'}」后才会真正写入；
          取消不会改变文档。
        </p>
        <div className="hitl-actions">
          {canCancel ? (
            <button
              type="button"
              className="btn small ghost"
              onClick={() => onAnswer({ cancelled: true })}
            >
              取消
            </button>
          ) : null}
          <button
            type="button"
            className="btn small danger"
            onClick={() => onAnswer({ approved: true })}
          >
            <Icon name="trash" size={14} />
            {payload.confirm_label || '确认删除'}
          </button>
        </div>
      </div>
    </div>
  );
}

export default function HumanRequestCard({ request, onAnswer }) {
  if (!request) return null;
  const payload = request.payload || {};
  const kind = request.kind || payload.kind || '';
  if (kind === 'section_choice') {
    return (
      <SectionChoiceCard
        payload={payload}
        onAnswer={onAnswer}
      />
    );
  }
  if (kind === 'delete_confirm') {
    return <DeleteConfirmCard payload={payload} onAnswer={onAnswer} />;
  }
  return (
    <div className="message assistant hitl-message">
      <div className="avatar">R</div>
      <div className="message-body hitl-card">
        <Meta badge="需要你处理" warn icon="alert" />
        <h3 className="hitl-title">{payload.title || 'Agent 需要你的确认'}</h3>
        <p className="hitl-prompt">
          {payload.prompt || payload.summary || '请确认后继续。'}
        </p>
        <div className="hitl-actions">
          <button
            type="button"
            className="btn small ghost"
            onClick={() => onAnswer({ cancelled: true })}
          >
            取消
          </button>
        </div>
      </div>
    </div>
  );
}
