'use client';

import { useEffect } from 'react';

import Icon from '@/components/Icon';
import { formatTokens } from '@/lib/format';

function Stat({ label, value, hint }) {
  return (
    <div className="ctx-stat">
      <div className="ctx-stat-value">{value}</div>
      <div className="ctx-stat-label">{label}</div>
      {hint ? <div className="ctx-stat-hint">{hint}</div> : null}
    </div>
  );
}

export default function ContextPanel({ data, onClose, onRecompact, compacting }) {
  useEffect(() => {
    if (!data) return undefined;
    const onKeyDown = (event) => {
      if (event.key === 'Escape') onClose();
    };
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      document.body.style.overflow = previousOverflow;
    };
  }, [data, onClose]);

  if (!data) return null;
  return (
    <div className="modal-backdrop" onClick={onClose} role="presentation">
      <div
        className="modal ctx-modal"
        onClick={(event) => event.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-labelledby="ctx-title"
      >
        <div className="modal-head">
          <div>
            <div className="eyebrow">上下文</div>
            <h3 id="ctx-title">模型这一轮实际看到的历史</h3>
          </div>
          <button
            className="icon-btn"
            onClick={onClose}
            type="button"
            aria-label="关闭上下文"
            title="关闭"
            autoFocus
          >
            <Icon name="x" size={17} />
          </button>
        </div>

        <div className="ctx-stats">
          <Stat label="总轮数" value={data.turns} />
          <Stat label="逐字保留" value={`${data.verbatim_turns} 轮`} />
          <Stat label="已压缩" value={`${data.covered_turns} 轮`} />
          <Stat label="欠账" value={`${data.gap_turns} 轮`} hint="≥2 轮会折叠" />
          <Stat
            label="历史估算"
            value={`${formatTokens(data.est_tokens)} tok`}
            hint={`预算 ${formatTokens(data.budget_tokens)}`}
          />
          <Stat label="摘要版本" value={`v${data.summary_version}`} />
        </div>

        <div className="ctx-actions">
          <span className={`pill${data.need_compress ? ' warn' : ''}`}>
            {data.need_compress ? '有待压缩欠账' : '当前无需压缩'}
          </span>
          <button
            className="btn small"
            type="button"
            onClick={onRecompact}
            disabled={compacting}
          >
            {compacting ? '压缩中…' : '立即重建摘要'}
          </button>
        </div>

        <section className="ctx-section">
          <h4>L2 结构化档案</h4>
          <pre className="code-block">
            {JSON.stringify(data.digest || {}, null, 2)}
          </pre>
        </section>

        <section className="ctx-section">
          <h4>L1 摘要</h4>
          <pre className="code-block text-block">
            {data.summary || '（还没有摘要；旧轮次攒够 2 轮后后台折叠）'}
          </pre>
        </section>

        <section className="ctx-section">
          <h4>拼进 system 的完整上下文</h4>
          <pre className="code-block text-block">
            {data.context_block || '（本轮没有摘要/档案/欠账，只有逐字历史）'}
          </pre>
        </section>

        <p className="muted small">
          原始消息永不删除；压缩只决定喂给模型什么。最近 {data.keep_turns} 轮逐字保留。
        </p>
      </div>
    </div>
  );
}
