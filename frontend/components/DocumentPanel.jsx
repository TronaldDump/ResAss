'use client';

import { useEffect, useState } from 'react';

import Icon from '@/components/Icon';
import Markdown from '@/components/Markdown';
import { formatDate } from '@/lib/format';

const DEFAULT_FILENAME = 'document.md';

function downloadMarkdown(data) {
  if (!data?.content?.trim()) return;
  const filename = data.filename?.trim() || DEFAULT_FILENAME;
  const blob = new Blob([data.content], {
    type: 'text/markdown;charset=utf-8',
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export default function DocumentPanel({
  data,
  loading = false,
  saving = false,
  error = '',
  chatBusy = false,
  onClose,
  onSave,
  onClearError,
}) {
  const enabled = Boolean(data?.enabled);
  const hasContent = Boolean(data?.content?.trim());
  const [editing, setEditing] = useState(false);
  const [goal, setGoal] = useState('');
  const [filename, setFilename] = useState(DEFAULT_FILENAME);
  const [localError, setLocalError] = useState('');

  useEffect(() => {
    if (editing) return;
    setGoal(data?.goal || '');
    setFilename(data?.filename || DEFAULT_FILENAME);
  }, [data?.session_id, data?.goal, data?.filename, editing]);

  useEffect(() => {
    const onKeyDown = (event) => {
      if (event.key !== 'Escape') return;
      const tag = event.target?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA') return;
      onClose?.();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onClose]);

  const changeGoal = (value) => {
    setGoal(value);
    if (localError) setLocalError('');
    onClearError?.();
  };

  const changeFilename = (value) => {
    setFilename(value);
    if (localError) setLocalError('');
    onClearError?.();
  };

  const startEditing = () => {
    setGoal(data?.goal || '');
    setFilename(data?.filename || DEFAULT_FILENAME);
    setLocalError('');
    onClearError?.();
    setEditing(true);
  };

  const cancelEditing = () => {
    setEditing(false);
    setLocalError('');
    onClearError?.();
  };

  const submit = async (event) => {
    event.preventDefault();
    if (saving || chatBusy) return;
    const nextGoal = goal.trim();
    if (!nextGoal) {
      setLocalError('请先说明这份文档最终要达成什么目标。');
      return;
    }
    setLocalError('');
    onClearError?.();
    const saved = await onSave({
      enabled: true,
      goal: nextGoal,
      filename: filename.trim(),
    });
    if (saved) setEditing(false);
  };

  const pause = async () => {
    if (saving || chatBusy) return;
    setLocalError('');
    onClearError?.();
    await onSave({ enabled: false });
  };

  const message = localError || error;
  const formVisible = !loading && (!data || !enabled || editing);

  return (
    <aside
      id="document-panel"
      className="doc-panel"
      aria-label="Markdown 文档"
    >
      <header className="doc-head">
        <div className="doc-heading">
          <div className="eyebrow">
            Markdown 文档{enabled ? ' · 实时预览' : ''}
          </div>
          <h2 title={data?.filename || DEFAULT_FILENAME}>
            {data?.filename || DEFAULT_FILENAME}
          </h2>
        </div>
        <button
          type="button"
          className="icon-btn"
          onClick={onClose}
          aria-label="关闭文档面板"
          title="关闭"
        >
          <Icon name="x" size={17} />
        </button>
      </header>

      {loading ? (
        <div className="doc-loading">正在读取文档…</div>
      ) : (
        <>
          {data && (
            <div className="doc-statusbar">
              <span className={`doc-status${enabled ? ' on' : ''}`}>
                <span className="doc-status-dot" aria-hidden="true" />
                {enabled
                  ? 'Agent 编辑已开启'
                  : data.exists
                    ? 'Agent 编辑已暂停'
                    : '文档尚未开启'}
              </span>
              <div className="doc-actions">
                <button
                  type="button"
                  className="btn small"
                  onClick={() => downloadMarkdown(data)}
                  disabled={!hasContent}
                  title={hasContent ? '下载当前 Markdown' : '文档还没有正文'}
                >
                  <Icon name="download" size={14} />
                  下载 .md
                </button>
                {enabled && !editing && (
                  <button
                    type="button"
                    className="btn small ghost"
                    onClick={pause}
                    disabled={saving || chatBusy}
                    title="暂停后 Agent 不再修改文档，正文会保留"
                  >
                    <Icon name="pause" size={14} />
                    {saving ? '保存中…' : '暂停编辑'}
                  </button>
                )}
              </div>
            </div>
          )}

          {message && (
            <div className="doc-error" role="alert">
              {message}
            </div>
          )}

          {formVisible && (
            <form className="doc-form" onSubmit={submit}>
              <div className="doc-form-title">
                {enabled ? '修改文档设置' : (data?.exists ? '重新开启文档' : '开启 Markdown 文档')}
              </div>
              <label className="doc-field">
                <span>最终文档目标</span>
                <textarea
                  value={goal}
                  onChange={(event) => changeGoal(event.target.value)}
                  placeholder="例如：围绕某个研究主题，整理一份包含研究背景、方法比较、局限与展望的文献综述。"
                  rows={4}
                  maxLength={2000}
                  disabled={saving || chatBusy}
                  required
                />
              </label>
              <label className="doc-field">
                <span>下载文件名</span>
                <input
                  value={filename}
                  onChange={(event) => changeFilename(event.target.value)}
                  placeholder={DEFAULT_FILENAME}
                  maxLength={120}
                  disabled={saving || chatBusy}
                />
              </label>
              <p className="doc-form-hint">
                开启后，Agent 会在你提出写作或修改要求时维护这份 Markdown；
                没有要求修改时不会擅自编辑。
              </p>
              <div className="doc-form-actions">
                {editing && (
                  <button
                    type="button"
                    className="btn small ghost"
                    onClick={cancelEditing}
                    disabled={saving}
                  >
                    取消
                  </button>
                )}
                <button
                  type="submit"
                  className="btn small primary"
                  disabled={saving || chatBusy}
                >
                  {saving
                    ? '保存中…'
                    : enabled
                      ? '保存设置'
                      : '开启文档'}
                </button>
              </div>
            </form>
          )}

          {enabled && !editing && (
            <section className="doc-goal">
              <div className="doc-goal-head">
                <span>最终目标</span>
                <button
                  type="button"
                  className="doc-text-btn"
                  onClick={startEditing}
                  disabled={saving || chatBusy}
                >
                  <Icon name="edit" size={13} />
                  修改
                </button>
              </div>
              <p>{data?.goal || '（尚未设置）'}</p>
            </section>
          )}

          <div className="doc-preview-head">
            <span>全文预览</span>
            {enabled && <span className="doc-live">实时更新</span>}
          </div>

          <div className="doc-preview-wrap">
            {!enabled && hasContent && (
              <div className="doc-paused-note">
                文档模式已暂停，Agent 不会修改正文；当前内容仍可预览和下载。
              </div>
            )}
            {hasContent ? (
              <div className="doc-preview">
                <Markdown>{data.content}</Markdown>
              </div>
            ) : enabled ? (
              <div className="doc-empty">
                <div className="doc-empty-icon" aria-hidden="true">
                  <Icon name="document" size={22} />
                </div>
                <h3>文档已开启</h3>
                <p>
                  在对话里告诉 Agent 你的要求，例如“先搭一个详细提纲”或
                  “把引言写出来”。每次成功编辑后，这里会立即显示新正文。
                </p>
              </div>
            ) : (
              <div className="doc-empty subdued">
                <p>还没有正文。填写最终目标并开启后，让 Agent 开始写。</p>
              </div>
            )}
          </div>

          {data && (
            <footer className="doc-foot">
              <span>v{data.revision || 0}</span>
              <span>{data.chars || 0} 字</span>
              {data.updated_at ? (
                <span>更新于 {formatDate(data.updated_at)}</span>
              ) : (
                <span>尚未写入</span>
              )}
            </footer>
          )}
        </>
      )}
    </aside>
  );
}
