'use client';

export default function Composer({
  value,
  onChange,
  onSend,
  busy,
  topK,
  onTopKChange,
  mode = 'auto',
  onModeChange,
  waitingForHuman = false,
  maxTopK = 30,
}) {
  const blocked = busy || waitingForHuman;
  const options = [4, 6, 8, 10, 12, 20, maxTopK]
    .filter((n, index, arr) => arr.indexOf(n) === index && n <= maxTopK)
    .sort((a, b) => a - b);

  return (
    <div className="composer">
      <textarea
        value={value}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            if (!blocked) onSend();
          }
        }}
        placeholder={
          waitingForHuman
            ? '请先处理上方的章节选择或删除确认，或点击取消。'
            : '问一个需要文献依据的问题，例如：这些研究主要使用了哪些方法？'
        }
        rows={3}
        disabled={blocked}
      />
      <div className="composer-bar">
        <label className="topk">
          模式
          <select
            value={mode}
            onChange={(event) => onModeChange?.(event.target.value)}
            disabled={blocked}
            title="自动：模型自己决定直接回答/检索/下载；仅检索：固定 RAG"
          >
            <option value="auto">自动 Agent</option>
            <option value="rag">仅检索</option>
          </select>
        </label>
        <label className="topk">
          切片上限
          <select
            value={topK}
            onChange={(event) => onTopKChange(Number(event.target.value))}
            disabled={blocked}
          >
            {options.map((n) => (
              <option value={n} key={n}>
                {n}
              </option>
            ))}
          </select>
        </label>
        <span className="composer-hint">Enter 发送 · Shift+Enter 换行</span>
        <button
          className="btn primary"
          type="button"
          onClick={onSend}
          disabled={blocked || !value.trim()}
        >
          {busy ? '生成中…' : waitingForHuman ? '等待确认' : '发送'}
        </button>
      </div>
    </div>
  );
}
