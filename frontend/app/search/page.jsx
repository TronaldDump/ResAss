'use client';

import { useState } from 'react';

import { api } from '@/lib/api';
import PdfLink from '@/components/PdfLink';
import { pageLabel } from '@/lib/format';

export default function SearchPage() {
  const [query, setQuery] = useState('');
  const [topK, setTopK] = useState(8);
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const submit = async (event) => {
    if (event) event.preventDefault();
    const text = query.trim();
    if (!text || busy) return;
    setBusy(true);
    setError('');
    setData(null);
    try {
      setData(await api.search(text, topK));
    } catch (err) {
      setError(err.message || String(err));
    } finally {
      setBusy(false);
    }
  };

  const trace = data?.retrieval || {};

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>向量库检索</h1>
          <p className="lede">
            只检索、不生成：走「向量 + 词法 + 子句」三路召回，RRF 融合后重排，
            再按篇覆盖与相对分选 k。适合快速确认库里有什么证据。
          </p>
        </div>
      </header>

      <form className="search-hero" onSubmit={submit}>
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="例如：research method comparison"
          autoFocus
        />
        <select
          value={topK}
          onChange={(event) => setTopK(Number(event.target.value))}
          aria-label="切片上限"
        >
          {[4, 6, 8, 10, 12, 20, 30].map((n) => (
            <option value={n} key={n}>
              取 {n} 条
            </option>
          ))}
        </select>
        <button className="btn primary" type="submit" disabled={busy || !query.trim()}>
          {busy ? '检索中…' : '检索'}
        </button>
      </form>

      {error && (
        <div className="banner error">
          <span>{error}</span>
          <button type="button" onClick={() => setError('')}>
            ×
          </button>
        </div>
      )}

      {data && (
        <>
          <div className="search-summary">
            <span className="pill">{data.hits.length} 个切片</span>
            <span className="pill">{data.refs.length} 篇文献</span>
            <span className="pill">{data.elapsed_ms} ms</span>
            {data.recent_hit && <span className="pill warn">命中近三年文献</span>}
          </div>

          {data.hits.length === 0 ? (
            <div className="empty-panel">
              没有命中切片。换一个更具体的术语，或确认论文已入库。
            </div>
          ) : (
            <div className="search-results">
              {data.hits.map((hit) => (
                <article className="result-card" key={`${hit.n}-${hit.source}`}>
                  <div className="result-head">
                    <span className="hit-index">#{hit.n}</span>
                    <span className="result-source" title={hit.source}>
                      {hit.source}
                    </span>
                    <span className="hit-page">{pageLabel(hit)}</span>
                    <span className="hit-score">相关度 {hit.score}</span>
                    <PdfLink name={hit.source} />
                  </div>
                  <p className="result-text">{hit.text || hit.head}</p>
                </article>
              ))}
            </div>
          )}

          {data.refs.length > 0 && (
            <section className="panel">
              <div className="panel-head">
                <h2>本次涉及文献</h2>
              </div>
              <div className="refs">
                {data.refs.map((ref) => (
                  <div className="ref" key={ref.source}>
                    <span className="ref-apa">{ref.apa || ref.source}</span>
                    <span className="ref-source">{ref.source}</span>
                  </div>
                ))}
              </div>
            </section>
          )}

          <details className="trace">
            <summary>检索轨迹（各路命中 / 融合 / 重排 / 选 k）</summary>
            <pre className="code-block">{JSON.stringify(trace, null, 2)}</pre>
          </details>
        </>
      )}
    </div>
  );
}
