'use client';

import PdfLink from '@/components/PdfLink';
import { pageLabel } from '@/lib/format';

export default function Evidence({ hits = [], refs = [] }) {
  if (!hits.length && !refs.length) return null;
  return (
    <details className="evidence">
      <summary>
        依据 · {hits.length} 个切片
        {refs.length ? ` / ${refs.length} 篇文献` : ''}
      </summary>
      <div className="evidence-body">
        {hits.map((hit) => (
          <div className="hit" key={`${hit.n}-${hit.source}-${hit.page}`}>
            <div className="hit-head">
              <span className="hit-index">#{hit.n}</span>
              <span className="hit-source" title={hit.source}>
                {hit.source}
              </span>
              <span className="hit-page">{pageLabel(hit)}</span>
              <span className="hit-score">相关度 {hit.score?.toFixed?.(3) ?? hit.score}</span>
              <PdfLink name={hit.source} />
            </div>
            <p className="hit-text">{hit.head || hit.text}</p>
          </div>
        ))}
        {refs.length > 0 && (
          <div className="refs">
            <div className="refs-title">本次涉及的文献</div>
            {refs.map((ref) => (
              <div className="ref" key={ref.source}>
                <span className="ref-apa">{ref.apa || ref.source}</span>
                <span className="ref-source">{ref.source}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </details>
  );
}
