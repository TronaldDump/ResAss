'use client';

import { useCallback, useEffect, useRef, useState } from 'react';

import { api } from '@/lib/api';
import PdfLink from '@/components/PdfLink';
import { formatBytes, formatTokens } from '@/lib/format';

function StatCard({ label, value, hint }) {
  return (
    <div className="stat-card">
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      {hint ? <div className="stat-hint">{hint}</div> : null}
    </div>
  );
}

function statusLabel(status) {
  return (
    {
      queued: '排队中',
      running: '入库中',
      succeeded: '已完成',
      failed: '失败',
    }[status] || status
  );
}

export default function LibraryPage() {
  const [papers, setPapers] = useState([]);
  const [stats, setStats] = useState(null);
  const [papersLoading, setPapersLoading] = useState(true);
  const [error, setError] = useState('');
  const [query, setQuery] = useState('');
  const [file, setFile] = useState(null);
  const [job, setJob] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [drag, setDrag] = useState(false);
  const fileInput = useRef(null);
  const papersSeq = useRef(0);

  const refreshPapers = useCallback(async () => {
    const seq = ++papersSeq.current;
    setPapersLoading(true);
    try {
      const paperData = await api.listPapers(query);
      if (papersSeq.current === seq) {
        setPapers(paperData.items || []);
      }
    } catch (err) {
      if (papersSeq.current === seq) setError(err.message || String(err));
    } finally {
      if (papersSeq.current === seq) setPapersLoading(false);
    }
  }, [query]);

  const refreshStats = useCallback(async () => {
    try {
      setStats(await api.stats());
    } catch (err) {
      setError(err.message || String(err));
    }
  }, []);

  const refreshAll = useCallback(async () => {
    await Promise.all([refreshPapers(), refreshStats()]);
  }, [refreshPapers, refreshStats]);

  useEffect(() => {
    refreshPapers();
  }, [refreshPapers]);

  useEffect(() => {
    // 统计/向量库状态不阻塞论文列表，单独加载。
    refreshStats();
  }, [refreshStats]);

  useEffect(() => {
    if (!job || job.status === 'succeeded' || job.status === 'failed') return;
    const timer = setInterval(async () => {
      try {
        const next = await api.getJob(job.id);
        setJob(next);
        if (next.status === 'succeeded' || next.status === 'failed') {
          await refreshAll();
        }
      } catch (err) {
        setError(err.message || String(err));
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [job, refreshAll]);

  const upload = async (selected) => {
    const candidate = selected || file;
    if (!candidate || uploading) return;
    setUploading(true);
    setError('');
    setJob(null);
    try {
      const created = await api.uploadPaper(candidate);
      setJob(created);
      setFile(null);
      if (fileInput.current) fileInput.current.value = '';
    } catch (err) {
      setError(err.message || String(err));
    } finally {
      setUploading(false);
    }
  };

  const onDrop = (event) => {
    event.preventDefault();
    setDrag(false);
    const dropped = event.dataTransfer.files?.[0];
    if (!dropped) return;
    setFile(dropped);
    upload(dropped);
  };

  const vector = stats?.vector;
  const llmMissing = stats && !stats.llm_configured;
  const embeddingMissing = stats && !stats.embedding_configured;
  const vectorWarning = stats && (!vector?.ok || llmMissing || embeddingMissing);

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>论文文库</h1>
          <p className="lede">
            上传 PDF 后走与 CLI 相同的入库链：PyMuPDF 清洗 → 800/100 切片 →
            DashScope Embedding → Qdrant，并更新台账。
          </p>
        </div>
        <button
          type="button"
          className="btn small ghost"
          onClick={() => refreshAll()}
        >
          刷新
        </button>
      </header>

      {(error || vectorWarning) && (
        <div className="banner error">
          <div>
            {error && <div>{error}</div>}
            {!vector?.ok && (
              <div>
                向量库未连接：{vector?.error || 'Qdrant 不可用'}。上传会失败，
                请先启动 Qdrant（默认 127.0.0.1:16333）。
              </div>
            )}
            {llmMissing && <div>未配置 DEEPSEEK_API_KEY：对话不可用。</div>}
            {embeddingMissing && (
              <div>未配置 DASHSCOPE_API_KEY：上传入库与检索不可用。</div>
            )}
          </div>
          <button type="button" onClick={() => setError('')}>
            ×
          </button>
        </div>
      )}

      <section className="stats-grid">
        <StatCard label="论文" value={stats?.papers ?? '—'} hint="台账内 PDF" />
        <StatCard
          label="切片"
          value={stats?.chunks ? formatTokens(stats.chunks) : '—'}
          hint="Qdrant 向量点"
        />
        <StatCard label="引用条目" value={stats?.citations ?? '—'} hint="paper_citations" />
        <StatCard label="用户资料" value={stats?.docs ?? '—'} hint="docs/ 索引文件" />
        <StatCard
          label="向量库"
          value={
            !stats
              ? '—'
              : vector?.points != null
                ? formatTokens(vector.points)
                : vector?.ok
                  ? '0'
                  : '离线'
          }
          hint={vector?.collection}
        />
        <StatCard label="会话" value={stats?.sessions ?? '—'} hint="本地对话" />
      </section>

      <section className="panel upload-panel">
        <div className="panel-head">
          <h2>上传论文</h2>
          <span className="muted small">
            单篇上限 {stats?.max_upload_mb ?? '—'} MB · 只接受 PDF
          </span>
        </div>
        <div
          className={`dropzone${drag ? ' drag' : ''}`}
          onDragOver={(event) => {
            event.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={onDrop}
        >
          <input
            ref={fileInput}
            type="file"
            accept="application/pdf,.pdf"
            onChange={(event) => setFile(event.target.files?.[0] || null)}
          />
          <div className="dropzone-icon">PDF</div>
          <div>
            <strong>{file ? file.name : '拖入 PDF，或点击选择文件'}</strong>
            <p className="muted small">
              上传后后台解析、切片、向量化；页面会轮询入库任务状态。
            </p>
          </div>
          <div className="dropzone-actions">
            <button
              type="button"
              className="btn small ghost"
              onClick={() => fileInput.current?.click()}
            >
              选择文件
            </button>
            <button
              type="button"
              className="btn primary"
              disabled={!file || uploading}
              onClick={() => upload()}
            >
              {uploading ? '上传中…' : '开始入库'}
            </button>
          </div>
        </div>

        {job && (
          <div className={`job-card ${job.status}`}>
            <div className="job-head">
              <span className={`pill ${job.status}`}>{statusLabel(job.status)}</span>
              <strong>{job.filename}</strong>
              <span className="muted small">{job.rel_path}</span>
            </div>
            <div className="job-message">{job.message}</div>
            {job.error && <div className="job-error">{job.error}</div>}
            {job.result?.chunks != null && (
              <div className="muted small">
                新增/更新切片：{job.result.chunks} · Qdrant 总点数：
                {job.result.count_after ?? '—'}
              </div>
            )}
          </div>
        )}
      </section>

      <section className="panel">
        <div className="panel-head">
          <h2>库内论文</h2>
          <input
            className="search-input"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="按文件名过滤…"
          />
        </div>
        {papersLoading ? (
          <div className="loading">加载台账…</div>
        ) : papers.length === 0 ? (
          <div className="empty-panel">还没有论文。先上传一篇 PDF 试试。</div>
        ) : (
          <div className="table-wrap">
            <table className="paper-table">
              <thead>
                <tr>
                  <th>文件</th>
                  <th>切片</th>
                  <th>入库时间</th>
                  <th>大小</th>
                  <th>PDF</th>
                </tr>
              </thead>
              <tbody>
                {papers.map((paper) => (
                  <tr key={paper.source}>
                    <td>
                      <span className="paper-name" title={paper.source}>
                        {paper.source}
                      </span>
                      <span className="paper-sha">sha {paper.sha256}</span>
                    </td>
                    <td>{paper.chunks}</td>
                    <td className="nowrap">{paper.ingested_at || '—'}</td>
                    <td className="nowrap">
                      {paper.size != null ? formatBytes(paper.size) : '—'}
                    </td>
                    <td>
                      <PdfLink name={paper.source}>打开</PdfLink>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
