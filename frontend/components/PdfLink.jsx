'use client';

import { useState } from 'react';

import { fetchPdfBlob } from '@/lib/api';

/**
 * PDF 需要 Authorization header，普通 <a href> 带不上 token。
 * 这里先用 fetch 取 blob，再在新窗口打开；避免把 token 放进 URL。
 */
export default function PdfLink({
  name,
  children = '原文 PDF',
  className = 'pdf-link',
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const open = async () => {
    if (busy) return;
    setBusy(true);
    setError('');
    const win = window.open('', '_blank');
    try {
      const blob = await fetchPdfBlob(name);
      const url = URL.createObjectURL(blob);
      if (win) win.location.href = url;
      else window.open(url, '_blank', 'noopener');
      window.setTimeout(() => URL.revokeObjectURL(url), 120000);
    } catch (err) {
      if (win) win.close();
      setError(err.message || String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <button
      type="button"
      className={className}
      onClick={open}
      disabled={busy}
      title={error || name}
    >
      {busy ? '打开中…' : children}
    </button>
  );
}
