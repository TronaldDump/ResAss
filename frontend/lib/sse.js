// 极简 SSE 客户端：fetch + ReadableStream，解析 event:/data: 两行。
// 不依赖 EventSource，因为提问是 POST 且要带 JSON body。
export async function* streamSSE(url, body, signal, headers = {}) {
  const res = await fetch(url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
      ...(headers || {}),
    },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) {
    if (res.status === 401 && typeof window !== 'undefined') {
      try {
        window.localStorage.removeItem('resass.token');
      } catch {
        /* ignore */
      }
      window.dispatchEvent(new Event('resass:unauthorized'));
    }
    let message = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      message =
        typeof data?.detail === 'string'
          ? data.detail
          : data?.detail?.message || JSON.stringify(data?.detail || data);
    } catch {
      try {
        message = (await res.text()) || message;
      } catch {
        /* ignore */
      }
    }
    throw new Error(message);
  }
  if (!res.body) throw new Error('浏览器不支持流式响应');

  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    buffer = buffer.replace(/\r\n/g, '\n');

    let index = buffer.indexOf('\n\n');
    while (index >= 0) {
      const chunk = buffer.slice(0, index);
      buffer = buffer.slice(index + 2);
      const parsed = parseChunk(chunk);
      if (parsed) yield parsed;
      index = buffer.indexOf('\n\n');
    }
  }
  const tail = parseChunk(buffer);
  if (tail) yield tail;
}

function parseChunk(chunk) {
  if (!chunk || !chunk.trim()) return null;
  let event = 'message';
  const dataLines = [];
  for (const raw of chunk.split('\n')) {
    const line = raw.trimEnd();
    if (line.startsWith('event:')) event = line.slice(6).trim();
    else if (line.startsWith('data:')) dataLines.push(line.slice(5).trimStart());
  }
  if (!dataLines.length) return null;
  const raw = dataLines.join('\n');
  try {
    return { event, data: JSON.parse(raw) };
  } catch {
    return { event, data: raw };
  }
}
