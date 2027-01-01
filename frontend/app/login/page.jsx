'use client';

import { useState } from 'react';
import { useRouter } from 'next/navigation';

import { useAuth } from '@/components/AuthProvider';

export default function LoginPage() {
  const { login, register } = useAuth();
  const router = useRouter();
  const [mode, setMode] = useState('login');
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const submit = async (event) => {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      if (mode === 'login') {
        await login(username.trim(), password);
      } else {
        await register(username.trim(), password, displayName.trim());
      }
      router.replace('/');
    } catch (err) {
      setError(err.message || String(err));
    } finally {
      setBusy(false);
    }
  };

  const switchMode = (next) => {
    setMode(next);
    setError('');
  };

  return (
    <div className="auth-page">
      <section className="auth-hero">
        <div className="auth-mark">R</div>
        <div className="eyebrow">ResAss · Research Assistant</div>
        <h1>把论文库变成<br />你自己的研究上下文</h1>
        <p>
          每个账号拥有独立的论文目录、台账和 Qdrant collection。
          检索、问答、切片引用只在本账号的向量空间内进行。
        </p>
        <ul className="auth-points">
          <li>多轮对话 + 三层上下文压缩</li>
          <li>PDF 上传、清洗、切片、向量化</li>
          <li>向量 / 词法 / 子句多路召回</li>
          <li>管理员沿用现有共享论文库与切片</li>
        </ul>
      </section>

      <section className="auth-card">
        <div className="auth-tabs" aria-label="登录或注册">
          <button
            type="button"
            aria-pressed={mode === 'login'}
            className={mode === 'login' ? 'active' : ''}
            onClick={() => switchMode('login')}
          >
            登录
          </button>
          <button
            type="button"
            aria-pressed={mode === 'register'}
            className={mode === 'register' ? 'active' : ''}
            onClick={() => switchMode('register')}
          >
            注册
          </button>
        </div>

        <h2>{mode === 'login' ? '登录你的工作区' : '创建新账号'}</h2>
        <p className="muted small">
          {mode === 'login'
            ? '登录后只能看到自己的论文、向量与对话。'
            : '注册后会自动创建独立的论文目录和空向量集合。'}
        </p>

        <form onSubmit={submit}>
          <label className="field">
            <span>用户名</span>
            <input
              value={username}
              onChange={(event) => setUsername(event.target.value)}
              autoComplete="username"
              placeholder="3-32 位字母/数字/._-"
              required
            />
          </label>
          {mode === 'register' && (
            <label className="field">
              <span>显示名称（可选）</span>
              <input
                value={displayName}
                onChange={(event) => setDisplayName(event.target.value)}
                autoComplete="nickname"
                placeholder="例如：李明"
              />
            </label>
          )}
          <label className="field">
            <span>密码</span>
            <input
              type="password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
              placeholder={mode === 'register' ? '至少 8 位' : '请输入密码'}
              required
            />
          </label>

          {error && <div className="auth-error">{error}</div>}

          <button className="btn primary auth-submit" type="submit" disabled={busy}>
            {busy ? '处理中…' : mode === 'login' ? '登录' : '注册并登录'}
          </button>
        </form>

        <p className="auth-hint">
          首次部署会自动创建管理员 <code>admin</code>；初始密码写在
          <code> backend/data/initial_admin_password.txt</code>（仅本机，gitignore）。
        </p>
      </section>
    </div>
  );
}
