'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';

import { useAuth } from '@/components/AuthProvider';
import { useChatStatus } from '@/components/ChatProvider';
import Icon from '@/components/Icon';

const ITEMS = [
  { href: '/', label: '对话', hint: '多轮问答', icon: 'chat' },
  { href: '/library/', label: '文库', hint: '上传与入库', icon: 'library' },
  { href: '/search/', label: '检索', hint: '向量库搜索', icon: 'search' },
];

export default function Nav() {
  const pathname = usePathname() || '/';
  const { busy } = useChatStatus();
  const { user, logout } = useAuth();
  const displayName = user?.display_name || user?.username || '';

  return (
    <header className="topbar">
      <Link className="brand" href="/" aria-label="ResAss 工作区">
        <span className="brand-mark">R</span>
        <span className="brand-copy">
          <strong>ResAss</strong>
          <small>AI 科研工作台</small>
        </span>
      </Link>

      <nav className="topnav" aria-label="主导航">
        {ITEMS.map((item) => {
          const active =
            item.href === '/'
              ? pathname === '/'
              : pathname.startsWith(item.href.replace(/\/$/, ''));
          return (
            <Link
              key={item.href}
              href={item.href}
              className={`nav-link${active ? ' active' : ''}`}
              aria-current={active ? 'page' : undefined}
              title={item.hint}
            >
              <Icon name={item.icon} size={17} />
              <span>{item.label}</span>
            </Link>
          );
        })}
      </nav>

      <div className="topbar-actions">
        {busy && (
          <Link
            href="/"
            className="nav-busy"
            title="回答仍在后台生成，点击回到对话"
          >
            生成中…
          </Link>
        )}
        {user && (
          <div className="nav-user" title={user.username}>
            <span className="nav-avatar" aria-hidden="true">
              {displayName.trim().slice(0, 1).toUpperCase()}
            </span>
            <span className="nav-user-name">
              {displayName}
              {user.is_admin && displayName !== '管理员' ? (
                <em>管理员</em>
              ) : null}
            </span>
            <button type="button" className="nav-logout" onClick={logout}>
              退出
            </button>
          </div>
        )}
      </div>
    </header>
  );
}
