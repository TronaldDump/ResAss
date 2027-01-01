'use client';

import { useEffect } from 'react';
import { usePathname, useRouter } from 'next/navigation';

import { useAuth } from '@/components/AuthProvider';
import BootSkeleton from '@/components/BootSkeleton';
import { ChatProvider } from '@/components/ChatProvider';
import Nav from '@/components/Nav';

export default function AppShell({ children }) {
  const { user, loading } = useAuth();
  const pathname = usePathname() || '/';
  const isLogin = pathname === '/login' || pathname === '/login/';
  const router = useRouter();

  useEffect(() => {
    if (loading) return;
    if (!user && !isLogin) {
      router.replace('/login');
    } else if (user && isLogin) {
      router.replace('/');
    }
  }, [user, loading, isLogin, router]);

  // 登录页是公开静态内容：不等 /api/auth/me 返回就先显示表单。
  // 如果后台验证发现已经登录，再由上面的 effect 跳回工作区。
  if (isLogin) {
    if (user) return null;
    return <main className="auth-main">{children}</main>;
  }

  if (loading) return <BootSkeleton />;

  if (!user) return null;

  // key=user.id：切换账号时强制重挂载，旧账号的会话/流状态不会残留。
  return (
    <ChatProvider key={user.id}>
      <Nav />
      <main className="app-main">{children}</main>
    </ChatProvider>
  );
}
