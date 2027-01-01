'use client';

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from 'react';

import { api, setAuthToken, TOKEN_KEY } from '@/lib/api';
import {
  clearUserCaches,
  readCachedUser,
  writeCachedUser,
} from '@/lib/clientCache';

const AuthContext = createContext(null);

/**
 * 登录态放在 root layout 外层；token 存 localStorage + 内存，
 * 用户资料/对话快照存在浏览器缓存中，用于首屏先渲染再后台校验。
 * 所有 API 客户端在 request 时从 lib/api 的模块变量取 token。
 */
export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [token, setToken] = useState('');
  const [loading, setLoading] = useState(true);
  const authEpochRef = useRef(0);

  const clear = useCallback(() => {
    authEpochRef.current += 1;
    setAuthToken('');
    setToken('');
    setUser(null);
    setLoading(false);
    if (typeof window !== 'undefined') {
      try {
        window.localStorage.removeItem(TOKEN_KEY);
      } catch {
        /* ignore */
      }
      clearUserCaches();
    }
  }, []);

  const apply = useCallback((nextToken, nextUser) => {
    // 换账号时不能留下上一个账号的对话快照。
    clearUserCaches();
    authEpochRef.current += 1;
    setAuthToken(nextToken);
    setToken(nextToken);
    setUser(nextUser);
    setLoading(false);
    if (typeof window !== 'undefined') {
      try {
        window.localStorage.setItem(TOKEN_KEY, nextToken);
      } catch {
        /* 隐私模式下仍允许本次会话使用内存 token */
      }
      writeCachedUser(nextUser);
    }
  }, []);

  useEffect(() => {
    let alive = true;
    const epoch = authEpochRef.current;
    const stored = (() => {
      if (typeof window === 'undefined') return '';
      try {
        return window.localStorage.getItem(TOKEN_KEY) || '';
      } catch {
        return '';
      }
    })();
    if (!stored) {
      clearUserCaches();
      setLoading(false);
      return () => {
        alive = false;
      };
    }
    setAuthToken(stored);
    const cachedUser = readCachedUser();
    if (cachedUser) {
      // 先用上次的用户信息撑起界面；下面仍会向服务端重新验证 token。
      setToken(stored);
      setUser(cachedUser);
      setLoading(false);
    }
    api
      .me()
      .then((data) => {
        if (!alive || epoch !== authEpochRef.current) return;
        setToken(stored);
        setUser(data.user);
        writeCachedUser(data.user);
      })
      .catch((error) => {
        if (!alive || epoch !== authEpochRef.current) return;
        if (error?.status === 401 || !cachedUser) {
          clear();
        }
        // 有缓存用户时，服务暂时不可达就保留缓存内容；
        // 后续请求失败会在对应页面显示错误，token 失效时由 401 清理。
      })
      .finally(() => {
        if (alive && epoch === authEpochRef.current) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [clear]);

  useEffect(() => {
    const onUnauthorized = () => {
      clear();
      setLoading(false);
    };
    window.addEventListener('resass:unauthorized', onUnauthorized);
    return () =>
      window.removeEventListener('resass:unauthorized', onUnauthorized);
  }, [clear]);

  const login = useCallback(async (username, password) => {
    const data = await api.login(username, password);
    apply(data.token, data.user);
    return data.user;
  }, [apply]);

  const register = useCallback(async (username, password, displayName) => {
    const data = await api.register(username, password, displayName);
    apply(data.token, data.user);
    return data.user;
  }, [apply]);

  const logout = useCallback(async () => {
    try {
      if (token) await api.logout();
    } catch {
      /* token 过期/网络失败也要清本地 */
    } finally {
      clear();
    }
  }, [token, clear]);

  return (
    <AuthContext.Provider
      value={{ user, token, loading, login, register, logout }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const value = useContext(AuthContext);
  if (!value) throw new Error('useAuth 必须在 AuthProvider 内使用');
  return value;
}
