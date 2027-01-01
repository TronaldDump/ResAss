/**
 * 未拿到登录用户/会话数据前的静态壳。
 *
 * 它不请求接口，首屏可以直接显示；真正的页面数据到达后再替换。
 */
export default function BootSkeleton() {
  return (
    <div
      className="boot-shell"
      role="status"
      aria-live="polite"
      aria-label="正在恢复工作区"
    >
      <header className="topbar boot-topbar" aria-hidden="true">
        <div className="brand">
          <span className="brand-mark">R</span>
          <span className="brand-copy">
            <strong>ResAss</strong>
            <small>AI 科研工作台</small>
          </span>
        </div>
        <div className="boot-nav">
          <span className="skeleton skeleton-pill" />
          <span className="skeleton skeleton-pill" />
          <span className="skeleton skeleton-pill short" />
        </div>
      </header>

      <main className="app-main" aria-hidden="true">
        <div className="chat-layout boot-layout">
          <aside className="sidebar boot-sidebar">
            <div className="sidebar-head">
              <h2>会话</h2>
              <span className="skeleton skeleton-button" />
            </div>
            <div className="boot-list">
              {[0, 1, 2, 3].map((item) => (
                <div className="boot-session" key={item}>
                  <span className="skeleton skeleton-line w60" />
                  <span className="skeleton skeleton-line w40" />
                </div>
              ))}
            </div>
          </aside>

          <section className="chat-main boot-main">
            <div className="chat-head">
              <div className="chat-title">
                <div className="eyebrow">当前会话</div>
                <span className="skeleton skeleton-title" />
              </div>
            </div>
            <div className="boot-messages">
              <div className="boot-row user">
                <span className="skeleton skeleton-bubble short" />
              </div>
              <div className="boot-row">
                <span className="skeleton skeleton-avatar" />
                <div className="skeleton skeleton-card">
                  <span className="skeleton skeleton-line w90" />
                  <span className="skeleton skeleton-line w80" />
                  <span className="skeleton skeleton-line w55" />
                </div>
              </div>
              <div className="boot-row user">
                <span className="skeleton skeleton-bubble" />
              </div>
              <div className="boot-row">
                <span className="skeleton skeleton-avatar" />
                <div className="skeleton skeleton-card">
                  <span className="skeleton skeleton-line w85" />
                  <span className="skeleton skeleton-line w70" />
                </div>
              </div>
            </div>
          </section>
        </div>
      </main>
    </div>
  );
}
