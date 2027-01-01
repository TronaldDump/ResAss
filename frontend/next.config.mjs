/** @type {import('next').NextConfig} */
const nextConfig = {
  // 前后端分离：前端可静态导出，交给 Nginx/任意静态服务器托管。
  output: 'export',
  trailingSlash: true,
  reactStrictMode: false,
  // 本地开发时不显示左下角的开发工具浮标，避免遮挡侧栏底部。
  devIndicators: false,
  images: { unoptimized: true },
};

export default nextConfig;
