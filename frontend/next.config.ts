/** @type {import('next').NextConfig} */
const nextConfig = {
  // Allow fetching from the local FastAPI server
  async rewrites() {
    return [
      {
        source: '/api/lob/:path*',
        destination: 'http://localhost:8000/:path*',
      },
    ];
  },
};

export default nextConfig;
