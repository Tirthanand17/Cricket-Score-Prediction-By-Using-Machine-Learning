import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  allowedDevOrigins: ["127.0.0.1", "localhost", "*.app.github.dev"],
  async rewrites() {
    const target = process.env.API_PROXY_TARGET?.trim();
    if (!target) {
      return [];
    }

    return [
      {
        source: "/v1/:path*",
        destination: `${target.replace(/\/$/, "")}/v1/:path*`,
      },
    ];
  },
};

export default nextConfig;
