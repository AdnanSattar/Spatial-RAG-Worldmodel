/** @type {import('next').NextConfig} */
const nextConfig = {
  // Allow images from any domain for decoded frames
  images: {
    remotePatterns: [
      {
        protocol: "http",
        hostname: "localhost",
      },
    ],
  },
  // Environment variables
  env: {
    SPATIAL_RAG_BACKEND_URL:
      process.env.SPATIAL_RAG_BACKEND_URL || "http://localhost:8080",
  },
};

module.exports = nextConfig;
