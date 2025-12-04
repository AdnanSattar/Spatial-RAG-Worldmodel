import type { Metadata } from 'next'
import './globals.css'

export const metadata: Metadata = {
  title: 'Spatial-RAG World Model',
  description: 'Real-time latent world model visualization and rollout dashboard',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en">
      <body className="min-h-screen grid-bg">
        {children}
      </body>
    </html>
  )
}

