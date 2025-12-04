'use client'

import React, { useState, useEffect } from 'react'
import LiveRollout from './components/LiveRollout'

type ConnectionStatus = 'disconnected' | 'connected' | 'error'

interface HealthStatus {
  status: string
  device: string
  models_loaded: boolean
  qdrant_connected: boolean
}

export default function Home() {
  const [latentJson, setLatentJson] = useState('')
  const [latent, setLatent] = useState<number[] | null>(null)
  const [horizon, setHorizon] = useState(20)
  const [isRunning, setIsRunning] = useState(false)
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>('disconnected')
  const [healthInfo, setHealthInfo] = useState<HealthStatus | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [backendUrl, setBackendUrl] = useState<string>('http://localhost:8080')

  // Set backend URL on client mount (avoid hydration mismatch)
  useEffect(() => {
    // Always use localhost for browser requests (can't resolve 'api' hostname)
    setBackendUrl('http://localhost:8080')
  }, [])

  const checkHealth = async () => {
    if (!backendUrl) return
    try {
      const res = await fetch(`${backendUrl}/health`)
      if (res.ok) {
        const data = await res.json()
        setHealthInfo(data)
        setConnectionStatus('connected')
        setError(null)
      } else {
        setConnectionStatus('error')
        setError('Backend returned error')
      }
    } catch (e) {
      setConnectionStatus('disconnected')
      setError('Cannot connect to backend')
    }
  }

  // Check backend health on mount and periodically
  useEffect(() => {
    if (backendUrl) {
      checkHealth()
      const interval = setInterval(checkHealth, 30000) // Check every 30s
      return () => clearInterval(interval)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendUrl])

  const generateRandomLatent = () => {
    // Generate a random latent vector (default z_dim=32)
    const zDim = 32
    const randomLatent = Array.from({ length: zDim }, () => 
      (Math.random() - 0.5) * 2
    )
    setLatentJson(JSON.stringify(randomLatent.map(v => Math.round(v * 1000) / 1000)))
  }

  const startRollout = () => {
    setError(null)
    try {
      const parsed = JSON.parse(latentJson)
      if (!Array.isArray(parsed) || parsed.length === 0) {
        setError('Invalid latent: must be a non-empty array')
        return
      }
      setLatent(parsed)
      setIsRunning(true)
    } catch (e) {
      setError('Invalid JSON format')
    }
  }

  const stopRollout = () => {
    setIsRunning(false)
  }

  const handleRolloutComplete = () => {
    setIsRunning(false)
  }

  return (
    <main className="min-h-screen p-8">
      {/* Header */}
      <header className="max-w-6xl mx-auto mb-12">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="font-display text-4xl font-bold bg-gradient-to-r from-cyber-purple via-cyber-blue to-cyber-pink bg-clip-text text-transparent">
              SPATIAL-RAG
            </h1>
            <p className="text-gray-400 mt-2 text-sm">
              Latent World Model · Real-time Rollout Visualization
            </p>
          </div>
          
          {/* Status indicator */}
          <div className="cyber-card px-4 py-3 flex items-center gap-3">
            <div className={`status-dot ${
              connectionStatus === 'connected' ? 'status-connected' :
              connectionStatus === 'error' ? 'status-disconnected' :
              'status-disconnected'
            }`} />
            <div className="text-sm">
              <div className={`font-medium ${
                connectionStatus === 'connected' ? 'text-cyber-green' :
                'text-red-400'
              }`}>
                {connectionStatus === 'connected' ? 'Connected' : 'Disconnected'}
              </div>
              {healthInfo && (
                <div className="text-gray-500 text-xs">
                  {healthInfo.device} · {healthInfo.models_loaded ? 'Models Ready' : 'Loading...'}
                </div>
              )}
            </div>
          </div>
        </div>
      </header>

      <div className="max-w-6xl mx-auto grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* Control Panel */}
        <div className="lg:col-span-1">
          <div className="cyber-card p-6 space-y-6">
            <h2 className="font-display text-lg text-cyber-blue flex items-center gap-2">
              <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.065 2.572c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.572 1.065c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.065-2.572c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z" />
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
              </svg>
              Control Panel
            </h2>

            {/* Latent Input */}
            <div className="space-y-2">
              <div className="flex justify-between items-center">
                <label className="text-sm text-gray-400">Initial Latent Vector (z)</label>
                <button
                  onClick={generateRandomLatent}
                  className="text-xs text-cyber-purple hover:text-cyber-pink transition-colors"
                >
                  Generate Random
                </button>
              </div>
              <textarea
                className="cyber-input w-full h-32 text-xs resize-none"
                placeholder='[0.1, -0.2, 0.5, ...] (JSON array)'
                value={latentJson}
                onChange={(e) => setLatentJson(e.target.value)}
                disabled={isRunning}
              />
            </div>

            {/* Horizon slider */}
            <div className="space-y-2">
              <div className="flex justify-between items-center">
                <label className="text-sm text-gray-400">Rollout Horizon</label>
                <span className="text-cyber-blue font-mono text-sm">{horizon} steps</span>
              </div>
              <input
                type="range"
                min="5"
                max="50"
                value={horizon}
                onChange={(e) => setHorizon(parseInt(e.target.value))}
                disabled={isRunning}
                className="w-full h-2 bg-cyber-dark rounded-lg appearance-none cursor-pointer accent-cyber-purple"
              />
            </div>

            {/* Error display */}
            {error && (
              <div className="bg-red-900/30 border border-red-500/50 rounded-lg p-3 text-red-300 text-sm">
                {error}
              </div>
            )}

            {/* Action buttons */}
            <div className="flex gap-4">
              {!isRunning ? (
                <button
                  onClick={startRollout}
                  disabled={connectionStatus !== 'connected' || !latentJson}
                  className="cyber-button flex-1 flex items-center justify-center gap-2"
                >
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M14.752 11.168l-3.197-2.132A1 1 0 0010 9.87v4.263a1 1 0 001.555.832l3.197-2.132a1 1 0 000-1.664z" />
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                  </svg>
                  Start Rollout
                </button>
              ) : (
                <button
                  onClick={stopRollout}
                  className="cyber-button flex-1 bg-gradient-to-r from-red-600 to-cyber-pink flex items-center justify-center gap-2"
                >
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 10a1 1 0 011-1h4a1 1 0 011 1v4a1 1 0 01-1 1h-4a1 1 0 01-1-1v-4z" />
                  </svg>
                  Stop
                </button>
              )}
            </div>

            {/* Backend info */}
            <div className="pt-4 border-t border-gray-700/50">
              <h3 className="text-xs font-medium text-gray-500 uppercase tracking-wider mb-3">
                Backend Status
              </h3>
              <div className="space-y-2 text-sm">
                <div className="flex justify-between">
                  <span className="text-gray-400">Endpoint</span>
                  <span className="text-gray-300 font-mono text-xs">{backendUrl}</span>
                </div>
                {healthInfo && (
                  <>
                    <div className="flex justify-between">
                      <span className="text-gray-400">Device</span>
                      <span className="text-cyber-blue">{healthInfo.device}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-gray-400">Qdrant</span>
                      <span className={healthInfo.qdrant_connected ? 'text-cyber-green' : 'text-gray-500'}>
                        {healthInfo.qdrant_connected ? 'Connected' : 'Offline'}
                      </span>
                    </div>
                  </>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Visualization Area */}
        <div className="lg:col-span-2">
          <div className="cyber-card p-6 min-h-[500px]">
            <h2 className="font-display text-lg text-cyber-blue flex items-center gap-2 mb-6">
              <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" />
              </svg>
              Predicted Frames
              {isRunning && (
                <span className="ml-auto flex items-center gap-2 text-sm">
                  <div className="status-dot status-streaming" />
                  <span className="text-cyber-blue">Streaming</span>
                </span>
              )}
            </h2>

            {latent && isRunning ? (
              <LiveRollout
                latent={latent}
                horizon={horizon}
                backendUrl={backendUrl}
                onComplete={handleRolloutComplete}
              />
            ) : (
              <div className="flex flex-col items-center justify-center h-80 text-gray-500">
                <svg className="w-16 h-16 mb-4 opacity-30" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1} d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" />
                </svg>
                <p className="text-center">
                  Enter a latent vector and click Start Rollout<br />
                  to visualize predicted future frames
                </p>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Footer */}
      <footer className="max-w-6xl mx-auto mt-12 text-center text-gray-600 text-sm">
        <p>Spatial-RAG World Model · Latent Dynamics Visualization</p>
      </footer>
    </main>
  )
}

