'use client'

import React, { useEffect, useRef, useState, useCallback } from 'react'

interface RolloutFrame {
  step: number
  z: number[]
  png_b64?: string
}

interface LiveRolloutProps {
  latent: number[]
  horizon: number
  backendUrl: string
  onComplete?: () => void
}

export default function LiveRollout({
  latent,
  horizon,
  backendUrl,
  onComplete,
}: LiveRolloutProps) {
  const [frames, setFrames] = useState<RolloutFrame[]>([])
  const [status, setStatus] = useState<'connecting' | 'streaming' | 'complete' | 'error'>('connecting')
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const eventSourceRef = useRef<EventSource | null>(null)
  const containerRef = useRef<HTMLDivElement>(null)

  const cleanup = useCallback(() => {
    if (eventSourceRef.current) {
      eventSourceRef.current.close()
      eventSourceRef.current = null
    }
  }, [])

  useEffect(() => {
    // Reset state
    setFrames([])
    setStatus('connecting')
    setErrorMessage(null)

    // Build SSE URL
    const zParam = encodeURIComponent(JSON.stringify(latent))
    const url = `${backendUrl}/stream-rollout?z=${zParam}&horizon=${horizon}&decode_frames=true&use_retrieval=true`

    console.log('[LiveRollout] Connecting to:', url)

    const es = new EventSource(url)
    eventSourceRef.current = es

    es.onopen = () => {
      console.log('[LiveRollout] Connection opened')
      setStatus('streaming')
    }

    es.addEventListener('chunk', (event: MessageEvent) => {
      try {
        const data: RolloutFrame = JSON.parse(event.data)
        setFrames(prev => [...prev, data])
        
        // Auto-scroll to latest frame
        if (containerRef.current) {
          containerRef.current.scrollLeft = containerRef.current.scrollWidth
        }
      } catch (err) {
        console.error('[LiveRollout] Parse error:', err)
      }
    })

    es.addEventListener('done', (event: MessageEvent) => {
      console.log('[LiveRollout] Rollout complete')
      setStatus('complete')
      cleanup()
      onComplete?.()
    })

    es.addEventListener('error', (event: MessageEvent) => {
      try {
        const data = JSON.parse(event.data)
        setErrorMessage(data.error || 'Unknown error')
      } catch {
        setErrorMessage('Stream error')
      }
      setStatus('error')
      cleanup()
    })

    es.onerror = (err) => {
      console.error('[LiveRollout] EventSource error:', err)
      if (status === 'connecting') {
        setErrorMessage('Failed to connect to backend')
        setStatus('error')
      }
      cleanup()
    }

    return cleanup
  }, [latent, horizon, backendUrl, onComplete, cleanup])

  // Calculate latent stats for visualization
  const getLatentStats = (z: number[]) => {
    const mean = z.reduce((a, b) => a + b, 0) / z.length
    const min = Math.min(...z)
    const max = Math.max(...z)
    const std = Math.sqrt(z.reduce((acc, v) => acc + (v - mean) ** 2, 0) / z.length)
    return { mean, min, max, std }
  }

  return (
    <div className="space-y-4">
      {/* Status bar */}
      <div className="flex items-center justify-between text-sm">
        <div className="flex items-center gap-2">
          {status === 'connecting' && (
            <>
              <div className="w-2 h-2 rounded-full bg-yellow-400 animate-pulse" />
              <span className="text-yellow-400">Connecting...</span>
            </>
          )}
          {status === 'streaming' && (
            <>
              <div className="w-2 h-2 rounded-full bg-cyber-blue animate-pulse" />
              <span className="text-cyber-blue">Streaming frames...</span>
            </>
          )}
          {status === 'complete' && (
            <>
              <div className="w-2 h-2 rounded-full bg-cyber-green" />
              <span className="text-cyber-green">Complete</span>
            </>
          )}
          {status === 'error' && (
            <>
              <div className="w-2 h-2 rounded-full bg-red-400" />
              <span className="text-red-400">Error</span>
            </>
          )}
        </div>
        <span className="text-gray-400">
          {frames.length} / {horizon} frames
        </span>
      </div>

      {/* Progress bar */}
      <div className="h-1 bg-cyber-dark rounded-full overflow-hidden">
        <div
          className="h-full bg-gradient-to-r from-cyber-purple to-cyber-blue transition-all duration-300"
          style={{ width: `${(frames.length / horizon) * 100}%` }}
        />
      </div>

      {/* Error message */}
      {errorMessage && (
        <div className="bg-red-900/30 border border-red-500/50 rounded-lg p-3 text-red-300 text-sm">
          {errorMessage}
        </div>
      )}

      {/* Frames grid */}
      <div
        ref={containerRef}
        className="flex gap-4 overflow-x-auto pb-4 snap-x snap-mandatory"
        style={{ scrollBehavior: 'smooth' }}
      >
        {frames.map((frame, idx) => (
          <div
            key={idx}
            className="flex-shrink-0 snap-start frame-appear"
            style={{ animationDelay: `${idx * 50}ms` }}
          >
            <div className="gradient-border p-1">
              <div className="bg-cyber-dark rounded-lg overflow-hidden">
                {/* Frame image */}
                {frame.png_b64 ? (
                  <img
                    src={`data:image/png;base64,${frame.png_b64}`}
                    alt={`Step ${frame.step}`}
                    className="w-32 h-32 object-cover"
                  />
                ) : (
                  <div className="w-32 h-32 flex items-center justify-center bg-cyber-dark text-gray-500">
                    No frame
                  </div>
                )}
                
                {/* Frame info */}
                <div className="p-2 space-y-1">
                  <div className="flex justify-between items-center">
                    <span className="text-xs text-gray-500">Step</span>
                    <span className="text-sm font-mono text-cyber-blue">{frame.step}</span>
                  </div>
                  
                  {/* Latent mini-visualization */}
                  <div className="h-4 flex gap-px">
                    {frame.z.slice(0, 16).map((v, i) => (
                      <div
                        key={i}
                        className="flex-1 rounded-sm"
                        style={{
                          backgroundColor: v > 0 
                            ? `rgba(147, 51, 234, ${Math.min(Math.abs(v), 1)})` 
                            : `rgba(6, 182, 212, ${Math.min(Math.abs(v), 1)})`,
                        }}
                      />
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>
        ))}

        {/* Loading placeholder */}
        {status === 'streaming' && frames.length < horizon && (
          <div className="flex-shrink-0 w-32 h-48 rounded-lg border border-cyber-purple/30 border-dashed flex items-center justify-center">
            <div className="text-center text-gray-500 text-xs">
              <div className="w-6 h-6 border-2 border-cyber-purple/50 border-t-cyber-purple rounded-full animate-spin mx-auto mb-2" />
              Loading...
            </div>
          </div>
        )}
      </div>

      {/* Latent trajectory visualization */}
      {frames.length > 0 && (
        <div className="cyber-card p-4 mt-4">
          <h3 className="text-sm font-medium text-gray-400 mb-3">Latent Trajectory</h3>
          
          {/* Mini line chart of latent mean */}
          <div className="h-20 flex items-end gap-1">
            {frames.map((frame, idx) => {
              const stats = getLatentStats(frame.z)
              const height = ((stats.mean + 2) / 4) * 100 // Normalize assuming ~[-2, 2] range
              return (
                <div
                  key={idx}
                  className="flex-1 bg-gradient-to-t from-cyber-purple to-cyber-blue rounded-t transition-all duration-300"
                  style={{ height: `${Math.max(5, Math.min(100, height))}%` }}
                  title={`Step ${frame.step}: μ=${stats.mean.toFixed(3)}`}
                />
              )
            })}
          </div>
          
          {/* Stats */}
          {frames.length > 0 && (
            <div className="grid grid-cols-4 gap-4 mt-4 text-xs">
              <div>
                <div className="text-gray-500">Frames</div>
                <div className="text-cyber-blue font-mono">{frames.length}</div>
              </div>
              <div>
                <div className="text-gray-500">Z Dimension</div>
                <div className="text-cyber-purple font-mono">{frames[0]?.z.length || 0}</div>
              </div>
              <div>
                <div className="text-gray-500">Final Mean</div>
                <div className="text-cyber-green font-mono">
                  {frames.length > 0 
                    ? getLatentStats(frames[frames.length - 1].z).mean.toFixed(3) 
                    : '-'}
                </div>
              </div>
              <div>
                <div className="text-gray-500">Final Std</div>
                <div className="text-cyber-pink font-mono">
                  {frames.length > 0 
                    ? getLatentStats(frames[frames.length - 1].z).std.toFixed(3) 
                    : '-'}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

