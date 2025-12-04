/**
 * API Route: Stream Rollout Proxy
 * 
 * Proxies SSE requests to the FastAPI backend for rollout streaming.
 * This allows the Next.js app to connect to backends on different origins.
 */

import { NextRequest } from 'next/server'

export const runtime = 'edge'

export async function GET(request: NextRequest) {
  const searchParams = request.nextUrl.searchParams
  const z = searchParams.get('z') || '[]'
  const horizon = searchParams.get('horizon') || '10'
  const decodeFrames = searchParams.get('decode_frames') || 'true'
  const useRetrieval = searchParams.get('use_retrieval') || 'true'

  // Backend URL from environment or default
  const backendUrl = process.env.SPATIAL_RAG_BACKEND_URL?.replace(/\/$/, '') || 'http://localhost:8080'
  
  const targetUrl = new URL(`${backendUrl}/stream-rollout`)
  targetUrl.searchParams.set('z', z)
  targetUrl.searchParams.set('horizon', horizon)
  targetUrl.searchParams.set('decode_frames', decodeFrames)
  targetUrl.searchParams.set('use_retrieval', useRetrieval)

  console.log(`[Proxy] Forwarding to: ${targetUrl.toString()}`)

  try {
    const backendResponse = await fetch(targetUrl.toString(), {
      headers: {
        'Accept': 'text/event-stream',
        'Cache-Control': 'no-cache',
      },
    })

    if (!backendResponse.ok) {
      const errorText = await backendResponse.text()
      return new Response(
        JSON.stringify({ error: errorText }),
        {
          status: backendResponse.status,
          headers: { 'Content-Type': 'application/json' },
        }
      )
    }

    // Check if we got a body
    if (!backendResponse.body) {
      return new Response(
        JSON.stringify({ error: 'No response body from backend' }),
        {
          status: 502,
          headers: { 'Content-Type': 'application/json' },
        }
      )
    }

    // Stream the response through
    const reader = backendResponse.body.getReader()
    
    const stream = new ReadableStream({
      async start(controller) {
        try {
          while (true) {
            const { done, value } = await reader.read()
            if (done) {
              controller.close()
              break
            }
            controller.enqueue(value)
          }
        } catch (error) {
          console.error('[Proxy] Stream error:', error)
          controller.error(error)
        }
      },
      cancel() {
        reader.cancel()
      },
    })

    return new Response(stream, {
      headers: {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache, no-transform',
        'Connection': 'keep-alive',
        'X-Accel-Buffering': 'no',
        'Access-Control-Allow-Origin': '*',
      },
    })
  } catch (error) {
    console.error('[Proxy] Fetch error:', error)
    return new Response(
      JSON.stringify({ error: `Backend connection failed: ${error}` }),
      {
        status: 502,
        headers: { 'Content-Type': 'application/json' },
      }
    )
  }
}

