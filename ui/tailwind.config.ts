import type { Config } from 'tailwindcss'

const config: Config = {
  content: [
    './pages/**/*.{js,ts,jsx,tsx,mdx}',
    './components/**/*.{js,ts,jsx,tsx,mdx}',
    './app/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      colors: {
        // Cyberpunk-inspired palette
        'cyber-black': '#0a0a0f',
        'cyber-dark': '#12121a',
        'cyber-purple': '#9333ea',
        'cyber-blue': '#06b6d4',
        'cyber-pink': '#ec4899',
        'cyber-green': '#10b981',
        'cyber-orange': '#f97316',
      },
      fontFamily: {
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
        display: ['Orbitron', 'sans-serif'],
      },
      animation: {
        'pulse-slow': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'glow': 'glow 2s ease-in-out infinite alternate',
      },
      keyframes: {
        glow: {
          '0%': { boxShadow: '0 0 5px rgba(147, 51, 234, 0.5)' },
          '100%': { boxShadow: '0 0 20px rgba(147, 51, 234, 0.8), 0 0 30px rgba(6, 182, 212, 0.4)' },
        },
      },
      backgroundImage: {
        'grid-pattern': `linear-gradient(rgba(147, 51, 234, 0.1) 1px, transparent 1px),
                         linear-gradient(90deg, rgba(147, 51, 234, 0.1) 1px, transparent 1px)`,
        'gradient-radial': 'radial-gradient(ellipse at center, var(--tw-gradient-stops))',
      },
    },
  },
  plugins: [],
}

export default config

