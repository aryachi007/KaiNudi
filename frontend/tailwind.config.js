/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        display: ['"Space Grotesk"', 'sans-serif'],
        sans: ['"Public Sans"', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'monospace'],
      },
      borderWidth: {
        3: '3px',
        4: '4px',
      },
      colors: {
        canvas: '#F4F4F0',
        yellowPop: '#FFE800',
        electric: '#2563EB',
        alert: '#FF5C00',
      },
    },
  },
  plugins: [],
}
