/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        lab: {
          bg: "#060a12",
          surface: "#0b1220",
          panel: "#101a2e",
          border: "#1d2b44",
          teal: "#14b8a6",
          tealGlow: "#2dd4bf",
          amber: "#f59e0b",
          red: "#ef4444",
          emerald: "#10b981",
          text: "#e2e8f0",
          muted: "#94a3b8",
        },
      },
      fontFamily: {
        sans: ['"Noto Sans"', '"Noto Sans Tamil"', '"Noto Sans Devanagari"', "system-ui", "sans-serif"],
        mono: ["ui-monospace", "SFMono-Regular", "Menlo", "Monaco", "Consolas", "monospace"],
      },
    },
  },
  plugins: [],
};

