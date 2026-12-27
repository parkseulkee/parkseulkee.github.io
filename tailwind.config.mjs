/** @type {import('tailwindcss').Config} */
export default {
  content: ["./src/**/*.{astro,html,js,jsx,md,mdx,svelte,ts,tsx,vue}"],
  theme: {
    extend: {
      colors: {
        bg: "var(--bg)",
        phos: "var(--phos)",
        "phos-dim": "var(--phos-dim)",
        "phos-line": "var(--phos-line)",
        amber: "var(--amber)",
        screen: "var(--screen)",
      },
      fontFamily: {
        sans: ["var(--font-sans)"],
        mono: ["var(--font-mono)"],
      },
    },
  },
  plugins: [],
};
