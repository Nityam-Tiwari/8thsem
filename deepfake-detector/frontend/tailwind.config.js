/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      boxShadow: {
        glow: "0 0 24px rgba(99,102,241,0.25)",
      },
    },
  },
  plugins: [],
};

