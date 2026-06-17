/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ['./src/pages/**/*.{js,ts,jsx,tsx}','./src/components/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: { sans: ['Inter','system-ui','-apple-system','sans-serif'] },
      backgroundImage: {
        'grad-blue': 'linear-gradient(135deg,#2563eb,#4f46e5)',
        'grad-full': 'linear-gradient(135deg,#2563eb,#4f46e5,#7c3aed)',
      },
    },
  },
  plugins: [],
}
