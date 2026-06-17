import type { AppProps } from 'next/app'
import { AnimatePresence } from 'framer-motion'
import { HealthProvider } from '../context/HealthContext'
import '../styles/globals.css'

export default function App({ Component, pageProps, router }: AppProps) {
  return (
    <HealthProvider>
      <AnimatePresence mode="wait" initial={false}>
        <Component key={router.pathname} {...pageProps} />
      </AnimatePresence>
    </HealthProvider>
  )
}
