import Sidebar from './Sidebar'
import { useHealth } from '../context/HealthContext'
import { motion, AnimatePresence } from 'framer-motion'
import { AlertTriangle } from 'lucide-react'

interface DashboardLayoutProps {
  children: React.ReactNode
}

export default function DashboardLayout({ children }: DashboardLayoutProps) {
  const { isOffline, consecutiveFailures } = useHealth()

  return (
    <div className="dashboard-layout">
      <Sidebar />
      <main className="dashboard-main" style={{ position: 'relative' }}>
        <AnimatePresence>
          {isOffline && (
            <motion.div 
              initial={{ y: -50, opacity: 0 }}
              animate={{ y: 0, opacity: 1 }}
              exit={{ y: -50, opacity: 0 }}
              style={{
                position: 'sticky',
                top: 20,
                zIndex: 50,
                margin: '0 32px 20px',
                background: 'rgba(239, 68, 68, 0.9)',
                backdropFilter: 'blur(8px)',
                color: 'white',
                padding: '12px 24px',
                borderRadius: '12px',
                display: 'flex',
                alignItems: 'center',
                gap: 12,
                boxShadow: '0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05)'
              }}
            >
              <AlertTriangle size={18} />
              <p style={{ margin: 0, fontSize: 13, fontWeight: 600 }}>
                Backend connection is unstable. Silent retries are running in the background.
              </p>
              <span style={{ marginLeft: 'auto', fontSize: 11, opacity: 0.85 }}>
                failed checks: {consecutiveFailures}
              </span>
            </motion.div>
          )}
        </AnimatePresence>
        {children}
      </main>
    </div>
  )
}
