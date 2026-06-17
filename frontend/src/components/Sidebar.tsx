import { AnimatePresence, motion } from 'framer-motion'
import {
  Activity,
  AlertTriangle,
  BarChart2,
  Cpu,
  Home,
  Menu,
  Upload,
  X,
  BookOpen,
} from 'lucide-react'
import Link from 'next/link'
import { useRouter } from 'next/router'
import { useEffect, useState } from 'react'
import { useHealth } from '../context/HealthContext'

const NAV = [
  { href: '/',          icon: Home,          label: 'Dashboard',  sub: 'Overview'       },
  { href: '/insights',  icon: BookOpen,      label: 'Insights',   sub: 'Cluster intelligence' },
  { href: '/analyze',   icon: Activity,      label: 'Analyze',    sub: 'Run analysis'   },
  { href: '/clusters',  icon: BarChart2,     label: 'Clusters',   sub: 'Health groups'  },
  { href: '/anomalies', icon: AlertTriangle, label: 'Anomalies',  sub: 'Risk detection' },
  { href: '/upload',    icon: Upload,        label: 'Upload',     sub: 'Import data'    },
]

function NavItem({
  href, icon: Icon, label, sub, active, onClick, delay = 0,
}: {
  href: string; icon: React.ElementType; label: string; sub: string
  active: boolean; onClick?: () => void; delay?: number
}) {
  return (
    <Link href={href} style={{ textDecoration: 'none' }} onClick={onClick}>
      <motion.div
        className={`nav-link${active ? ' active' : ''}`}
        initial={{ opacity: 0, x: -14 }}
        animate={{ opacity: 1, x: 0 }}
        transition={{ delay, duration: 0.32 }}
        whileHover={{ x: 3 }}
        role="menuitem"
        aria-current={active ? 'page' : undefined}
      >
        <motion.div
          className="nav-icon-wrap"
          whileHover={{ scale: 1.12 }}
          transition={{ type: 'spring', stiffness: 400, damping: 20 }}
        >
          <Icon size={17} color={active ? '#2563eb' : '#94a3b8'} />
        </motion.div>
        <div style={{ flex: 1, minWidth: 0 }}>
          <p style={{ fontWeight: 600, fontSize: 13, color: active ? '#2563eb' : '#334155', lineHeight: 1.3 }}>
            {label}
          </p>
          <p style={{ fontSize: 10, color: '#94a3b8', marginTop: 1 }}>{sub}</p>
        </div>
        {active && <span className="nav-dot" aria-hidden="true" />}
      </motion.div>
    </Link>
  )
}

function SidebarContent({ onClose }: { onClose?: () => void }) {
  const router = useRouter()
  const { isOffline } = useHealth()
  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', overflow: 'hidden' }}>
      {/* Brand */}
      <div style={{ padding: '22px 20px 18px', borderBottom: '1px solid rgba(37,99,235,0.08)', flexShrink: 0 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <div style={{ position: 'relative' }}>
            <motion.div
              whileHover={{ scale: 1.06, rotate: 4 }}
              transition={{ type: 'spring', stiffness: 400, damping: 18 }}
              style={{
                width: 44, height: 44, borderRadius: 14,
                background: 'linear-gradient(135deg,rgba(37,99,235,0.15),rgba(79,70,229,0.12))',
                border: '1px solid rgba(37,99,235,0.22)',
                display: 'flex', alignItems: 'center', justifyContent: 'center',
                boxShadow: '0 4px 14px rgba(37,99,235,0.18)',
              }}
            >
              <Cpu size={22} color="#2563eb" />
            </motion.div>
            <span className="status-dot" style={{ position: 'absolute', top: -2, right: -2 }} />
          </div>
          <div>
            <p style={{ fontWeight: 700, fontSize: 15, color: '#0f172a', letterSpacing: '-0.01em' }}>HealthTraj AI</p>
            <p className="label-text" style={{ marginTop: 1 }}>Trajectory Analytics</p>
          </div>
        </div>
      </div>

      {/* Nav */}
      <nav role="menu" aria-label="Main navigation" style={{ flex: 1, padding: '14px 10px', overflowY: 'auto' }}>
        <p className="label-text" style={{ paddingLeft: 12, marginBottom: 10 }}>Navigation</p>
        {NAV.map(({ href, icon, label, sub }, i) => (
          <NavItem
            key={href} href={href} icon={icon} label={label} sub={sub}
            active={router.pathname === href}
            onClick={onClose}
            delay={i * 0.055}
          />
        ))}
      </nav>

      {/* Footer */}
      <div style={{ padding: '12px 14px 20px', flexShrink: 0 }}>
        <div style={{ background: 'rgba(5,150,105,0.07)', border: '1px solid rgba(5,150,105,0.2)', borderRadius: 13, padding: '12px 14px' }}>
          <p className="label-text" style={{ marginBottom: 7 }}>System Status</p>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <span className="status-dot" style={{ background: isOffline ? '#ef4444' : '#10b981' }} />
            <p style={{ fontSize: 12, fontWeight: 600, color: isOffline ? '#b91c1c' : '#059669' }}>
              {isOffline ? 'Backend unavailable' : 'Backend connected'}
            </p>
          </div>
        </div>
        <p style={{ fontSize: 10, color: '#94a3b8', textAlign: 'center', marginTop: 10 }}></p>
      </div>
    </div>
  )
}

export default function Sidebar() {
  const [mobileOpen, setMobileOpen] = useState(false)
  const router = useRouter()

  useEffect(() => {
    const close = () => setMobileOpen(false)
    router.events.on('routeChangeStart', close)
    return () => router.events.off('routeChangeStart', close)
  }, [router.events])

  useEffect(() => {
    if (typeof document !== 'undefined') {
      document.body.style.overflow = mobileOpen ? 'hidden' : ''
    }
    return () => { if (typeof document !== 'undefined') document.body.style.overflow = '' }
  }, [mobileOpen])

  return (
    <>
      {/* Desktop static sidebar (≥1024px) */}
      <aside className="sidebar-desktop" aria-label="Sidebar navigation">
        <SidebarContent />
      </aside>

      {/* Mobile hamburger (<1024px) */}
      <button
        onClick={() => setMobileOpen(true)}
        className="sidebar-hamburger"
        aria-label="Open navigation menu"
        aria-expanded={mobileOpen}
        aria-controls="mobile-sidebar"
      >
        <Menu size={18} color="#334155" />
      </button>

      {/* Mobile overlay + slide-in panel */}
      <AnimatePresence>
        {mobileOpen && (
          <>
            <motion.div
              key="backdrop"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.22 }}
              onClick={() => setMobileOpen(false)}
              aria-hidden="true"
              style={{
                position: 'fixed', inset: 0, zIndex: 55,
                background: 'rgba(15,23,42,0.28)',
                backdropFilter: 'blur(5px)',
                WebkitBackdropFilter: 'blur(5px)',
              }}
            />
            <motion.aside
              key="mobile-sidebar"
              id="mobile-sidebar"
              role="dialog"
              aria-modal="true"
              aria-label="Navigation menu"
              initial={{ x: '-100%' }}
              animate={{ x: 0 }}
              exit={{ x: '-100%' }}
              transition={{ type: 'spring', stiffness: 320, damping: 34 }}
              style={{
                position: 'fixed', top: 0, left: 0, height: '100vh', width: 288,
                zIndex: 60,
                background: 'rgba(255,255,255,0.72)',
                backdropFilter: 'blur(28px) saturate(2)',
                WebkitBackdropFilter: 'blur(28px) saturate(2)',
                borderRight: '1px solid rgba(255,255,255,0.8)',
                boxShadow: '4px 0 40px rgba(37,99,235,0.12)',
                borderRadius: '0 20px 20px 0',
              }}
            >
              <button
                onClick={() => setMobileOpen(false)}
                aria-label="Close navigation menu"
                style={{
                  position: 'absolute', top: 14, right: 14, zIndex: 2,
                  width: 34, height: 34, borderRadius: 10,
                  border: '1px solid rgba(37,99,235,0.15)',
                  background: 'rgba(255,255,255,0.85)',
                  cursor: 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'center',
                  boxShadow: '0 2px 8px rgba(37,99,235,0.1)',
                }}
              >
                <X size={15} color="#64748b" />
              </button>
              <SidebarContent onClose={() => setMobileOpen(false)} />
            </motion.aside>
          </>
        )}
      </AnimatePresence>
    </>
  )
}
