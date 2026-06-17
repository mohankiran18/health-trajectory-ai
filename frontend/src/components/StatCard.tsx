import { motion } from 'framer-motion'
import { LucideIcon } from 'lucide-react'

interface Props {
  title:string; value:string|number; subtitle?:string
  icon:LucideIcon
  accent:'blue'|'indigo'|'violet'|'teal'|'green'|'amber'|'red'
  tooltip?: string
  delay?:number
}

const A:Record<string,{c:string;grad:string;bg:string;border:string;glow:string}> = {
  blue:   { c:'#2563eb', grad:'linear-gradient(135deg,#2563eb,#3b82f6)', bg:'rgba(37,99,235,0.10)',   border:'rgba(37,99,235,0.22)',   glow:'0 4px 16px rgba(37,99,235,0.22)' },
  indigo: { c:'#4f46e5', grad:'linear-gradient(135deg,#4f46e5,#6366f1)', bg:'rgba(79,70,229,0.10)',   border:'rgba(79,70,229,0.22)',   glow:'0 4px 16px rgba(79,70,229,0.22)' },
  violet: { c:'#7c3aed', grad:'linear-gradient(135deg,#7c3aed,#8b5cf6)', bg:'rgba(124,58,237,0.10)',  border:'rgba(124,58,237,0.22)',  glow:'0 4px 16px rgba(124,58,237,0.22)'},
  teal:   { c:'#0d9488', grad:'linear-gradient(135deg,#0d9488,#14b8a6)', bg:'rgba(13,148,136,0.10)',  border:'rgba(13,148,136,0.22)',  glow:'0 4px 16px rgba(13,148,136,0.22)'},
  green:  { c:'#059669', grad:'linear-gradient(135deg,#059669,#10b981)', bg:'rgba(5,150,105,0.10)',   border:'rgba(5,150,105,0.22)',   glow:'0 4px 16px rgba(5,150,105,0.22)' },
  amber:  { c:'#d97706', grad:'linear-gradient(135deg,#d97706,#f59e0b)', bg:'rgba(217,119,6,0.10)',   border:'rgba(217,119,6,0.22)',   glow:'0 4px 16px rgba(217,119,6,0.22)' },
  red:    { c:'#dc2626', grad:'linear-gradient(135deg,#dc2626,#ef4444)', bg:'rgba(220,38,38,0.10)',   border:'rgba(220,38,38,0.22)',   glow:'0 4px 16px rgba(220,38,38,0.22)' },
}

export default function StatCard({ title, value, subtitle, icon:Icon, accent, tooltip, delay=0 }: Props) {
  const a = A[accent] ?? A.blue
  return (
    <motion.div
      className="glass glass-lift"
      title={tooltip ?? ''}
      style={{ padding:'22px 20px', display:'flex', alignItems:'flex-start', gap:16, cursor: tooltip ? 'help' : 'default' }}
      initial={{ opacity:0, y:18 }}
      animate={{ opacity:1, y:0 }}
      transition={{ delay, duration:0.4, ease:[0.4,0,0.2,1] }}
    >
      <div className="icon-box" style={{ background:a.bg, border:`1px solid ${a.border}`, boxShadow:a.glow }}>
        <Icon size={22} color={a.c} />
      </div>
      <div style={{ flex:1, minWidth:0 }}>
        <p className="label-text">{title}</p>
        <p className="value-num" style={{ color:a.c, marginTop:7 }}>{value ?? 'N/A'}</p>
        {subtitle && <p style={{ fontSize:11, color:'#94a3b8', marginTop:4 }}>{subtitle}</p>}
      </div>
    </motion.div>
  )
}
