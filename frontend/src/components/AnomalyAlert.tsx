import { motion, AnimatePresence } from 'framer-motion'
import { AlertTriangle, CheckCircle, Zap } from 'lucide-react'

interface P { risk_level:'LOW'|'MEDIUM'|'HIGH'; anomaly_score:number; pattern:string; cluster_id:number; visible:boolean }

const C = {
  LOW:    { I:CheckCircle,   c:'#059669', bg:'rgba(5,150,105,0.07)',   b:'rgba(5,150,105,0.22)',   label:'Healthy Trajectory'  },
  MEDIUM: { I:Zap,           c:'#d97706', bg:'rgba(217,119,6,0.07)',   b:'rgba(217,119,6,0.22)',   label:'Mild Deviation'       },
  HIGH:   { I:AlertTriangle, c:'#dc2626', bg:'rgba(220,38,38,0.06)',   b:'rgba(220,38,38,0.20)',   label:'Abnormal Trajectory'  },
}

export default function AnomalyAlert({ risk_level, anomaly_score, pattern, cluster_id, visible }:P) {
  const { I, c, bg, b, label } = C[risk_level]
  return (
    <AnimatePresence>
      {visible && (
        <motion.div
          initial={{ opacity:0, scale:0.96, y:8 }}
          animate={{ opacity:1, scale:1, y:0 }}
          exit={{ opacity:0, scale:0.96, y:8 }}
          transition={{ duration:0.28, ease:[0.4,0,0.2,1] }}
          style={{ borderRadius:16, padding:18, background:bg, border:`1px solid ${b}`,
            boxShadow:`0 4px 20px ${bg}` }}
        >
          <div style={{ display:'flex', alignItems:'flex-start', gap:14 }}>
            <div style={{ width:42, height:42, borderRadius:12, background:bg, border:`1px solid ${b}`,
              display:'flex', alignItems:'center', justifyContent:'center', flexShrink:0 }}>
              <I size={20} color={c} />
            </div>
            <div style={{ flex:1 }}>
              <div style={{ display:'flex', alignItems:'center', gap:8, flexWrap:'wrap', marginBottom:4 }}>
                <p style={{ fontWeight:700, fontSize:14, color:c }}>{label}</p>
                <span className={`badge badge-${risk_level==='LOW'?'low':risk_level==='MEDIUM'?'med':'high'}`}>{risk_level}</span>
              </div>
              <p style={{ fontSize:12, color:'#64748b', lineHeight:1.65 }}>
                {pattern || 'No significant pattern deviation detected'}
              </p>
              <div style={{ display:'flex', alignItems:'center', gap:20, marginTop:13 }}>
                <div>
                  <p className="label-text">Score</p>
                  <p style={{ fontWeight:800, fontSize:15, color:c }}>{(anomaly_score*100).toFixed(1)}%</p>
                </div>
                <div>
                  <p className="label-text">Cluster</p>
                  <p style={{ fontWeight:800, fontSize:15, color:'#0f172a' }}>#{cluster_id}</p>
                </div>
                <div style={{ flex:1 }}>
                  <p className="label-text" style={{ marginBottom:7 }}>Risk Level</p>
                  <div className="prog-track">
                    <motion.div
                      initial={{ width:0 }}
                      animate={{ width:`${anomaly_score*100}%` }}
                      transition={{ duration:0.8, delay:0.25, ease:[0.4,0,0.2,1] }}
                      className={`prog-fill ${risk_level==='HIGH'?'prog-danger':risk_level==='MEDIUM'?'prog-warn':''}`}
                    />
                  </div>
                </div>
              </div>
            </div>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
