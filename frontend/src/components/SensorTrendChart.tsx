import { useEffect, useRef } from 'react'
import { Chart, registerables } from 'chart.js'
Chart.register(...registerables)

interface TP { labels:string[]; datasets:{label:string;data:number[];color:string}[]; height?:number }

export default function SensorTrendChart({ labels, datasets, height=220 }:TP) {
  const ref = useRef<HTMLCanvasElement>(null)
  const ch  = useRef<Chart|null>(null)

  useEffect(() => {
    if (!ref.current) return
    ch.current?.destroy()
    ch.current = new Chart(ref.current, {
      type:'line',
      data:{
        labels,
        datasets: datasets.map(d => ({
          label:d.label, data:d.data,
          borderColor:d.color,
          backgroundColor:d.color.replace('rgb(','rgba(').replace(')',',0.07)'),
          borderWidth:2, pointRadius:2.5, pointHoverRadius:5,
          pointBackgroundColor:d.color, pointBorderWidth:0,
          tension:0.42, fill:true
        }))
      },
      options:{
        responsive:true, maintainAspectRatio:false,
        animation:{ duration:700, easing:'easeInOutQuart' },
        interaction:{ intersect:false, mode:'index' },
        plugins:{
          legend:{ position:'top', labels:{ color:'#94a3b8', boxWidth:8, padding:14, font:{size:11,family:'Inter'}, usePointStyle:true }},
          tooltip:{
            backgroundColor:'rgba(255,255,255,0.96)',
            borderColor:'rgba(37,99,235,0.15)', borderWidth:1,
            titleColor:'#2563eb', bodyColor:'#334155', padding:12, cornerRadius:10,
          }
        },
        scales:{
          x:{ grid:{color:'rgba(37,99,235,0.05)'}, ticks:{color:'#94a3b8',font:{size:10},maxTicksLimit:10}, border:{display:false} },
          y:{ grid:{color:'rgba(37,99,235,0.05)'}, ticks:{color:'#94a3b8',font:{size:10}}, border:{display:false} }
        }
      }
    })
    return () => ch.current?.destroy()
  }, [labels, datasets])

  return <div style={{ height }}><canvas ref={ref} /></div>
}
