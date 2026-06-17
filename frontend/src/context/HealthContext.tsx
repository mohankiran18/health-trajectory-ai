import React, { createContext, useContext, useEffect, useMemo, useState } from 'react'

import { pingHealth } from '../utils/api'

interface HealthContextType {
  isOffline: boolean
  lastCheck: Date | null
  consecutiveFailures: number
  checkHealth: (options?: { interactive?: boolean }) => Promise<boolean>
}

const HealthContext = createContext<HealthContextType | undefined>(undefined)

export function HealthProvider({ children }: { children: React.ReactNode }) {
  const [isOffline, setIsOffline] = useState(false)
  const [lastCheck, setLastCheck] = useState<Date | null>(null)
  const [consecutiveFailures, setConsecutiveFailures] = useState(0)

  const checkHealth = async (options?: { interactive?: boolean }) => {
    try {
      await pingHealth()
      setConsecutiveFailures(0)
      setIsOffline(false)
      setLastCheck(new Date())
      return true
    } catch {
      setConsecutiveFailures((current) => {
        const next = current + 1
        if (options?.interactive || next >= 2) {
          setIsOffline(true)
        }
        return next
      })
      setLastCheck(new Date())
      return false
    }
  }

  useEffect(() => {
    const firstCheck = setTimeout(() => {
      checkHealth()
    }, 1200)
    return () => {
      clearTimeout(firstCheck)
    }
  }, [])

  const value = useMemo(
    () => ({
      isOffline,
      lastCheck,
      consecutiveFailures,
      checkHealth,
    }),
    [consecutiveFailures, isOffline, lastCheck],
  )

  return <HealthContext.Provider value={value}>{children}</HealthContext.Provider>
}

export function useHealth() {
  const context = useContext(HealthContext)
  if (context === undefined) {
    throw new Error('useHealth must be used within a HealthProvider')
  }
  return context
}
