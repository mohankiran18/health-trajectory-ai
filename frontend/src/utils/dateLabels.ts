export const getDayLabel = (index: number): string => `Day ${index + 1}`

export const getDayLabels = (count: number): string[] =>
  Array.from({ length: count }, (_, i) => getDayLabel(i))
