/** Resolve after `ms` milliseconds; shared by bounded UI polling loops. */
export function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms))
}
