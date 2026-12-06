/**
 * Version identity for the shared, cross-engine version store.
 *
 * Canonical rows carry `<engine>:<version>` (the list serializer guarantees
 * it), but callers may still hold a legacy plain version name. This module
 * resolves the owning engine from the descriptors and the loaded row maps, so
 * every version action can ride the engine-scoped generic router.
 */

import { ENGINE_DESCRIPTORS } from '@/engines/registry'

function engineIdForRepositorySource(source, serverDescriptors) {
  const display = String(source ?? '')
  if (!display) return ''
  for (const [engineId, descriptor] of Object.entries(ENGINE_DESCRIPTORS)) {
    if (descriptor.repoSource === display) return engineId
  }
  const server = (serverDescriptors || []).find(
    (descriptor) => descriptor?.repository_source === display,
  )
  return server?.id ? String(server.id) : ''
}

function findVersionRow(versionId, localVersions, serverVersions) {
  for (const map of [localVersions, serverVersions]) {
    for (const rows of Object.values(map || {})) {
      const row = (Array.isArray(rows) ? rows : []).find(
        (candidate) =>
          String(candidate?.id ?? '') === versionId ||
          String(candidate?.version ?? '') === versionId,
      )
      if (row) return row
    }
  }
  return null
}

export function engineIdForVersion(versionId, context) {
  const raw = String(versionId ?? '')
  const separator = raw.indexOf(':')
  if (separator > 0) {
    const prefix = raw.slice(0, separator)
    if (Object.hasOwn(ENGINE_DESCRIPTORS, prefix)) return prefix
  }
  const row = findVersionRow(raw, context.localVersions, context.serverVersions)
  const fromRow = row
    ? engineIdForRepositorySource(row.repository_source, context.serverDescriptors)
    : ''
  if (fromRow) return fromRow
  // Legacy plain ids predate `engine:version`; the descriptor that owns
  // untagged rows is the shared install-root owner (llama.cpp today).
  const legacyOwner = Object.entries(ENGINE_DESCRIPTORS).find(
    ([, descriptor]) => descriptor.untaggedSourceOwner === true,
  )
  return legacyOwner ? legacyOwner[0] : ''
}

export function engineVersionUrl(versionId, action, context) {
  const version = String(versionId ?? '')
  const engineId = engineIdForVersion(version, context)
  return `/api/engines/${encodeURIComponent(engineId)}/versions/${encodeURIComponent(version)}${action}`
}
