import { describe, it, expect } from 'vitest'
import router from './index.js'

describe('Vue router', () => {
  it('registers core routes', () => {
    const paths = new Set(router.getRoutes().map((r) => r.path))
    expect(paths.has('/models')).toBe(true)
    expect(paths.has('/search')).toBe(true)
    expect(paths.has('/engines')).toBe(true)
    expect(paths.has('/models/:id/config')).toBe(true)
    const restore = router.getRoutes().find((r) => r.path === '/restore')
    const system = router.getRoutes().find((r) => r.path === '/system')
    expect(restore?.redirect).toEqual({ path: '/system', hash: '#config-backup' })
    expect(system?.name).toBe('system')
    expect(system?.redirect).toBeUndefined()
  })

  it('redirects root to models', () => {
    const root = router.getRoutes().find((r) => r.path === '/')
    expect(root?.redirect).toBe('/models')
  })

  it('keeps the audio route name as a deep-link redirect into the Media hub audio view', () => {
    const routes = router.getRoutes()
    const audio = routes.find((r) => r.name === 'audio')
    const media = routes.find((r) => r.name === 'media')
    expect(audio?.path).toBe('/audio')
    expect(media?.path).toBe('/media')
    expect(audio?.redirect).toEqual(expect.any(Function))
    expect(audio.redirect({ query: { model: 'audio/tts', tab: 'tts' } })).toEqual({
      name: 'media',
      query: { model: 'audio/tts', tab: 'tts', view: 'audio' },
    })
    expect(audio.redirect({ query: { view: 'gallery', model: 'audio/tts' } })).toEqual({
      name: 'media',
      query: { view: 'audio', model: 'audio/tts' },
    })
  })

  it('resolves named audio deep links into /media?view=audio with their query intact', async () => {
    await router.push({ name: 'audio', query: { model: 'audio/tts', tab: 'music' } })
    expect(router.currentRoute.value.name).toBe('media')
    expect(router.currentRoute.value.path).toBe('/media')
    expect(router.currentRoute.value.query).toEqual({
      model: 'audio/tts',
      tab: 'music',
      view: 'audio',
    })

    await router.push('/audio?model=audio%2Ftts&tab=music')
    expect(router.currentRoute.value.name).toBe('media')
    expect(router.currentRoute.value.path).toBe('/media')
    expect(router.currentRoute.value.query).toEqual({
      model: 'audio/tts',
      tab: 'music',
      view: 'audio',
    })
  })

  it('leaves model-config section scrolling to the view', () => {
    const scrollBehavior = router.options.scrollBehavior
    const from = router.resolve('/models/model-1/config#runtime')
    const to = router.resolve('/models/model-1/config#launch')
    expect(scrollBehavior(to, from, null)).toBe(false)
    expect(scrollBehavior(to, router.resolve('/models'), null)).toEqual({ top: 0 })
  })
})
