/**
 * Search metadata for catalog task/format/provider/filter vocabulary.
 * Kept outside the budgeted Search view so media task models extend the same
 * normal catalog UI without a second acquisition surface.
 */

export const CATALOG_TASK_LABELS = Object.freeze({
  tts: 'Speech',
  asr: 'Transcribe',
  vad: 'Voice activity',
  diar: 'Diarization',
  sep: 'Separation',
  gen: 'Music',
  vc: 'Voice conversion',
  s2s: 'Speech to speech',
  align: 'Alignment',
  clon: 'Voice clone',
  vdes: 'Voice design',
  spk: 'Speaker',
  svc: 'Singing voice',
  'text-generation': 'Text',
  'text2text-generation': 'Text to text',
  embeddings: 'Embeddings',
  'text-to-image': 'Image generation',
  'text-to-video': 'Video generation',
})

export const CATALOG_INSTALL_METHOD_LABELS = Object.freeze({
  direct: 'Direct HF',
  composite: 'Assemble',
  converter: 'Convert',
  bundled: 'Bundled',
  unavailable: 'Unavailable',
  media_bundle: 'Media weights',
})

export const CATALOG_INSTALL_TASK_TYPES = Object.freeze([
  'audio_model_install',
  'model_catalog_install',
  'media_weights_install',
])

export const CATALOG_PROVIDER_OPTIONS = Object.freeze([
  { label: 'Hugging Face', value: 'huggingface' },
  { label: 'Media weights', value: 'media_weights' },
])
