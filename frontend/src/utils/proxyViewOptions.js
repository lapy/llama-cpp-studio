export const PROXY_TABS = [
  { id: 'overview', label: 'Overview', icon: 'pi-chart-bar' },
  { id: 'requests', label: 'Requests', icon: 'pi-list' },
  { id: 'events', label: 'Events', icon: 'pi-bolt' },
  { id: 'keys', label: 'Access keys', icon: 'pi-key' },
  { id: 'settings', label: 'Settings & routing', icon: 'pi-sliders-h' },
]

export const PROXY_REQUEST_STATES = [
  'received',
  'queued',
  'loading',
  'forwarding',
  'counting',
  'streaming',
  'completed',
  'rejected',
  'failed',
  'cancelled',
]

export const PROXY_PERFORMANCE_FIELDS = [
  {
    name: 'max_queue_size',
    label: 'Maximum queued requests',
    hint: 'Excess requests receive HTTP 429.',
  },
  {
    name: 'stream_idle_timeout_seconds',
    label: 'Stream inactivity timeout (seconds)',
    step: 0.1,
    min: 0.1,
    placeholder: 'Unlimited',
    hint: 'Maximum wait between upstream chunks.',
  },
  {
    name: 'pool_timeout_seconds',
    label: 'Connection pool wait (seconds)',
    step: 0.1,
    min: 0.1,
    hint: 'Bounds the wait for an upstream connection.',
  },
  {
    name: 'max_connections',
    label: 'Maximum upstream connections',
    hint: 'Shared across running engines.',
  },
  {
    name: 'max_keepalive_connections',
    label: 'Idle keepalive connections',
    hint: 'Must not exceed total connections.',
  },
  {
    name: 'history_retention_days',
    label: 'Request history retention (days)',
    hint: 'Metadata only; older entries are removed automatically.',
  },
  {
    name: 'history_max_rows',
    label: 'Maximum retained request records',
    min: 100,
    hint: 'A second bound on history disk usage.',
  },
  {
    name: 'default_output_tokens',
    label: 'Reserved output tokens when unspecified',
    hint: 'Applied to text requests made with token-budgeted keys.',
  },
]
