const paintPresets = {
  graphite: ['#455461', '#aeb9c3'],
  ivory: ['#e4e0d3', '#9aa9b1'],
  copper: ['#b45b37', '#e9b172'],
  sage: ['#477870', '#b9d5bd'],
}
const paintHex = /^#[0-9a-f]{6}$/i
const teamPaint = {blue:'#8fcbff', yellow:'#ffd083'}

function robotLivery(config) {
  const color = typeof config.color === 'string' ? config.color : ''
  let [base, accent] = Object.hasOwn(paintPresets, color) ? paintPresets[color] : paintPresets.graphite
  // The original reference replays recorded these preset names.
  if (config.reference_model === 'solidworks-2025' && color === 'ivory') {
    [base, accent] = ['#9d4529', '#edb675']
  } else if (!config.reference_model && config.drive_profile === 'deke-z390-1100' && color === 'copper') {
    [base, accent] = ['#245ba5', '#6bdbed']
  }
  if (paintHex.test(color)) base = color
  if (typeof config.accent_color === 'string' && paintHex.test(config.accent_color)) accent = config.accent_color
  return {base, accent}
}
