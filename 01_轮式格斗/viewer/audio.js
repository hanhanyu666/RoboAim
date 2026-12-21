'use strict'

// A hit is a short burst of contact noise plus the body vibrating underneath.
// Each band gives [center Hz, Q, decay seconds, mix level].
const impactSounds = {
  // "metal" is the existing replay event ID for car-to-car contact.
  // Reference: VID_20250811_233718, 00:16 and 00:45 (plastic clack and chassis thump).
  metal: {
    level:.91, duration:.108, plasticRebound:true,
    bands:[[285,1.0,.021,.88],[640,1.2,.012,.28],[1650,1.2,.006,.56],[3100,1.1,.004,.78],[5750,.9,.002,.38]],
  },
  edge: {
    level:.70, duration:.096,
    bands:[[210,1.0,.019,.93],[465,1.1,.010,.36],[1240,1.0,.005,.25],[2880,.9,.002,.20]],
  },
  wall: {
    level:.60, duration:.127,
    bands:[[128,.9,.026,.95],[310,1.2,.021,.64],[740,1.0,.011,.34],[1530,1.1,.004,.16]],
  },
  block: {
    level:.30, duration:.072,
    bands:[[390,1.5,.012,.62],[870,2.0,.008,.70],[2280,1.0,.004,.30]],
  },
  landing: {
    level:.38, duration:.126,
    bands:[[98,1.0,.026,.95],[225,.9,.019,.61],[570,1.1,.010,.38],[1280,.8,.005,.12]],
  },
}
const impactVariants=3
const audioClamp=(value, low, high)=>Math.max(low,Math.min(high,value))

function audioNoise(seed) {
  return ()=>{
    seed=(Math.imul(seed,1664525)+1013904223)>>>0
    return seed/2147483648-1
  }
}

function synthesizeImpact(ctx, profile, seed) {
  const rate=ctx.sampleRate
  const buffer=ctx.createBuffer(1,Math.ceil(profile.duration*rate),rate)
  const samples=buffer.getChannelData(0)
  const noise=audioNoise(seed)
  const reboundAt=Math.round(rate*(.018+noise()*.002))
  const reboundLevel=.55+noise()*.06

  for(const [center, resonance, decay, level] of profile.bands){
    const frequency=center*(1+noise()*.085)
    const omega=2*Math.PI*frequency/rate
    const alpha=Math.sin(omega)/(2*resonance)
    const inputGain=alpha/(1+alpha)
    const feedback1=2*Math.cos(omega)/(1+alpha)
    const feedback2=(1-alpha)/(1+alpha)
    const release=Math.exp(-1/(rate*decay))
    let olderInput=0, lastInput=0, olderOutput=0, lastOutput=0
    // Wider noise bands naturally carry more energy. Balance them before mixing.
    const bandLevel=level*Math.sqrt(450*resonance/frequency)
    let envelope=bandLevel
    const rebound=profile.plasticRebound&&center>=1400 ? bandLevel*reboundLevel : 0

    for(let i=0;i<samples.length;i++){
      if(i===reboundAt) envelope+=rebound
      const input=noise()
      const output=inputGain*(input-olderInput)+feedback1*lastOutput-feedback2*olderOutput
      samples[i]+=output*envelope
      olderInput=lastInput
      lastInput=input
      olderOutput=lastOutput
      lastOutput=output
      envelope*=release
    }
  }

  const attack=Math.max(1,Math.round(rate*.0009))
  const tail=Math.max(1,Math.round(rate*.012))
  let peak=0
  for(let i=0;i<samples.length;i++){
    samples[i]*=Math.min(1,i/attack,(samples.length-1-i)/tail)
    peak=Math.max(peak,Math.abs(samples[i]))
  }
  if(peak>0){
    const gain=.86/peak
    for(let i=0;i<samples.length;i++) samples[i]*=gain
  }
  return buffer
}

function synthesizeApplause(ctx) {
  const rate=ctx.sampleRate
  const duration=2.85
  const buffer=ctx.createBuffer(2,Math.ceil(duration*rate),rate)
  const left=buffer.getChannelData(0),right=buffer.getChannelData(1)
  const random=audioNoise(285147)
  const palm={duration:.102,bands:[
    [820,.72,.013,.56],[1330,.84,.020,.61],[2310,1.05,.009,.76],
    [3830,.82,.006,.83],[5880,.78,.003,.54],
  ]}
  const claps=Array.from({length:7},(_,i)=>synthesizeImpact(ctx,palm,1501+i*9541).getChannelData(0))
  for(let spectator=0;spectator<17;spectator++){
    const pan=random()*.96
    const level=.032+(1+random())*.023
    const l=level*Math.sqrt((1-pan)/2),r=level*Math.sqrt((1+pan)/2)
    const cadence=.24+random()*.058
    let at=.19+random()*.16
    while(at<duration-.10){
      const index=Math.floor((random()+1)*claps.length/2)
      const samples=claps[index]
      const start=Math.round(at*rate)
      const echo=Math.round((.027+Math.abs(pan)*.018)*rate)
      for(let i=0;i<samples.length&&start+i<left.length;i++){
        const sample=samples[i]
        left[start+i]+=sample*l
        right[start+i]+=sample*r
        if(start+i+echo<left.length){
          left[start+i+echo]+=sample*r*.24
          right[start+i+echo]+=sample*l*.24
        }
      }
      at+=cadence+random()*.043
    }
  }
  let peak=0
  for(let i=0;i<left.length;i++){
    const t=i/rate
    const envelope=Math.min(1,t/.20,(duration-t)/.70)
    left[i]*=envelope
    right[i]*=envelope
    peak=Math.max(peak,Math.abs(left[i]),Math.abs(right[i]))
  }
  if(peak){
    const gain=.72/peak
    for(let i=0;i<left.length;i++){left[i]*=gain;right[i]*=gain}
  }
  return buffer
}

class ReplayAudio {
  constructor(button) {
    this.button=button
    this.Context=window.AudioContext||window.webkitAudioContext
    this.enabled=true
    this.playing=false
    this.activeHits=new Set()
    this.button.disabled=!this.Context
  }

  refreshButton() {
    const id=this.enabled?'speaker':'speaker-off'
    const label=this.enabled?'静音':'打开音效'
    this.button.setAttribute('aria-label',label)
    this.button.setAttribute('aria-pressed',String(!this.enabled))
    this.button.title=label
    this.button.querySelector('use').setAttribute('href','#icon-'+id)
  }

  setup() {
    const ctx=this.context=new this.Context()
    this.master=ctx.createGain()
    this.master.gain.value=0
    const compressor=ctx.createDynamicsCompressor()
    compressor.threshold.value=-11
    compressor.knee.value=10
    compressor.ratio.value=4
    compressor.attack.value=.003
    compressor.release.value=.14
    const tone=this.motorBus=ctx.createBiquadFilter()
    tone.type='lowpass'
    tone.frequency.value=2300
    tone.Q.value=.4
    tone.connect(this.master)
    this.master.connect(compressor).connect(ctx.destination)
    this.celebrationBus=compressor
    const texture=ctx.createBuffer(1,ctx.sampleRate*2,ctx.sampleRate)
    const noise=audioNoise(3578)
    const samples=texture.getChannelData(0)
    for(let i=0;i<samples.length;i++) samples[i]=noise()
    this.motors=Array.from({length:2},(_,i)=>this.makeMotor(texture,i))
    this.buffers=Object.fromEntries(Object.entries(impactSounds).map(([kind,profile],index)=>{
      const variants=Array.from({length:impactVariants},(_,variant)=>
        synthesizeImpact(ctx,profile,37127+index*9781+variant*1153))
      return [kind,variants]
    }))
  }

  makeMotor(texture, team) {
    const ctx=this.context
    const pan=ctx.createStereoPanner()
    const level=ctx.createGain()
    level.gain.value=0
    level.connect(pan).connect(this.motorBus)
    const oscillator=(type, initialGain)=>{
      const source=ctx.createOscillator()
      const gain=ctx.createGain()
      source.type=type
      gain.gain.value=initialGain
      source.connect(gain).connect(level)
      source.start()
      return {frequency:source.frequency,gain:gain.gain}
    }
    const gear=[oscillator('triangle',.18),oscillator('triangle',.16)]
    const whine=oscillator('sine',.008)
    const rumble=oscillator('triangle',.24)
    const filter=ctx.createBiquadFilter()
    filter.type='bandpass'
    filter.Q.value=.65
    const brush=ctx.createGain()
    brush.gain.value=.16
    const source=ctx.createBufferSource()
    source.buffer=texture
    source.loop=true
    source.connect(filter).connect(brush).connect(level)
    source.start(0,team*.51)
    return {pan:pan.pan,level:level.gain,gear,whine,rumble,brush:brush.gain,filter:filter.frequency}
  }

  async unlock() {
    if(!this.enabled||!this.Context) return
    try {
      if(!this.context) this.setup()
      await this.context.resume()
      this.setPlaying(this.playing)
    } catch (error) {
      this.enabled=false
      this.button.disabled=true
      this.refreshButton()
      console.warn('Replay audio unavailable',error)
    }
  }

  toggle() {
    this.enabled=!this.enabled
    this.refreshButton()
    this.setPlaying(this.playing)
    if(this.enabled) void this.unlock()
    else this.stopApplause()
  }

  playApplause() {
    const ctx=this.context
    if(!this.enabled||ctx?.state!=='running'||this.applause) return
    this.applauseBuffer??=synthesizeApplause(ctx)
    const source=ctx.createBufferSource()
    const level=ctx.createGain()
    level.gain.value=.60
    source.buffer=this.applauseBuffer
    source.connect(level).connect(this.celebrationBus)
    this.applause={source,level}
    source.addEventListener('ended',()=>{
      if(this.applause?.source===source) this.applause=null
      source.disconnect()
      level.disconnect()
    },{once:true})
    source.start()
  }

  stopApplause() {
    if(!this.applause) return
    const {source,level}=this.applause
    this.applause=null
    const now=this.context.currentTime
    level.gain.setTargetAtTime(0,now,.012)
    source.stop(now+.064)
  }

  setPlaying(playing) {
    this.playing=playing
    if(!this.context) return
    const now=this.context.currentTime
    const audible=playing&&this.enabled
    this.master.gain.setTargetAtTime(audible?.56:0,now,.014)
    if(audible) return
    for(const motor of this.motors) motor.level.setTargetAtTime(0,now,.014)
    this.stopImpacts()
  }

  load(record) {
    this.stopApplause()
    this.impacts=Array.isArray(record.impacts)?record.impacts.filter(impact=>
      Array.isArray(impact)&&Number.isFinite(impact[0])&&Object.hasOwn(impactSounds,impact[1])&&
      Number.isFinite(impact[2])&&Array.isArray(impact[3])&&impact[3].length===2&&impact[3].every(Number.isFinite)):
      this.estimatedImpacts(record)
    this.impacts.sort((a,b)=>a[0]-b[0])
    this.seek(-1)
  }

  estimatedImpacts(record) {
    const result=[]
    let frame=0
    for(const event of record.events){
      if(!['blade_lift','nose_lift','drop','block','own_block','block_unscored'].includes(event.kind)) continue
      while(frame+1<record.frames.length&&record.frames[frame+1].ms<=event.ms) frame++
      const pose=record.frames[frame]
      const dropped=event.kind==='drop'
      const team=dropped?event.actor:event.team
      const block=event.block&&(pose.blocks?.[event.block]?.[0]||record.frames[frame-1]?.blocks?.[event.block]?.[0])
      const pos=block||pose.cars?.[team]?.pos
      if(!pos) continue
      const kind=event.block?'block':dropped?'landing':'metal'
      if(result.at(-1)?.[1]!==kind||event.ms-result.at(-1)[0]>100)
        result.push([event.ms,kind,dropped?.54:.5,pos.slice(0,2)])
    }
    return result
  }

  stopImpacts() {
    for(const source of this.activeHits) source.stop(this.context.currentTime+.014)
    this.activeHits.clear()
  }

  seek(ms, scrub=false) {
    if(scrub){
      this.stopImpacts()
      this.stopApplause()
    }
    let low=0, high=this.impacts?.length??0
    while(low<high){
      const mid=(low+high)>>>1
      if(this.impacts[mid][0]<=ms) low=mid+1
      else high=mid
    }
    this.cursor=low
  }

  update(frame, robots, screenPan, ms, speed) {
    if(!this.context||this.context.state!=='running'||!this.enabled){this.seek(ms);return}
    const ctx=this.context, now=ctx.currentTime
    const set=(param,value)=>param.setTargetAtTime(value,now,.035)
    const pitch=Math.pow(speed,.15)
    for(const [i,team] of ['blue','yellow'].entries()){
      const car=frame.cars[team], cmd=frame.actions?.[team], motor=this.motors[i]
      const rpm=car.rpm.map(v=>audioClamp(Math.abs(v),0,1250))
      const maxRpm=Math.max(...rpm), throttle=Math.max(Math.abs(cmd?.left??0),Math.abs(cmd?.right??0))
      const deke=robots[team].drive_profile==='deke-z390-1100'
      const running=audioClamp(maxRpm/(deke?930:660),0,1)
      const current=audioClamp((car.power?.[1]??0)/(deke?24:12),0,1)
      const drive=audioClamp(car.power?.[3]??1,0,1)
      const effort=throttle*drive
      const load=effort*current
      const stall=load*(1-running)
      set(motor.pan,screenPan(car.pos))
      set(motor.level,Math.min(.42,.27*Math.pow(running,.64)+.17*stall+.035*effort))
      for(const [side,gear] of motor.gear.entries()){
        set(gear.frequency,(58+rpm[side]*(deke?.39:.49)+side*4)*pitch)
        set(gear.gain,.055+.19*Math.min(1,rpm[side]/(deke?930:660)))
      }
      set(motor.rumble.frequency,(84+94*running+24*current)*pitch)
      set(motor.rumble.gain,.28+.075*running+.18*load)
      set(motor.whine.frequency,((deke?1200:940)+640*running)*pitch)
      set(motor.whine.gain,.005+.010*running+.008*stall)
      set(motor.filter,(305+770*running+310*current)*pitch)
      set(motor.brush,.42+.55*current)
    }
    const maxLag=125*speed
    while(this.cursor<this.impacts.length&&this.impacts[this.cursor][0]<=ms){
      const [time,kind,strength,pos]=this.impacts[this.cursor++]
      if(ms-time<=maxLag) this.playImpact(kind,strength,screenPan([...pos,.06]),speed,time)
    }
  }

  playImpact(kind, strength, pan, speed, time) {
    const variants=this.buffers[kind]
    const variant=Math.abs(Math.round(time))%variants.length
    const weight=audioClamp(strength,0,1)
    const ctx=this.context
    const src=ctx.createBufferSource()
    const gain=ctx.createGain()
    const panner=ctx.createStereoPanner()
    src.buffer=variants[variant]
    src.playbackRate.value=(1.11-.17*weight)*Math.pow(speed,.07)
    gain.gain.value=impactSounds[kind].level*Math.pow(weight,1.35)
    panner.pan.value=pan
    src.connect(gain).connect(panner).connect(this.master)
    this.activeHits.add(src)
    src.onended=()=>{
      this.activeHits.delete(src)
      src.disconnect();gain.disconnect();panner.disconnect()
    }
    src.start()
  }
}
