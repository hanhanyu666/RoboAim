const $=id=>document.getElementById(id)
let renderer=new Renderer($('arena'))
const replayAudio=new ReplayAudio($('audioToggle'))
const insetPanes=[...document.querySelectorAll('[data-inset]')]
const freeCameraButton=document.querySelector('[data-camera="free"]')
const movementKeys=new Set(['KeyW','KeyA','KeyS','KeyD','KeyQ','KeyE'])
const heldKeys=new Set()
let freeNeedsDraw=false
const names={
  climb:'完成登台',drop:'机器人掉台',double_drop:'双方同时掉台',occupation:'占台读秒',
  block:'能量块得分',own_block:'己方能量块掉落',block_unscored:'能量块落地',
  reset_request:'场边申请重启',reset_approved:'裁判批准重启',reset_cancelled:'场边撤回重启',reset:'开始重启',
  reset_unauthorized:'擅自重启',reset_ready:'车辆放回出发区',launch:'场边发车',crew_error:'场边程序异常',
  invalid_start_pose:'摆位越界或无效，使用默认摆位',
  blade_lift:'活动铲被掀起',nose_lift:'车头被顶起',power_limit:'动力受限',
  bms_trip:'BMS 切断动力',bms_recovered:'BMS 恢复供电',
  shutdown:'驱动保护停机',power_recovered:'动力恢复',bot_error:'车载程序异常',bot_recovered:'车载程序恢复',vision_error:'视觉程序异常',
  component_damage_warning:'元器件本体超限',component_damage:'元器件撞落',wire_damage:'线束撞断',
  passive_restart:'消极比赛判罚',both_down_restart:'双方台下重启',
  intrusion:'违规进入赛区',false_start:'提前启动',no_show:'赛前弃权',
  forfeit:'弃权',disqualification:'取消当场资格',
}
const sensorNames={lidar:'激光雷达',edge:'接近开关',edge_yellow:'圆柱黄光电',laser:'单点激光',adc:'红外 ADC',gray:'灰度',
  imu:'惯性测量',encoder:'轮速编码器',power:'电源遥测',tag:'AprilTag',tag_pose:'可见己方块（车体坐标，mm）',camera:'视觉板相机'}
const mountNames={body:'车身',shovel:'前铲',rear:'车尾',fore_aft:'前后',sides:'左右',ring:'环车 12 路'}
const labels={blue:'蓝方',yellow:'黄方'}
const vehicleStates=['等待发车','运行中','等待裁判批准','允许重启','重启中']
const crewActions={wait:'继续观察',request_reset:'申请重启',start:'发车',restart:'执行重启',
  force_reset:'擅自重启',cancel_reset:'撤回重启'}
const starshipName='星河战舰 · 算法基准'
const tunedNames=new Set([starshipName,'星河战舰','逐梦星河 · 仿真调优'])
const feedWindowMs=3000
const resetStarts=new Set(['reset','reset_unauthorized','passive_restart','both_down_restart'])
const resetTransitions=new Set([...resetStarts,'reset_request','reset_approved','reset_cancelled','reset_ready','launch'])
let replay=null, t=0, playing=false, camera='follow', perspective='referee', last=0, index=-1, loadVersion=0
let lastInspection=0
let scoringEvents=[], resetEvents={blue:[],yellow:[]}
const scoreCards=new Map()
let playbackEndedAt=null
let resultDismissed=false
let resultWinner=null
let resultCelebrated=false
let resultApplauded=false

function modelLabelOverride(config) {
  if(config.entrant==='深度求索 DeepSeek'&&config.name==='玄冥'){
    return 'DeepSeek-V4.1-Flash + 无限token超频'
  }
  return ''
}

function clock(ms, decimals=false) {
  const seconds=Math.max(0,ms)/1000
  const stamp=[Math.floor(seconds/60),Math.floor(seconds)%60].map(v=>String(v).padStart(2,'0')).join(':')
  return decimals?stamp+'.'+String(Math.floor(ms%1000/10)).padStart(2,'0'):stamp
}

function eventLabel(e) {
  if(e.kind==='launch'&&e.reason==='crew_unavailable')return '场边程序故障，裁判自动发车'
  if(e.kind==='bms_trip'){
    const reason=e.reason==='undervoltage'?'欠压':'过流'
    return `BMS ${reason}断电 · ${e.battery_current_a} A / ${e.battery_voltage_v} V · ${e.hold_ms} ms`
  }
  if(e.kind==='wire_damage'&&e.device){
    const [kind]=e.device.split(/[./]/)
    const wireNames={near_left:'左侧近光电',near_right:'右侧近光电',far_left:'左侧黄光电',
      far_right:'右侧黄光电',drive:'驱动板',motor:'电机',battery:'电池',controller:'主控板'}
    const device=wireNames[kind]??sensorNames[kind]??e.device
    const reason=Number.isFinite(e.force_n)&&Number.isFinite(e.limit_n)?
      ` · 估算载荷 ${e.force_n.toFixed(1)} N，上限 ${e.limit_n.toFixed(1)} N`:''
    return `${labels[e.team]} · ${device}断线${reason}`
  }
  if(e.kind==='reset'&&e.actor&&e.team&&e.points) return `${labels[e.actor]}开始重启 · ${labels[e.team]}得分`
  const warning=e.kind==='component_damage_warning'
  if((warning||e.kind==='component_damage')&&e.device){
    const [kind,mount,channel]=e.device.split('/')
    const selected=replay?.robots?.[e.team]?.hardware?.modules?.find(module=>module.id===kind)?.kind
    const customName={tag:'标签相机',battery:'电池',drive:'驱动板',controller:'主控板',servo:'舵机',motor:'电机',
      pdb:'分电板','24v':'24 V 稳压','5v':'5 V 稳压','3v3':'3.3 V 稳压'}
    const name=customName[kind]||sensorNames[kind]||customName[e.component_kind]||(selected?selected+' 电源模块':kind)
    const reason=({unsecured_contact:'裸放受撞松脱',unsecured_motion:'裸放滑脱',support_lost:'随支撑脱落',
      cable_tie_break:'扎带受力断裂',cable_tie_slip:'沿扎带滑脱'})[e.mount_mode]
    const failed=e.damage_mode==='housing_fracture'||e.damage_mode==='component_failure'
    const state=warning?`本体超限 ${e.damage_count}/${e.damage_required}`:
      failed?(e.housing_load_type==='crush'?'受挤压失效':'受重击失效'):
      reason||(e.collider==='chassis_inertia'?'受惯性载荷脱落':'撞落')
    const location=channel?' '+channel+' 号':mount&&mount!=='body'?' '+(mountNames[mount]??mount):''
    let limit=''
    if((warning||failed)&&Number.isFinite(e.housing_force_n)&&Number.isFinite(e.housing_moment_nm)){
      if(e.housing_moment_nm/e.housing_moment_limit_nm>e.housing_force_n/e.housing_force_limit_n)
        limit=` · ${e.housing_moment_nm.toFixed(2)} / ${e.housing_moment_limit_nm.toFixed(2)} N·m`
      else limit=` · ${e.housing_force_n.toFixed(0)} / ${e.housing_force_limit_n.toFixed(0)} N`
    }
    const wiring=e.still_operating?' · 仍工作':e.still_wired?' · 仍接线':''
    return `${labels[e.team]} · ${name}${location} ${state}${limit}${wiring}`
  }
  const actor=e.actor||e.team
  const award=e.points&&e.team&&actor!==e.team?' · '+labels[e.team]+(e.points<0?'扣分':'得分'):''
  const landing=e.landed_ms<e.ms?' · '+clock(e.landed_ms,true)+' 落地':''
  return (actor?labels[actor]+' · ':'')+(names[e.kind]||e.kind)+award+landing
}

function scoreDetail(event) {
  const actor=labels[event.actor]
  if(event.kind==='reset'&&actor) return actor+'重启'
  if(event.kind==='passive_restart'&&actor) return actor+'消极比赛'
  if(event.kind==='intrusion'&&actor) return actor+'违规进入赛区'
  if(event.kind==='drop'&&actor) return actor+'掉台'
  if(event.kind==='own_block'&&actor) return actor+'误推己方块'
  if(event.kind==='occupation') return '持续占台'
  if(event.kind==='block') {
    if(event.block==='neutral') return '推下中立块'
    if(labels[event.block]) return '推下'+labels[event.block]+'能量块'
  }
  return names[event.kind]||event.kind
}

function pointsText(points) {
  return points>0?'+'+points:points<0?'−'+Math.abs(points):''
}

function el(tag, text, className) {
  const item=document.createElement(tag)
  if(text!==undefined) item.textContent=text
  if(className) item.className=className
  return item
}

function vehicleHeading(team, status) {
  const heading=el('div',undefined,'car-heading')
  heading.append(el('strong',labels[team]))
  if(status) heading.append(el('span',status))
  return heading
}

function surfaceEcho(hit,team,showPart=false) {
  if(!hit) return '失效'
  const [geometry,distance]=hit
  if(geometry===null) return '无回波'
  const fixed={stage:'擂台',floor:'外圈地面',block_blue_geom:'蓝块',block_yellow_geom:'黄块',block_neutral_geom:'中立块'}
  let label=fixed[geometry]
  if(geometry.startsWith(team+'_')) label='本车'
  else if(geometry.startsWith('blue_')||geometry.startsWith('yellow_')) label='对方车'
  else if(/^wall\d+$/.test(geometry)) label='外墙'
  if(showPart&&(label==='本车'||label==='对方车')) label+=' '+geometry.slice(geometry.indexOf('_')+1)
  return `${label||geometry} ${distance} mm`
}

function downChannel(reading,hit,team,rangeMm) {
  const beyondRange=reading===0&&Number.isFinite(rangeMm)&&Number.isFinite(hit?.[1])&&hit[1]>rangeMm
  return `${reading} · ${surfaceEcho(hit,team,true)}${beyondRange?`（超 ${rangeMm} mm 量程）`:''}`
}

function chassisMotion(frame,previous,team) {
  const car=frame.cars[team], before=previous?.cars?.[team]
  if(!before||car.vehicle_state===4||before.vehicle_state===4||car.pos[2]<0||before.pos[2]<0||
     frame.driver_boot_ms?.[team]!==previous.driver_boot_ms?.[team]) return null
  const dt=(frame.ms-previous.ms)*.001
  if(dt<=0||dt>.10) return null
  const vx=(car.pos[0]-before.pos[0])/dt, vy=(car.pos[1]-before.pos[1])/dt
  const [w,x,y,z]=car.quat
  const fx=1-2*(y*y+z*z), fy=2*(x*y+w*z)
  const length=Math.hypot(fx,fy)
  return {speed:Math.hypot(vx,vy),forward:length>.1?(vx*fx+vy*fy)/length:null}
}

function stageClearance(car) {
  if(car.vehicle_state===4||car.pos[2]<0) return null
  const [x,y]=car.pos
  const dx=Math.abs(x)-1.2,dy=Math.abs(y)-1.2
  const outside=Math.hypot(Math.max(dx,0),Math.max(dy,0))
  return -1000*(outside||Math.max(dx,dy))
}

function invertedMilliseconds(frames) {
  const totals={blue:new Float64Array(frames.length),yellow:new Float64Array(frames.length)}
  for(const [team, times] of Object.entries(totals)){
    for(let i=1;i<frames.length;i++){
      const previous=frames[i-1], car=previous.cars[team]
      const [,qx,qy]=car.quat
      const inverted=qx*qx+qy*qy>.5&&!car.reset_remaining_ms
      times[i]=times[i-1]+(inverted?frames[i].ms-previous.ms:0)
    }
  }
  return totals
}

function metrics(frame,team) {
  const car=frame.cars[team], power=car.power
  const box=el('div',undefined,'car-metrics '+team), grid=el('div',undefined,'metric-grid')
  box.append(vehicleHeading(team,perspective==='referee'?(car.stage?'判定在台':'判定在台下'):'车载指令'))
  const action=frame.actions?.[team]
  const config=replay.robots[team]
  const legacy=config.reference_model==='solidworks-2025'
  const hingedShovel=config.shovel==='lift'
  const activeShovel=hingedShovel&&Boolean(config.servo)
  const shovelType=activeShovel?'升降式':(legacy||hingedShovel?'被动铰接':'固定式')
  const motion=perspective==='referee'?chassisMotion(frame,replay.frames[index-1],team):null
  const values=perspective==='referee'?
    [['母线电压',power[0].toFixed(1)+' V'],['总电流',power[1].toFixed(2)+' A'],
     ['左侧轮速',Math.round(car.rpm[0])+' RPM'],['右侧轮速',Math.round(car.rpm[1])+' RPM'],
     ...(motion?[['车身地速',motion.speed.toFixed(2)+' m/s'],
                 ['车身纵向速度',motion.forward===null?'—':motion.forward.toFixed(2)+' m/s']]:[]),
     ['热量（估算）',Math.round(power[2]*100)+'%'],['动力',Math.round(power[3]*100)+'%'],
     ...(car.bms_remaining_ms?[['BMS 断电剩余',car.bms_remaining_ms+' ms']]:[]),
     ['驱动指令（左 / 右）',action?[action.left,action.right].map(v=>v.toFixed(2)).join(' / '):'—'],
     ['前铲角度',Math.round(car.lift*180/Math.PI)+'°'],
     ['登台结构',config.assist==='rear'?'车尾先上 · 倒车':'车头先上 · 正驶'],
     ['前铲',shovelType]]:
    [['左轮指令',action?.left?.toFixed(2)??'—'],['右轮指令',action?.right?.toFixed(2)??'—'],
     ...(activeShovel?[['升降指令',action?.lift?.toFixed(2)??'—']]:[])]
  if(perspective==='referee'){
    const clearance=stageClearance(car)
    if(clearance!==null) values.push(['车心距台沿',`${Math.round(Math.abs(clearance))} mm${clearance<0?' · 台沿外':''}`])
    const support=Array.isArray(car.wheels)?car.wheels.filter(Boolean).length:null
    if(support!==null) values.push(['车轮支撑',`${support} / ${car.wheels.length}`])
    const inverted=replay.invertedByFrame?.[team]?.[index]
    if(Number.isFinite(inverted)) values.push(['累计倒扣',`${(inverted/1000).toFixed(2)} 秒`])
    const wheelNames={front_left:'左前轮',front_right:'右前轮',rear_left:'左后轮',rear_right:'右后轮'}
    const partName=(geom,side)=>{
      const part=geom.startsWith(side+'_')?geom.slice(side.length+1):geom
      if(part.startsWith('blade_contact_')) return `铲面 ${part.slice(14)}`
      return wheelNames[part]??(part.startsWith('part_')?`构件 ${part.slice(5)}`:part)
    }
    const contacts=frame.ground_contacts?.[team]
    const chassisLoad=surface=>contacts?.[surface]?.some(([geom,force])=>
      force>=4&&!wheelNames[geom.slice(team.length+1)])
    const [,qx,qy]=car.quat
    if(support===0&&!car.stage&&motion&&motion.speed<.07&&qx*qx+qy*qy<.25&&
       chassisLoad('stage')&&chassisLoad('floor')){
      values.push(['底盘托底','擂台与外圈同时托住底盘，车轮悬空'])
    }
    for(const [surface,label] of [['stage','擂台接触（含台沿）'],['floor','外圈地面接触']]){
      const hits=contacts?.[surface]
      if(!hits?.length) continue
      const largest=hits.slice().sort((a,b)=>b[1]-a[1]).slice(0,4)
      const labels=largest.map(([geom,force])=>`${partName(geom,team)} ${force.toFixed(1)} N`)
      values.push([label,labels.join(' / ')])
    }
    const opponent=team==='blue'?'yellow':'blue'
    const vehicleContacts=frame.vehicle_contacts?.slice(0,2)??[]
    for(const [rank,hit] of vehicleContacts.entries()){
      const ownPart=partName(hit[team],team), otherPart=partName(hit[opponent],opponent)
      const description=`${ownPart} ↔ ${otherPart} · ${hit.normal_force_n.toFixed(1)} N · ${clock(hit.ms,true)}`
      values.push([rank===0?'车间接触 · 法向峰值':'车间接触 · 另一部件',description])
    }
    const visual=renderer.status?.(team)
    if(visual) values.push(['车模',visual])
    const envelopes=renderer.envelopes?.(team)??[]
    if(envelopes.length) values.push(['浅蓝半透明件 · 仅有安装尺寸',envelopes.join('、')])
    const raw=frame.firmware_actions?.[team]
    if(raw){
      const mode=frame.control_mode?.[team]
      values.push(['控制来源',({edge:'仿真防掉台',align:'仿真转向',climb:'仿真重登台'})[mode]||'实车固件'])
      if(mode&&mode!=='native') values.push(['原固件指令',[raw.left,raw.right].map(v=>v.toFixed(2)).join(' / ')])
    }else if(legacy){
      values.push(['控制来源','2025 实车移植'])
    }else if(config.drive_profile==='deke-z390-1100'){
      values.push(['控制来源',tunedNames.has(config.name)?'仿真调优固件':'实车固件'])
    }
    for(const [id,history] of Object.entries(frame.observations?.[team]||{})){
      const [kind,mount]=id.split('/')
      const probeLabel={edge:'开关',edge_yellow:'黄光电',gray:'灰度'}[kind]
      if(probeLabel&&history.length){
        const [,readings]=history.at(-1)
        const acquisition=frame.down_hits?.[team]?.[id]
        const configuredRange=config.sensors?.find(sensor=>sensor.id===id)?.switch_range_m
        let rangeMm=kind==='edge'?40:null
        if(kind!=='gray'&&Number.isFinite(configuredRange)) rangeMm=Math.round(configuredRange*1000)
        const channels=acquisition?readings.map((reading,i)=>downChannel(reading,acquisition[1][i],team,rangeMm)):readings
        const stamp=acquisition?` · ${clock(acquisition[0]+(frame.driver_boot_ms?.[team]??0),true)}`:''
        values.push([(mount==='shovel'?'铲底':mountNames[mount]||mount)+' '+probeLabel,channels.join(' / ')+stamp])
      }
      if(kind==='adc'&&history.length) {
        const [sampleTime,readings]=history.at(-1)
        const acquisition=frame.adc_hits?.[team]?.[id]
        const stamp=(acquisition?.[0]??sampleTime)+(frame.driver_boot_ms?.[team]??0)
        const channels=acquisition?readings.map((reading,i)=>`${reading} · ${surfaceEcho(acquisition[1][i],team)}`):readings
        if(mount==='ring'){
          if(acquisition) values.push(['ADC 环形采集',clock(stamp,true)])
          for(const [i,label] of ['前','右','后','左'].entries())
            values.push([`ADC ${label}下 / ${label}上`,channels.slice(i*2,i*2+2).join(' / ')])
          values.push(['ADC 左后 / 右后',channels.slice(8,10).join(' / ')],['ADC 左前 / 右前',channels.slice(10,12).join(' / ')])
        }else if(readings.length===1){
          values.push([`ADC ${mount}`,`${channels[0]} · ${clock(stamp,true)}`])
        }else values.push(['ADC 右 / 前 / 左',channels.join(' / ')])
      }
    }
  }
  for(const [key,value] of values){
    const cell=el('div',key);cell.append(el('b',value));grid.append(cell)
  }
  box.append(grid);return box
}

function crewMetrics(frame,team) {
  for(let i=index;i>=0&&frame.ms-replay.frames[i].ms<=200;i--){
    const sample=replay.frames[i]
    const entry=sample.crew?.[team]
    const status=entry?.status||sample.match?.[team]
    if(!status) continue
    const box=el('div',undefined,'car-metrics '+team), grid=el('div',undefined,'metric-grid')
    box.append(vehicleHeading(team,(entry?'场边 · ':'旧版赛况 · ')+clock(sample.ms,true)))
    const owner=['无人','本方','对方'][status.occupant]
    const blocks=[status.neutral_block_remaining&&'中立',status.own_block_remaining&&'本方',
      status.opponent_block_remaining&&'对方'].filter(Boolean).join(' / ')
    const values=[
      ['剩余时间',clock(status.remaining_ms,true)],['本方 / 对方比分',`${status.own_score} / ${status.opponent_score}`],
      ['本方 / 对方台面',`${status.own_on_stage?'台上':'台下'} / ${status.opponent_on_stage?'台上':'台下'}`],
      ['连续占台',status.occupant?`${owner} ${(status.occupation_ms/1000).toFixed(1)} s`:owner],
      ['剩余能量块',blocks||'无'],['重启费用',`${status.reset_cost} 分`],
    ]
    if(replay.crews?.[team]) values.unshift(['场边队员',replay.crews[team]])
    if(status.own_vehicle_state!==undefined)
      values.push(['车辆状态',vehicleStates[status.own_vehicle_state]+(status.reset_remaining_ms>0?' '+clock(status.reset_remaining_ms,true):'')])
    for(const [label,side] of [['己方','own'],['对方','opponent']]){
      const pos=status[side+'_position'], attitude=status[side+'_attitude'], command=status[side+'_command']
      if(pos!==undefined) values.push([label+' XYZ（m）',pos?[pos.x_m,pos.y_m,pos.z_m].map(v=>v.toFixed(3)).join(' / '):'—'])
      if(attitude!==undefined) values.push([label+'姿态（横滚 / 俯仰 / 航向）',
        attitude?[attitude.roll_deg,attitude.pitch_deg,attitude.yaw_deg].map(v=>v.toFixed(2)+'°').join(' / '):'—'])
      if(command!==undefined) values.push([label+'轮组指令（左 / 右）',
        command?[command.left,command.right].map(v=>v.toFixed(3)).join(' / '):'—'])
    }
    if(entry) values.push(['场边决定',crewActions[entry.action]??(entry.request_reset?'申请重启':status.own_reset_pending?'等待裁判':'继续比赛')])
    for(const [key,value] of values){
      const cell=el('div',key);cell.append(el('b',value));grid.append(cell)
    }
    box.append(grid)
    return box
  }
  return el('p','当前没有场边观测记录。')
}

function pixelTags(data) {
  const tags=[]
  for(let i=0;i+8<data.length;i+=9){
    const points=[]
    for(let j=1;j<=7;j+=2) points.push(`(${data[i+j]}, ${data[i+j+1]})`)
    tags.push(`ID ${data[i]}  ${points.join(' ')}`)
  }
  return tags.join('  |  ')||'未检测到标签'
}

function inspect(frame) {
  const container=$('inspection')
  if(perspective==='referee'){
    container.replaceChildren(metrics(frame,'blue'),metrics(frame,'yellow'))
    return
  }
  if(perspective.endsWith('-crew')){
    container.replaceChildren(crewMetrics(frame,perspective.split('-')[0]))
    return
  }
  container.replaceChildren(metrics(frame,perspective))
  const observations=frame.observations?.[perspective]
  if(!observations) return
  for(const [id,history] of Object.entries(observations)){
    const [kind,channel]=id.split('/')
    const mount=replay.robots[perspective].sensors?.find(entry=>entry.id===id)?.mount??channel
    const label=mountNames[mount]||mount
    const tagPixels=kind==='camera'||kind==='tag'
    const sensor=el('div',undefined,'sensor')
    const stamp=history.at(-1)
    sensor.append(el('strong',(tagPixels?'AprilTag 像素角点':sensorNames[kind]||kind)+' · '+(channel===mount?label:label+' / '+channel)))
    sensor.append(el('small',stamp?clock(stamp[0],true):'等待采样'))
    if(stamp){
      const data=stamp[1]
      const text=tagPixels?pixelTags(data):kind==='lidar'?data.filter(n=>n>=0).length+'/'+data.length+' 个有效距离点':
        kind==='adc'?history.map(h=>h[1].join(' / ')).join('  |  '):data.join(' / ')
      sensor.append(el('code',text))
    }
    container.append(sensor)
  }
}

function findFrame(ms) {
  let a=0,b=replay.frames.length-1
  while(a<b){
    const mid=Math.ceil((a+b)/2)
    if(replay.frames[mid].ms<=ms) a=mid
    else b=mid-1
  }
  return a
}

function sampledTimeAt(ms) {
  const preceding=findFrame(ms)
  const frame=replay.frames[preceding]
  const following=replay.frames[preceding+1]
  return following&&frame.ms<ms?following.ms:frame.ms
}

const lerp=(a,b,f)=>a+(b-a)*f

function interpolatePose(a,b,f) {
  let dot=a.quat.reduce((sum,v,i)=>sum+v*b.quat[i],0)
  const sign=dot<0?-1:1
  dot=Math.min(1,Math.abs(dot))
  let quat
  if(dot>.9995){
    quat=a.quat.map((v,i)=>lerp(v,sign*b.quat[i],f))
    const length=Math.hypot(...quat)
    quat=quat.map(v=>v/length)
  }else{
    const theta=Math.acos(dot), scale=Math.sin(theta)
    const left=Math.sin((1-f)*theta)/scale, right=sign*Math.sin(f*theta)/scale
    quat=a.quat.map((v,i)=>left*v+right*b.quat[i])
  }
  return {pos:a.pos.map((v,i)=>lerp(v,b.pos[i],f)),quat}
}

// Only the scene interpolates. The clock, scores, and sensor panel use recorded samples.
function visualFrame(frame, next) {
  if(!next||t<=frame.ms) return frame
  const f=(t-frame.ms)/(next.ms-frame.ms)
  const cars={}
  for(const team of Object.keys(labels)){
    const a=frame.cars[team], b=next.cars[team]
    const debris=a.debris&&Object.fromEntries(Object.entries(a.debris).map(([name,piece])=>
      [name,b.debris?.[name]?interpolatePose(piece,b.debris[name],f):piece]))
    if((a.vehicle_state===4)!==(b.vehicle_state===4)||
       (frame.driver_boot_ms&&next.driver_boot_ms&&frame.driver_boot_ms[team]!==next.driver_boot_ms[team])){
      cars[team]={...a,debris}
      continue
    }
    const wheels=a.wheel_angles?.map((angle,i)=>{
      const delta=(b.wheel_angles?.[i]??angle)-angle
      return angle+f*Math.atan2(Math.sin(delta),Math.cos(delta))
    })
    // Keep discrete state from this sample. Only pose and joint angles interpolate.
    const released_wire_paths=a.released_wire_paths&&Object.fromEntries(Object.entries(a.released_wire_paths).map(([index,points])=>{
      const next=b.released_wire_paths?.[index]
      return [index,next?.length===points.length?points.map((point,i)=>point.map((v,j)=>lerp(v,next[i][j],f))):points]
    }))
    cars[team]={...a,...interpolatePose(a,b,f),lift:lerp(a.lift,b.lift,f),wheel_angles:wheels,debris,released_wire_paths}
  }
  const blocks={}
  for(const [name,a] of Object.entries(frame.blocks)){
    const b=next.blocks[name]
    if(b){
      const pose=interpolatePose({pos:a[0],quat:a[1]},{pos:b[0],quat:b[1]},f)
      blocks[name]=[pose.pos,pose.quat]
    }else blocks[name]=a
  }
  return {cars,blocks}
}

function setText(id, value) {
  const node=$(id), text=String(value)
  if(node.textContent!==text) node.textContent=text
}

function updateTeamStatus(team, frame) {
  const car=frame.cars[team]
  const resetting=car.vehicle_state===4
  $(team+'Team').classList.toggle('resetting',resetting)
  setText(team+'Status',resetting?'重启中':car.vehicle_state===0?'等待发车':car.stage?'台上':'台下')
}

function resetProgress(team,frame) {
  const event=resetEvents[team].findLast(entry=>entry.visibleAt<=frame.ms)?.event
  if(!event) return null
  const who=labels[team], {kind}=event
  if(kind==='reset_request') return {label:`${who}申请重启，等待裁判`}
  if(kind==='reset_approved') return {label:`裁判批准${who}重启`}
  if(!resetStarts.has(kind)) return null
  const car=frame.cars[team]
  if(car.vehicle_state!==4) return null
  const label={reset:`${who}申请重启，执行中`,reset_unauthorized:`${who}擅自重启`,
    passive_restart:`裁判判令${who}重启`,both_down_restart:`裁判判令${who}重启`}[kind]
  return {kind,team,label,remaining:car.reset_remaining_ms}
}

function countdownSeconds(ms) {
  return `${(Math.ceil(ms/100)/10).toFixed(1)} s`
}

function renderBothDownCountdown(frame) {
  const remaining=frame.both_down_restart_ms
  const visible=remaining>0&&frame.ms<replay.duration_ms
  $('bothDownNotice').hidden=!visible
  if(visible) setText('bothDownCountdown',countdownSeconds(remaining))
}

function renderResetNotice(frame) {
  const active=Object.keys(labels).map(team=>resetProgress(team,frame)).filter(Boolean)
  const notice=$('resetNotice')
  notice.hidden=!active.length
  if(!active.length){
    setText('resetLabel','')
    setText('resetCountdown','')
    return
  }
  const bothDown=active.length===2&&active.every(entry=>entry.kind==='both_down_restart')
  const timed=active.filter(entry=>entry.remaining!==undefined)
  const countdown=bothDown?countdownSeconds(Math.max(...timed.map(entry=>entry.remaining))):
    timed.map(entry=>`${active.length>1?labels[entry.team]+' ':''}${countdownSeconds(entry.remaining)}`).join(' / ')
  setText('resetLabel',bothDown?'裁判判令双方重启':active.map(entry=>entry.label).join(' / '))
  setText('resetCountdown',countdown?' · '+countdown:'')
}

function renderScoreFeed(now) {
  const recent=[]
  for(let i=scoringEvents.findLastIndex(entry=>entry.visibleAt<=now);i>=0;i--){
    const entry=scoringEvents[i]
    if(now-entry.visibleAt>=feedWindowMs) break
    recent.push(entry)
  }
  const feed=$('scoreFeed')
  feed.hidden=!recent.length
  for(const [entry,item] of scoreCards){
    if(recent.includes(entry)) continue
    item.remove()
    scoreCards.delete(entry)
  }
  for(const [i,entry] of recent.entries()){
    let item=scoreCards.get(entry)
    if(!item){
      const {event}=entry
      item=el('li')
      const card=el('button',undefined,'feed-card glass '+event.team)
      card.type='button'
      card.title=clock(event.ms,true)+' · '+eventLabel(event)
      card.append(el('span',labels[event.team],'feed-team'),el('span',scoreDetail(event),'feed-text'),
        el('b',pointsText(event.points),'feed-delta'+(event.points<0?' negative':'')))
      card.addEventListener('click',()=>seekEvent(event))
      item.append(card)
      scoreCards.set(entry,item)
    }
    if(feed.children[i]!==item) feed.insertBefore(item,feed.children[i]??null)
    item.firstElementChild.style.setProperty('--remaining',1-(now-entry.visibleAt)/feedWindowMs)
  }
}

function setPanel(open, focus=false) {
  $('details').hidden=!open
  $('panelToggle').setAttribute('aria-expanded',String(open))
  draw(true,0)
  if(focus) (open?$('panelClose'):$('panelToggle')).focus()
}

function updatePlaybackState() {
  const state=!replay?'empty':playing?'playing':t>=replay.duration_ms?'ended':'paused'
  const label={empty:'等待回放',playing:'回放中',ended:'回放结束',paused:'已暂停'}[state]
  const indicator=$('playbackState')
  indicator.dataset.state=state
  indicator.title=label
  setText('playbackState',label)
}

function insetRects() {
  if($('insetViews').hidden||!$('details').hidden) return []
  const canvas=$('arena').getBoundingClientRect()
  return insetPanes.flatMap(pane=>{
    const {left,top,width,height}=pane.getBoundingClientRect()
    return width&&height?[{mode:pane.dataset.inset,x:left-canvas.left,y:top-canvas.top,width,height}]:[]
  })
}

function prepareResult(record) {
  const lastScores=record.frames.at(-1).scores
  const blue=record.scores?.blue??lastScores[0]
  const yellow=record.scores?.yellow??lastScores[1]
  const outcome=Object.hasOwn(record,'winner')?record.winner:(blue===yellow?'draw':blue>yellow?'blue':'yellow')
  resultWinner=Object.hasOwn(labels,outcome)?outcome:null
  resultDismissed=false
  resetCelebration()
  $('matchResult').dataset.outcome=resultWinner??'neutral'
  const neutralTitles={draw:'双方战平',double_loss:'双方判负',review_required:'等待裁判复核'}
  setText('resultTitle',resultWinner?labels[resultWinner]+'获胜':neutralTitles[outcome]??'本场无有效结果')
  setText('resultBlue',blue)
  setText('resultYellow',yellow)
  $('resultIdentity').hidden=!resultWinner
  $('resultHero').hidden=!resultWinner
  if(resultWinner){
    const config=record.robots[resultWinner]
    const vehicle=$(resultWinner+'Name').textContent
    setText('resultVehicle',vehicle)
    setText('resultEntrant',modelLabelOverride(config)||config.entrant||'未登记队伍名')
    $('resultVehicleImage').setAttribute('aria-label',vehicle+'车辆三维展示')
  }
  const points=record.league_points
  const pointsText=points?`循环赛积分　蓝方 ${points.blue} 分 · 黄方 ${points.yellow} 分`:outcome==='review_required'?'本局循环赛积分待定':''
  setText('resultPoints',pointsText)
  $('resultPoints').hidden=!pointsText
  let reason=''
  if(outcome==='review_required'){
    reason='两次对局的车载故障记录不一致'
  }else if(record.forfeits){
    const causes={unrecovered_bot_error:'车载程序未恢复',disqualification:'被取消当场资格',
      forfeit:'弃权',no_show:'未到场',false_start:'连续提前启动'}
    reason=Object.entries(record.forfeits).map(([side,items])=>
      labels[side]+' · '+items.map(item=>causes[item]??item).join('、')).join('；')
  }else{
    const ruling=record.events.findLast(event=>
      ['forfeit','no_show','disqualification'].includes(event.kind)&&(event.actor??event.team)!==resultWinner)
    reason=ruling?eventLabel(ruling):resultWinner&&Object.keys(record.errors??{}).length?'对方控制程序异常':''
  }
  setText('resultReason',reason)
  $('resultReason').hidden=!reason
}

function resetCelebration() {
  resultCelebrated=false
  resultApplauded=false
  $('resultConfetti').replaceChildren()
}

function celebrateResult() {
  if(resultCelebrated||!resultWinner) return
  resultCelebrated=true
  if(matchMedia('(prefers-reduced-motion: reduce)').matches) return

  const layer=$('resultConfetti'),width=layer.clientWidth,height=layer.clientHeight
  const colors=['#ffd378','#f796d6','#ff9571','#78e6ff','#94fac7','#a998fc','#f3f6ff']
  const particles=document.createDocumentFragment()
  for(let i=0;i<64;i++){
    const paper=el('span',undefined,'result-paper')
    const side=i%2===0?-1:1
    const reach=Math.min(width*.19,260)
    const rise=Math.min(height*.59,285)
    const drift=side*reach*(.29+Math.random()*.85)
    const spin=(Math.random()>.5?1:-1)*(340+Math.random()*510)
    paper.style.setProperty('--paper-x',side<0?'28%':'72%')
    paper.style.setProperty('--paper-y',62+Math.random()*10+'%')
    paper.style.setProperty('--paper-color',colors[(i+Math.floor(i/2))%colors.length])
    paper.style.setProperty('--paper-width',5+Math.random()*8+'px')
    paper.style.setProperty('--paper-shape',i%7===0?'50%':'1px')
    paper.style.setProperty('--paper-apex-x',drift+'px')
    paper.style.setProperty('--paper-apex-y',-rise*(.52+Math.random()*.55)+'px')
    paper.style.setProperty('--paper-end-x',drift*1.75+'px')
    paper.style.setProperty('--paper-end-y',height*(.25+Math.random()*.26)+'px')
    paper.style.setProperty('--paper-spin',spin+'deg')
    paper.style.setProperty('--paper-delay',.07+(i>47?.28:0)+Math.random()*.31+'s')
    paper.style.setProperty('--paper-duration',1.65+Math.random()*.94+'s')
    particles.append(paper)
  }
  layer.append(particles)
}

function updateResult() {
  const ended=t>=replay.duration_ms
  $('matchResult').hidden=!ended||resultDismissed
  $('showResult').hidden=!ended||!resultDismissed
  if(ended&&!resultDismissed&&resultWinner){
    renderer.paintPortrait($('resultVehicleImage'),resultWinner,replay.robots[resultWinner])
    celebrateResult()
  }
}

function dismissResult() {
  resultDismissed=true
  $('resultConfetti').replaceChildren()
  replayAudio.stopApplause()
  updateResult()
  $('showResult').focus()
}

function draw(force=false, followMs=null) {
  if(!replay){renderer.paint(null,null,camera,perspective);return}
  const selected=findFrame(t)
  const changed=selected!==index
  index=selected
  const frame=replay.frames[index]
  const lidarId=replay.robots[perspective]?.sensors?.find(sensor=>sensor.kind==='lidar')?.id
  const scan=frame.observations?.[perspective]?.[lidarId]?.at(-1)
  const bootMs=frame.driver_boot_ms?.[perspective]||0
  const scanPose=scan&&replay.frames[findFrame(bootMs+scan[0])].cars[perspective]
  // The overlay uses the installed pose. Released sensors still have telemetry.
  const detached=frame.cars[perspective]?.debris?.[lidarId]||scanPose?.debris?.[lidarId]
  const lidar=scanPose&&!detached?{id:lidarId,points:scan[1],pose:scanPose}:null
  renderer.paint(visualFrame(frame,replay.frames[index+1]),replay.robots,camera,perspective,lidar,followMs,insetRects())
  updateResult()
  if(!force&&!changed) return
  setText('blueScore',frame.scores[0])
  setText('yellowScore',frame.scores[1])
  for(const team of ['blue','yellow']) updateTeamStatus(team,frame)
  renderResetNotice(frame)
  renderBothDownCountdown(frame)
  setText('time',clock(replay.duration_ms-frame.ms))
  setText('elapsed',clock(frame.ms,true))
  const [owner,seconds]=frame.occupation
  $('occupation').hidden=!owner
  setText('occupation',owner?labels[owner]+'占台 '+(seconds%10).toFixed(1)+' s':'')
  renderScoreFeed(playbackEndedAt===null?frame.ms:replay.duration_ms+performance.now()-playbackEndedAt)
  const current=replay.events.findLast(e=>e.ms<=frame.ms)
  const hide=!(current&&!current.points&&frame.ms-current.ms<1450&&
    ($('resetNotice').hidden||!resetTransitions.has(current.kind)))
  if($('annotation').hidden!==hide) $('annotation').hidden=hide
  setText('annotation',current?eventLabel(current):'')
  const now=performance.now()
  if(!$('details').hidden&&!$('telemetry').hidden&&(force||!playing||now-lastInspection>=100)){
    inspect(frame)
    lastInspection=now
  }
}

function setTime(ms, followMs=null) {
  if(!replay) return
  if(followMs===null) playbackEndedAt=null
  t=Math.max(0,Math.min(replay.duration_ms,ms))
  if(t<replay.duration_ms){
    resultDismissed=false
    if($('resultConfetti').firstChild) $('resultConfetti').replaceChildren()
  }
  $('seek').value=t
  draw(followMs===null,followMs)
  if(followMs===null){
    replayAudio.seek(t,true)
    updatePlaybackState()
  }
}

function seekEvent(event) {
  play(false)
  const stamp=event.landed_ms??event.ms
  setTime(sampledTimeAt(stamp))
  $('annotation').hidden=Boolean(event.points&&stamp===event.ms)
  setText('annotation',eventLabel(event))
}

function play(value) {
  if(!replay||!replay.duration_ms) return
  const wasPlaying=playing
  playing=value
  replayAudio.setPlaying(playing)
  if(playing) void replayAudio.unlock()
  $('playIcon').setAttribute('href',playing?'#icon-pause':'#icon-play')
  $('play').setAttribute('aria-label',playing?'暂停':'播放')
  updatePlaybackState()
  last=performance.now()
  if(wasPlaying&&!playing) draw(true,0)
}

function animate(now) {
  const delta=Math.max(0,now-last)
  if(camera==='free'&&heldKeys.size){
    const forward=Number(heldKeys.has('KeyW'))-Number(heldKeys.has('KeyS'))
    const right=Number(heldKeys.has('KeyD'))-Number(heldKeys.has('KeyA'))
    const up=Number(heldKeys.has('KeyE'))-Number(heldKeys.has('KeyQ'))
    const length=Math.hypot(forward,right,up)
    if(length){
      const step=Math.min(delta,50)*.0009/length
      renderer.moveFree(forward*step,right*step,up*step)
      freeNeedsDraw=true
    }
  }
  if(playing&&replay){
    const wasBeforeEnd=t<replay.duration_ms
    const speed=Number($('speed').value)
    setTime(t+delta*speed,delta)
    replayAudio.update(replay.frames[index],replay.robots,pos=>renderer.screenPan?.(pos)??0,t,speed)
    if(t>=replay.duration_ms){
      play(false)
      playbackEndedAt=now
      if(wasBeforeEnd&&resultWinner&&!resultApplauded){
        resultApplauded=true
        replayAudio.playApplause()
      }
    }
  }else if(freeNeedsDraw) draw()
  if(playbackEndedAt!==null&&scoreCards.size) renderScoreFeed(replay.duration_ms+now-playbackEndedAt)
  freeNeedsDraw=false
  last=now
  requestAnimationFrame(animate)
}

function display(record,filename,start=0) {
  if(!Array.isArray(record.frames)||!record.frames.length
      ||!Array.isArray(record.events)||!record.robots?.blue||!record.robots?.yellow
      ||!Number.isFinite(record.duration_ms)||record.duration_ms<0
      ||['blue','yellow'].some(team=>{
        const zone=record.start_zones?.[team]
        return !Array.isArray(zone)||zone.length!==4||!zone.every(Number.isFinite)||zone[2]<=0||zone[3]<=0
      }))
    throw new Error('请选择本赛场生成的回放文件。')
  play(false)
  replay={...record,invertedByFrame:invertedMilliseconds(record.frames)}
  renderer.setStageEdge(true)
  renderer.setStartZones(record.start_zones)
  replayAudio.load(record)
  index=-1
  resetEvents={blue:[],yellow:[]}
  scoringEvents=replay.events.filter(e=>e.points&&labels[e.team])
    .map(event=>({event,visibleAt:sampledTimeAt(event.ms)}))
  scoreCards.clear()
  $('scoreFeed').hidden=true
  $('scoreFeed').replaceChildren()
  $('loadError').hidden=true
  setText('fileName',filename+' · 裁判 '+record.ruleset_id.slice(0,8))
  $('fileName').hidden=false
  $('empty').hidden=true
  $('inset').hidden=false
  for(const team of ['blue','yellow']){
    const config=replay.robots[team]
    setText(team+'Name',config.name)
    $(team+'Name').title=config.name
    const entrant=modelLabelOverride(config)||config.ai_model||config.entrant||''
    setText(team+'Entrant',entrant)
    $(team+'Entrant').title=entrant
    $(team+'Entrant').hidden=!entrant
  }
  prepareResult(record)
  $('seek').max=replay.duration_ms
  for(const id of ['play','prev','next','seek','speed']) $(id).disabled=!replay.duration_ms
  setText('duration',' / '+clock(replay.duration_ms))
  setText('eventCount',replay.events.length)
  $('events').replaceChildren()
  $('markers').replaceChildren()
  for(const e of replay.events){
    if(resetTransitions.has(e.kind)){
      const actor=e.actor||e.team
      const teams=e.kind==='both_down_restart'&&!actor?Object.keys(labels):[actor]
      for(const team of teams) resetEvents[team]?.push({event:e,visibleAt:sampledTimeAt(e.ms)})
    }
    const row=el('button',undefined,'event '+(e.team||''))
    row.type='button'
    row.append(el('time',clock(e.ms,true)),el('span',eventLabel(e)),el('b',pointsText(e.points),e.points<0?'negative':''))
    row.addEventListener('click',()=>{
      $('events').querySelector('[aria-current="true"]')?.removeAttribute('aria-current')
      row.setAttribute('aria-current','true')
      seekEvent(e)
    })
    $('events').append(row)
    if(e.points||['blade_lift','nose_lift','shutdown','power_limit','bms_trip','bms_recovered','reset_approved','reset_ready','launch',
      'component_damage_warning','component_damage','wire_damage','both_down_restart','disqualification'].includes(e.kind)){
      const mark=el('button',undefined,e.team)
      mark.type='button';mark.style.left=(100*e.ms/Math.max(1,replay.duration_ms))+'%'
      mark.title=clock(e.ms,true)+' '+eventLabel(e)
      mark.setAttribute('aria-label',mark.title)
      mark.addEventListener('click',()=>seekEvent(e))
      $('markers').append(mark)
    }
  }
  if(!replay.events.length) $('events').textContent='本局暂无事件'
  setTime(start)
}

async function unpack(bytes) {
  if(bytes[0]===31&&bytes[1]===139){
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
    return JSON.parse(await new Response(stream).text())
  }
  return JSON.parse(new TextDecoder().decode(bytes))
}

async function isArchivedReplay(bytes,rulesetId) {
  if(!rulesetId||!globalThis.crypto?.subtle) return false
  try {
    const response=await fetch(new URL('../halftime/replay-fingerprints.json',location.href),{cache:'no-store'})
    if(!response.ok) return false
    const fingerprints=await response.json()
    const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))
    const hash=Array.from(digest,byte=>byte.toString(16).padStart(2,'0')).join('')
    return fingerprints[hash]===rulesetId
  }catch {
    return false
  }
}

async function readCurrentReplay(bytes) {
  if(!['http:','https:'].includes(location.protocol))
    throw new Error('请通过回放服务打开页面。')
  const response=await fetch(new URL('ruleset.json',location.href),{cache:'no-store'})
  if(!response.ok) throw new Error('无法确认当前裁判，请重启回放服务。')
  const current=await response.json()
  const record=await unpack(bytes)
  if(!current.ruleset_id||record?.format!==current.format
      ||(record.ruleset_id!==current.ruleset_id&&!await isArchivedReplay(bytes,record.ruleset_id)))
    throw new Error('这份回放的裁判与当前裁判不同，请用当前裁判重新跑赛。')
  return record
}

function fail(error) {
  setText('loadError',error.message)
  $('loadError').hidden=false
  if(!replay) $('empty').querySelector('span').textContent=error.message
}

$('openReplay').addEventListener('click',()=>$('file').click())
$('panelToggle').addEventListener('click',()=>setPanel($('details').hidden,true))
$('panelClose').addEventListener('click',()=>setPanel(false,true))
$('closeResult').addEventListener('click',dismissResult)
$('resultConfetti').addEventListener('animationend',e=>e.target.remove())
$('showResult').addEventListener('click',()=>{
  resultDismissed=false
  updateResult()
  $('closeResult').focus()
})
$('insetToggle').addEventListener('click',()=>{
  const open=$('insetViews').hidden
  $('insetViews').hidden=!open
  $('insetToggle').setAttribute('aria-expanded',String(open))
  $('insetToggle').setAttribute('aria-label',open?'收起辅助机位':'展开辅助机位')
  draw(true,0)
})
for(const button of document.querySelectorAll('[data-detail]')) button.addEventListener('click',()=>{
  const detail=button.dataset.detail
  for(const other of document.querySelectorAll('[data-detail]')) other.setAttribute('aria-pressed',String(other===button))
  $('telemetry').hidden=detail!=='telemetry'
  $('history').hidden=detail!=='history'
  if(detail==='telemetry'&&replay) inspect(replay.frames[index])
})
$('file').addEventListener('change',async e=>{
  const file=e.target.files[0]
  if(!file) return
  e.target.value=''
  const version=++loadVersion
  try{
    const record=await readCurrentReplay(new Uint8Array(await file.arrayBuffer()))
    if(version===loadVersion) display(record,file.name)
  }catch(error){if(version===loadVersion) fail(error)}
})
$('play').addEventListener('click',()=>{
  if(replay&&t>=replay.duration_ms){
    resetCelebration()
    setTime(0)
  }
  play(!playing)
})
$('audioToggle').addEventListener('click',()=>replayAudio.toggle())
$('seek').addEventListener('input',e=>setTime(Number(e.target.value)))
function step(direction){
  if(!replay) return
  play(false)
  const frames=replay.frames, current=frames[index].ms
  let next=index+direction
  while(frames[next]?.ms===current) next+=direction
  setTime(frames[next]?.ms??current)
}
$('prev').addEventListener('click',()=>step(-1))
$('next').addEventListener('click',()=>step(1))
for(const key of ['camera','perspective']){
  const buttons=[...document.querySelectorAll('[data-'+key+']')]
  for(const button of buttons) button.addEventListener('click',()=>{
    for(const other of buttons) other.setAttribute('aria-pressed',String(other===button))
    if(key==='camera'){
      camera=button.dataset.camera
      heldKeys.clear()
      const free=camera==='free', canvas=$('arena')
      canvas.classList.toggle('free-camera',free)
      $('freeCameraHelp').hidden=!free
      if(free) canvas.focus({preventScroll:true})
      for(const pane of insetPanes) pane.hidden=pane.dataset.inset===camera
      draw(true)
    }else{
      perspective=button.dataset.perspective
      $('inspection').scrollTop=0
      setPanel(true)
    }
  })
}
document.addEventListener('keydown',e=>{
  if(e.code==='Escape'&&!$('details').hidden){setPanel(false,true);return}
  if(e.code==='Escape'&&!$('matchResult').hidden){dismissResult();return}
  if(['INPUT','BUTTON','SELECT','A'].includes(e.target.tagName)) return
  if(camera==='free'&&movementKeys.has(e.code)&&!e.ctrlKey&&!e.altKey&&!e.metaKey){
    e.preventDefault()
    heldKeys.add(e.code)
    return
  }
  if(e.code==='Space'){e.preventDefault();$('play').click()}
  if(e.code==='ArrowLeft')step(-1)
  if(e.code==='ArrowRight')step(1)
})
document.addEventListener('keyup',e=>heldKeys.delete(e.code))
window.addEventListener('blur',()=>heldKeys.clear())
document.addEventListener('visibilitychange',()=>{if(document.hidden) heldKeys.clear()})

function installFreeCameraControls(canvas) {
  let drag=null
  canvas.tabIndex=-1
  canvas.setAttribute('aria-describedby','freeCameraHelp')
  canvas.addEventListener('pointerdown',e=>{
    if(camera!=='free'||e.button!==0||drag) return
    e.preventDefault()
    canvas.focus({preventScroll:true})
    canvas.setPointerCapture(e.pointerId)
    drag={id:e.pointerId,x:e.clientX,y:e.clientY}
  })
  canvas.addEventListener('pointermove',e=>{
    if(camera!=='free'||drag?.id!==e.pointerId) return
    renderer.lookFree(e.clientX-drag.x,e.clientY-drag.y)
    drag.x=e.clientX;drag.y=e.clientY
    freeNeedsDraw=true
  })
  for(const event of ['pointerup','pointercancel','lostpointercapture']){
    canvas.addEventListener(event,e=>{if(drag?.id===e.pointerId) drag=null})
  }
  canvas.addEventListener('wheel',e=>{
    if(camera!=='free') return
    e.preventDefault()
    const scale=[.002,.025,.28][e.deltaMode]??.002
    renderer.moveFree(Math.max(-.35,Math.min(.35,-e.deltaY*scale)),0,0,true)
    freeNeedsDraw=true
  },{passive:false})
}
const resizeObserver=new ResizeObserver(()=>draw(true))
resizeObserver.observe($('arena'))
requestAnimationFrame(animate)
const params=new URLSearchParams(location.search)
const path=params.get('replay')||'../output/latest.json.gz'
const url=new URL(path,location.href)
const start=Number(params.get('t'))*1000
const initialCamera=params.get('camera')
if(['follow','arena','top','blue','yellow'].includes(initialCamera))
  document.querySelector('[data-camera="'+initialCamera+'"]').click()
const initialPerspective=params.get('perspective')
if(['referee','blue','yellow','blue-crew','yellow-crew'].includes(initialPerspective))
  document.querySelector('[data-perspective="'+initialPerspective+'"]').click()
if((location.protocol==='http:'||location.protocol==='https:')&&url.origin===location.origin) {
  import('./cad-render.js?v=1.75').then(({CADRenderer})=>{
    const old=$('arena')
    const canvas=old.cloneNode(false)
    const cad=new CADRenderer(canvas,()=>draw(true))
    cad.setStageEdge(true)
    cad.setStartZones(replay?.start_zones)
    resizeObserver.unobserve(old)
    old.replaceWith(canvas)
    renderer=cad
    installFreeCameraControls(canvas)
    freeCameraButton.hidden=false
    resizeObserver.observe(canvas)
    if(initialCamera==='free') freeCameraButton.click()
    else draw(true)
  }).catch(error=>{
    console.warn('WebGL replay unavailable',error)
    $('mapViewNotice').hidden=false
    for(const button of document.querySelectorAll('[data-camera="blue"],[data-camera="yellow"]')) button.hidden=true
  })
  const version=loadVersion
  fetch(url,{cache:'no-store'}).then(async response=>{
    if(!response.ok){
      if(params.has('replay')) throw new Error('无法打开指定回放（'+response.status+'）')
      return
    }
    const record=await readCurrentReplay(new Uint8Array(await response.arrayBuffer()))
    if(version===loadVersion) display(record,url.pathname.split('/').at(-1),Number.isFinite(start)?start:0)
  }).catch(error=>{if(version===loadVersion) fail(error)})
}
if(location.protocol==='file:'){
  $('mapViewNotice').hidden=false
  for(const button of document.querySelectorAll('[data-camera="blue"],[data-camera="yellow"]')) button.hidden=true
}
