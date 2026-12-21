const TAU = Math.PI * 2
const WALL_HEIGHT = .20
const teams = teamPaint
const referenceDrive = config => config.drive_profile==='deke-z390-1100'
const faces = [[0,1,2,3],[4,7,6,5],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]]
const identity = p => p
const add = (a,b) => a.map((v,i) => v+b[i])
const sub = (a,b) => a.map((v,i) => v-b[i])
const dot = (a,b) => a.reduce((sum,v,i) => sum+v*b[i],0)
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
const shade = (hex,f) => '#' + [1,3,5].map(i=>Math.min(255,Math.round(parseInt(hex.slice(i,i+2),16)*f)).toString(16).padStart(2,'0')).join('')
const transform = ([x,y,z],[w,a,b,c]) => p => {
  const u = [a,b,c], uv = cross(u,p), uuv = cross(u,uv)
  return add([x,y,z],p.map((v,i)=>v+2*(w*uv[i]+uuv[i])))
}

// Orthographic projection keeps both screen coordinates and depth affine on a face.
function depthPlane(points) {
  const [origin, next] = points
  const [dx, dy, dz] = sub(next, origin)
  for (const point of points.slice(2)) {
    const [ex, ey, ez] = sub(point, origin)
    const area = dx * ey - dy * ex
    if (Math.abs(area) < 1e-7) continue
    const xSlope = (dz * ey - dy * ez) / area
    const ySlope = (dx * ez - dz * ex) / area
    return (x, y) => origin[2] + (x - origin[0]) * xSlope + (y - origin[1]) * ySlope
  }
  return null
}

function clipPolygon(points, signedDistance) {
  const clipped = []
  let previous = points.at(-1)
  let before = signedDistance(previous)
  for (const current of points) {
    const after = signedDistance(current)
    if ((before >= 0) !== (after >= 0)) {
      const fraction = before / (before - after)
      clipped.push(previous.map((v, i) => v + (current[i] - v) * fraction))
    }
    if (after >= 0) clipped.push(current)
    previous = current
    before = after
  }
  return clipped
}

function screenBounds(points) {
  const x = points.map(p => p[0]), y = points.map(p => p[1])
  return [Math.min(...x), Math.min(...y), Math.max(...x), Math.max(...y)]
}

function addPolygon(path, points) {
  points.forEach(([x, y], i) => i ? path.lineTo(x, y) : path.moveTo(x, y))
  path.closePath()
}

class CarNameplates {
  constructor(canvas) {
    this.root=canvas.parentElement?.querySelector('.car-nameplates')
    if(!this.root){
      this.root=document.createElement('div')
      this.root.className='car-nameplates'
      this.root.setAttribute('aria-label','车身队色标记')
      this.root.hidden=true
      for(const [team,side] of [['blue','蓝'],['yellow','黄']]){
        const node=document.createElement('span')
        node.className='car-nameplate '+team
        node.dataset.team=team
        node.textContent=side
        this.root.append(node)
      }
      canvas.after(this.root)
    }
    this.entries=[...this.root.children]
  }

  update(anchors, width, height) {
    this.root.hidden=!anchors
    if(!anchors) return
    for(const node of this.entries){
      const [x,y]=anchors[node.dataset.team]??[]
      node.hidden=!Number.isFinite(x)||!Number.isFinite(y)||x<10||x>width-10||y<10||y>height-10
      if(!node.hidden)
        node.style.transform='translate('+Math.round(x-10)+'px,'+Math.round(y-10)+'px)'
    }
  }
}

class Renderer {
  constructor(canvas) {
    this.canvas=canvas
    this.ctx=canvas.getContext('2d')
    this.nameplates=new CarNameplates(canvas)
    this.setStartZones()
  }

  setStartZones(zones) {
    this.startZones=zones||{blue:[-1.595,.6,.40,.50],yellow:[1.595,-.6,.40,.50]}
  }

  setStageEdge(vertical) {
    this.verticalEdge=vertical
  }

  face(points,color,edge=null,lit=false) {
    let brightness=1
    if(lit) {
      const n=cross(sub(points[1],points[0]),sub(points[2],points[0]))
      const length=Math.hypot(...n)||1
      brightness=.56+.40*Math.abs(dot(n,[.34,-.31,.89])/length)
      if(n[2]>0 && Math.abs(n[2])/length>.7) brightness=1
    }
    const projected = points.map(this.project)
    this.faces.push({points:projected,color:lit?shade(color,brightness):color,edge,
      depth:projected.reduce((sum,p)=>sum+p[2],0)/projected.length})
  }

  box(center,size,color,t=identity,edge=null) {
    const [a,b,c]=size.map(v=>v/2)
    const points=[[-a,-b,-c],[a,-b,-c],[a,b,-c],[-a,b,-c],[-a,-b,c],[a,-b,c],[a,b,c],[-a,b,c]]
      .map(p=>t(add(center,p)))
    for(const f of faces) this.face(f.map(i=>points[i]),color,edge,true)
  }

  prism(profile,width,color,t=identity,shift=0) {
    const vertices=[-1,1].map(side=>profile.map(([x,z])=>t([x,shift+side*width/2,z])))
    this.face(vertices[0],color,'#121518',true)
    this.face([...vertices[1]].reverse(),color,'#121518',true)
    for(let i=0;i<profile.length;i++){
      const j=(i+1)%profile.length
      this.face([vertices[0][i],vertices[1][i],vertices[1][j],vertices[0][j]],color,'#23282d',true)
    }
  }

  cylinder(center,radius,width,color,t,rim) {
    const rings=[-1,1].map(s=>Array.from({length:14},(_,i)=>{
      const a=TAU*i/14
      return t(add(center,[radius*Math.cos(a),s*width/2,radius*Math.sin(a)]))
    }))
    for(let i=0;i<14;i++){
      const j=(i+1)%14
      this.face([rings[0][i],rings[1][i],rings[1][j],rings[0][j]],color,'#20262b',true)
    }
    for(const [index,s] of [-1,1].entries()){
      this.face(rings[index],color,null,true)
      const disc=Array.from({length:12},(_,i)=>{
        const a=TAU*i/12
        return t(add(center,[.58*radius*Math.cos(a),s*(width/2+.0009),.58*radius*Math.sin(a)]))
      })
      this.face(disc,rim,'#20262b',true)
    }
  }

  groundRect(x,y,w,h,z,color) {
    this.face([[x-w/2,y-h/2,z],[x+w/2,y-h/2,z],[x+w/2,y+h/2,z],[x-w/2,y+h/2,z]],color)
  }

  flushFaces(occluders = []) {
    const ctx=this.ctx
    this.faces.sort((a,b)=>b.depth-a.depth)
    for(const face of this.faces){
      const mask = occluders.length ? this.stageMask(face.points, occluders) : null
      ctx.beginPath()
      addPolygon(ctx, face.points)
      if (mask) {
        ctx.save()
        ctx.clip(mask, 'evenodd')
      }
      ctx.fillStyle=face.color
      ctx.fill()
      ctx.lineWidth=face.edge?.6:.35
      ctx.strokeStyle=face.edge||face.color
      ctx.stroke()
      if (mask) ctx.restore()
    }
    this.faces=[]
  }

  stageMask(points, occluders) {
    const bounds = screenBounds(points)
    const overlapping = occluders.filter(({bounds: other}) =>
      bounds[2] >= other[0] && bounds[0] <= other[2] && bounds[3] >= other[1] && bounds[1] <= other[3])
    if (!overlapping.length) return null
    const depthAt = depthPlane(points)
    if (!depthAt) return null
    let mask = null
    for (const occluder of overlapping) {
      // Cut out the part of each visible stage facet that is in front of this face.
      // The projected facets of this convex platform share only their boundaries.
      const gap = ([x, y, depth]) => depthAt(x, y) - depth - .0001
      if (occluder.points.every(point => gap(point) < 0)) continue
      const hidden = clipPolygon(occluder.points, gap)
      if (hidden.length < 3) continue
      if (!mask) {
        mask = new Path2D()
        const [left, top, right, bottom] = this.maskBounds
        mask.rect(left, top, right - left, bottom - top)
      }
      addPolygon(mask, hidden)
    }
    return mask
  }

  terrain(slope,theta,zoom) {
    const ctx=this.ctx
    this.box([0,0,-.048],[3.96,3.96,.094],'#30434f',identity,'#465c6d')
    this.box([0,0,-.012],[3.84,3.84,.024],'#293744',identity,'#455666')
    this.flushFaces()
    this.groundRect(...this.startZones.blue,.001,'#2457eb')
    this.groundRect(...this.startZones.yellow,.001,'#ffdf25')
    this.flushFaces()
    const corner=(half,z)=>[[-half,-half,z],[half,-half,z],[half,half,z],[-half,half,z]]
    const base=corner(1.2,0), deck=corner(this.verticalEdge?1.2:1.188,.060)
    const rim=this.verticalEdge?deck:corner(1.2,.035)
    const occluders = []
    const stageFace = (points, color, edge, lit) => {
      const normal = cross(sub(points[1], points[0]), sub(points[2], points[0]))
      if (dot(normal, this.view) >= -1e-8) return
      this.face(points, color, edge, lit)
      const projected = this.faces.at(-1).points
      occluders.push({points: projected, bounds: screenBounds(projected)})
    }
    for(let i=0;i<4;i++){
      const next=(i+1)%4
      stageFace([base[i],base[next],rim[next],rim[i]],'#48505a','#404955',true)
      if(!this.verticalEdge) stageFace([rim[i],rim[next],deck[next],deck[i]],'#606b78','#4b5867',true)
    }
    this.flushFaces()
    const [cx,cy]=this.project([0,0,.060])
    const finish=ctx.createRadialGradient(cx,cy,0,cx,cy,1.78*zoom)
    finish.addColorStop(0,'#eeeeec')
    finish.addColorStop(.23,'#b9b9b8')
    finish.addColorStop(.56,'#54565a')
    finish.addColorStop(.84,'#1c2025')
    finish.addColorStop(1,'#101318')
    stageFace(deck,finish,null,false)
    this.flushFaces()
    this.groundRect(0,0,.49,.49,.061,'#e60000')
    this.flushFaces()
    ctx.save()
    ctx.translate(cx,cy)
    ctx.scale(1,slope)
    ctx.rotate(theta)
    ctx.font='700 '+(zoom*.38)+'px Microsoft YaHei UI'
    ctx.textAlign='center'
    ctx.textBaseline='middle'
    ctx.fillStyle='#ffffff'
    ctx.fillText('武',0,1)
    ctx.restore()
    this.maskBounds = screenBounds(occluders.flatMap(surface => surface.points))
    // Enclose even clipped/offscreen facets, so the even-odd mask never exposes them.
    this.maskBounds[0] = Math.min(-2, this.maskBounds[0] - 2)
    this.maskBounds[1] = Math.min(-2, this.maskBounds[1] - 2)
    this.maskBounds[2] = Math.max(this.canvas.clientWidth + 2, this.maskBounds[2] + 2)
    this.maskBounds[3] = Math.max(this.canvas.clientHeight + 2, this.maskBounds[3] + 2)
    return occluders
  }

  rails(near) {
    for(const [x,y,w,h] of [[1.92,0,.04,3.88],[-1.92,0,.04,3.88],
      [0,1.92,3.88,.04],[0,-1.92,3.88,.04]]){
      const inFront=dot([x,y,0],this.view)<0
      if(near!==inFront) continue
      this.box([x,y,WALL_HEIGHT/2],[w,h,WALL_HEIGHT],'#303b48',identity,'#526274')
    }
    this.flushFaces()
  }

  car(team, config, state) {
    if(state.vehicle_state===4) return
    const t=transform(state.pos,state.quat)
    const design=config.design
    if(!design){
      // Reference bodies are only available in 3D. Indicate their location and heading on the map.
      const arrow=[[.13,0,.012],[-.085,.073,.012],[-.050,0,.012],[-.085,-.073,.012]]
      this.face(arrow.map(t),teams[team],'#e3e9ed')
      return
    }
    const {base,accent}=robotLivery(config)
    const [hx,hy,hz]=design.hinge??[0,0,0]
    const cLift=Math.cos(state.lift), sLift=Math.sin(state.lift)
    const lift=([x,y,z])=>t([hx+x*cLift-z*sLift,hy+y,hz+x*sLift+z*cLift])
    for(const part of design.parts){
      const parent=part.frame==='shovel'?lift:t
      const c=Math.cos(part.yaw??0),s=Math.sin(part.yaw??0)
      const pose=([u,v,w])=>parent(add(part.pos,[u*c-v*s,u*s+v*c,w]))
      const color=paintHex.test(part.color??'')?part.color:part.frame==='shovel'||part.material==='steel'?'#a6b4be':base
      if(part.shape==='box') this.box([0,0,0],part.size,color,pose)
      else if(part.shape==='profile') this.prism(part.outline,part.size[0],color,pose)
      else this.cylinder([0,0,0],part.size[0],part.size[1],color,([u,v,w])=>pose([u,-w,v]),color)
    }
    const rubber=paintHex.test(config.wheel_color??'')?config.wheel_color:'#2d363c'
    for(const x of [-design.axle,design.axle]) for(const y of [-design.track,design.track])
      this.cylinder([x,y,-.025],design.radius,design.width,rubber,t,accent)
  }

  debris(state) {
    for(const {pos} of Object.values(state.debris??{})){
      // The marker identifies the stored debris position at every replay tick.
      const points=[[.009,0,0],[0,.009,0],[-.009,0,0],[0,-.009,0]]
      this.face(points.map(p=>add(pos,p)),'#ffbc59','#442a15')
    }
  }

  block(name, pose) {
    const [pos,quat]=pose, t=transform(pos,quat)
    const color=teams[name]||(name==='neutral'?'#e4e7e5':'#c7d4d8')
    this.box([0,0,0],[.15,.15,.15],color,t,'#374852')
    const ink='#172028', white='#f6f6ee'
    for(const [side,flip] of [[0,1],[0,-1],[1,1],[1,-1],[2,1]]){
      const sticker=(x,y)=>{
        const p=[x,y,.076*flip]
        return t(side===2?p:side===0?[p[2],p[0],p[1]]:[p[0],p[2],p[1]])
      }
      this.face([[-.059,-.059],[.059,-.059],[.059,.059],[-.059,.059]].map(p=>sticker(...p)),white)
      for(let j=0;j<5;j++) for(let i=0;i<5;i++){
        if(i>0&&j>0&&i<4&&j<4&&(i*7+j*3+(name==='blue'?1:0))%4<2) continue
        const x=(i-2.5)*.016,y=(j-2.5)*.016
        this.face([[x,y],[x+.016,y],[x+.016,y+.016],[x,y+.016]].map(p=>sticker(...p)),ink)
      }
    }
  }

  paintPortrait(canvas, team, config) {
    const width=canvas.clientWidth, height=canvas.clientHeight
    if(!width||!height) return
    const ratio=Math.min(window.devicePixelRatio||1,2)
    const w=Math.round(width*ratio),h=Math.round(height*ratio)
    if(this.portraitConfig===config&&this.portraitTeam===team&&canvas.width===w&&canvas.height===h) return
    this.portraitConfig=config
    this.portraitTeam=team
    canvas.width=w
    canvas.height=h
    const painter=Object.create(Renderer.prototype)
    painter.ctx=canvas.getContext('2d')
    painter.ctx.scale(ratio,ratio)
    painter.faces=[]
    const angle=2.22, slope=.52, rise=Math.sqrt(1-slope*slope)
    const c=Math.cos(angle),s=Math.sin(angle), zoom=Math.min(width/.47,height/.33)
    painter.view=[-s*rise,-c*rise,-slope]
    painter.project=([x,y,z])=>[width/2+(x*c-y*s)*zoom,height*.60+((x*s+y*c)*slope-z*rise)*zoom,
      dot([x,y,z],painter.view)]
    painter.car(team,config,{pos:[0,0,0],quat:[1,0,0,0],lift:0})
    painter.flushFaces()
  }

  paint(state, robots, camera, perspective, lidarScan, followMs, insets=[]) {
    const canvas=this.canvas, ctx=this.ctx
    const w=canvas.clientWidth, h=canvas.clientHeight
    if(!w||!h) return
    const dpr=Math.min(window.devicePixelRatio||1,2)
    if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){
      canvas.width=Math.round(w*dpr); canvas.height=Math.round(h*dpr)
    }
    ctx.setTransform(dpr,0,0,dpr,0,0)
    this.paintView(state,robots,camera,perspective,lidarScan,w,h)
    const mainProject=this.project
    const anchors=state&&Object.fromEntries(['blue','yellow'].map(team=>{
      const config=robots[team]
      if(state.cars[team].vehicle_state===4) return [team,null]
      const highSensor=config.sensors?.some(sensor=>sensor.kind==='tag')
      const height=(referenceDrive(config)&&!config.reference_model)||highSensor ? .21 : .12
      return [team,mainProject(add(state.cars[team].pos,[0,0,height]))]
    }))
    this.nameplates.update(anchors,w,h)
    for(const inset of state?insets:[]){
      ctx.save()
      ctx.beginPath()
      ctx.rect(inset.x,inset.y,inset.width,inset.height)
      ctx.clip()
      ctx.translate(inset.x,inset.y)
      this.paintView(state,robots,inset.mode,'referee',null,inset.width,inset.height,false)
      ctx.restore()
    }
    this.screenPan=pos=>Math.max(-.85,Math.min(.85,2*mainProject(pos)[0]/w-1))
  }

  paintView(state, robots, camera, perspective, lidarScan, w, h, markers=true) {
    const ctx=this.ctx
    const follow=camera==='follow'&&state
    const theta=camera==='top'?0:follow?-.55:-.36
    const slope=camera==='top'?1:follow?.54:.63
    const rise=Math.sqrt(1-slope*slope), c=Math.cos(theta), s=Math.sin(theta)
    let zoom=camera==='top'
      ?Math.min(w/(markers?5.55:4.40),h/4.40)
      :Math.min(w/5.40,h/3.32)
    let center=[0,0,0]
    if(follow){
      const available=['blue','yellow'].map(team=>state.cars[team]).filter(car=>car.vehicle_state!==4)
      const [a=[0,0,0],b=a]=available.map(car=>car.pos)
      center=add(a,b).map(v=>v/2)
      const spacing=Math.hypot(a[0]-b[0],a[1]-b[1])
      zoom=Math.min(w,h*1.38)/Math.max(1.65,spacing+1)
    }
    const hx=w/2, hy=h/2
    this.view=[-s*rise,-c*rise,-slope]
    this.project=p=>{
      const [x,y,z]=sub(p,center)
      return [hx+(x*c-y*s)*zoom,hy+((x*s+y*c)*slope-z*rise)*zoom,
        x*this.view[0]+y*this.view[1]+z*this.view[2]]
    }
    this.faces=[]
    const bg=ctx.createRadialGradient(hx,hy,25,hx,hy,w*.75)
    bg.addColorStop(0,'#243241');bg.addColorStop(1,'#0c141e')
    ctx.fillStyle=bg;ctx.fillRect(0,0,w,h)
    ctx.beginPath()
    ctx.strokeStyle='#7890a326'
    for(let p=-9;p<=9;p++){
      const line=p*.60
      for(const [[x1,y1],[x2,y2]] of [[[line,-10],[line,10]],[[-10,line],[10,line]]]){
        const a=this.project([x1,y1,-.10]), b=this.project([x2,y2,-.10])
        ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1])
      }
    }
    ctx.stroke()
    ctx.strokeStyle='#496171'
    ctx.beginPath()
    for(const y of [-2.39,2.39]) for(const x of [-2.39,2.39]){
      const a=this.project([x,y*.92,-.098]),b=this.project([x,y,-.098]),c=this.project([x*.92,y,-.098])
      ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.lineTo(c[0],c[1])
    }
    ctx.stroke()
    const stageOccluders = this.terrain(slope,theta,zoom)
    this.rails(false)
    if(state) {
      for(const [name,pose] of Object.entries(state.blocks)) this.block(name,pose)
      for(const team of ['blue','yellow']){
        this.car(team,robots[team],state.cars[team])
        this.debris(state.cars[team])
      }
    }
    this.flushFaces(stageOccluders)
    this.rails(true)
    if(!state) return
    if(!markers&&camera==='top') for(const team of ['blue','yellow']){
      if(state.cars[team].vehicle_state===4) continue
      const [x,y]=this.project(state.cars[team].pos)
      ctx.beginPath()
      ctx.arc(x,y,2.6,0,TAU)
      ctx.fillStyle=teams[team];ctx.fill()
      ctx.strokeStyle='#09131c';ctx.stroke()
    }
    for(const team of ['blue','yellow']){
      const car=state.cars[team]
      if(perspective===team&&lidarScan){
        const {points,pose,id}=lidarScan
        const config=robots[team], sensor=config.sensors.find(s=>s.id===id)
        const ray=sensor?.rays?.[0]??(sensor?.scan_origin&&{pos:sensor.scan_origin,dir:[1,0,0]})
        const hinged=ray&&sensor.mount==='shovel'&&config.shovel==='lift'
        const angle=hinged?pose.lift:0, c=Math.cos(angle), s=Math.sin(angle)
        const tilt=([x,y,z])=>[c*x-s*z,y,s*x+c*z]
        const t=transform(pose.pos,pose.quat), rotate=transform([0,0,0],pose.quat)
        const local=tilt(ray?.pos??[0,0,referenceDrive(config)?.0215:.042])
        const origin=t(hinged?add(config.design?.hinge??[.095,0,-.015],local):local)
        const heading=rotate([1,0,0]), yaw=Math.atan2(heading[1],heading[0])
        const aim=ray?rotate(tilt(ray.dir)):[Math.cos(yaw),Math.sin(yaw),0]
        const perpendicular=cross(ray?rotate(tilt([0,0,1])):[0,0,1],aim)
        const side=perpendicular.map(v=>v/Math.hypot(...perpendicular))
        const [startX,startY]=this.project(origin)
        ctx.lineWidth=.7;ctx.strokeStyle='#8ddfff66';ctx.beginPath()
        for(let i=0;i<points.length;i+=6) if(points[i]>0){
          const a=TAU*i/points.length,r=points[i]/1000
          const [endX,endY]=this.project(origin.map((v,j)=>v+r*(Math.cos(a)*aim[j]+Math.sin(a)*side[j])))
          ctx.moveTo(startX,startY);ctx.lineTo(endX,endY)
        }
        ctx.stroke()
      }
    }
  }
}
