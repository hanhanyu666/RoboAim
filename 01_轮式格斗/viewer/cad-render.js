import * as T from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { mergeGeometries, toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js'

const TEAMS = ['blue', 'yellow']
const WHEELS = ['front_left', 'front_right', 'rear_left', 'rear_right']
const METAL = new T.MeshStandardMaterial({color:0x99a9b1, metalness:.28, roughness:.42})
const RUBBER = new T.MeshStandardMaterial({color:0x20262a, roughness:.91})
const DEVICE = new T.MeshStandardMaterial({color:0x25333a, roughness:.66})
const YELLOW_PROBE = new T.MeshStandardMaterial({color:0xf5bf24, roughness:.56})
const LENS = new T.MeshStandardMaterial({color:0x0c1a25, metalness:.38, roughness:.18})
const BOARD = new T.MeshStandardMaterial({color:0x23594c, roughness:.62})
const LABEL = new T.MeshStandardMaterial({color:0xb9c8ce, roughness:.82})
const BLUE_BOARD = new T.MeshStandardMaterial({color:0x255b99, roughness:.62})
const ENVELOPE = new T.MeshBasicMaterial({color:0x93c8e5,transparent:true,opacity:.32,depthWrite:false})
const NYLON = new T.MeshStandardMaterial({color:0xf0e9d5,roughness:.78})
const CARBON = new T.MeshStandardMaterial({color:0x2c3032,metalness:.10,roughness:.55})
const HUB_MATERIALS = {aluminum:METAL,steel:METAL,polymer:DEVICE,nylon:NYLON,
                       pla:DEVICE,petg:DEVICE,carbon_fiber:CARBON,acrylic:LABEL}
const WIRE_RED = new T.MeshStandardMaterial({color:0xb42d2b, roughness:.71})
const WIRE_BLACK = new T.MeshStandardMaterial({color:0x212327, roughness:.73})
const WIRE_WHITE = new T.MeshStandardMaterial({color:0xe0d5b9, roughness:.72})
const WIRE_JACKET = new T.MeshStandardMaterial({color:0x767a7f, roughness:.83})
const CAMERA_RIBBON = new T.MeshStandardMaterial({color:0xc28a43, roughness:.74})
const BATTERY_WRAP = new T.MeshStandardMaterial({color:0x242527, roughness:.85})
const WIRE_COLORS = {red:WIRE_RED, black:WIRE_BLACK, white:WIRE_WHITE}
const Y = new T.Vector3(0,1,0)
const OPTICAL_SIZES={
  adc:[.028,.014,.016],laser:[.018,.013,.018],tag:[.036,.026,.019],camera:[.036,.026,.019],
}
const switchKinds=new Set(['edge','edge_yellow','gray'])
const boardModels=new Set(['motor_driver','stm32h7','pdb','5v','24v'])
const SENSOR_ASSETS={
  'deke-z390-1100':{url:'models/deke-z390-1100.glb',rotation:0},
  'deke-wheel-hub':{url:'models/deke-wheel-hub.glb?v=4',rotation:0},
  ...Object.fromEntries([...boardModels].map(kind=>['board-'+kind,{url:'models/board-'+kind+'.glb',rotation:0}])),
  'maixcam-pro':{url:'models/maixcam-pro.glb',rotation:0},
  'maixcam-2025':{url:'models/maixcam-2025.glb',rotation:0},
  'maixcam-pro-battery':{url:'models/maixcam-pro-battery.glb',rotation:0},
  'starship-pro-camera':{url:'models/starship-pro-camera.glb',rotation:0},
  'maixcam-lite':{url:'models/maixcam-lite.glb',rotation:0},
  'luckfox':{url:'models/luckfox.glb',rotation:0},
  'luckfox-board':{url:'models/luckfox-board.glb',rotation:0},
  'starship-battery':{url:'models/starship-battery.glb',rotation:0},
  'stl-06nbj':{url:'models/stl-06nbj.glb', rotation:Math.PI/2},
  'adc-2025':{url:'models/adc-2025.glb', rotation:0},
  'starship-black-edge':{url:'models/starship-black-edge.glb?v=2',rotation:0},
  'yellow-68-cad':{url:'models/yellow-68-cad.glb?v=2',rotation:0},
}
const Z = new T.Vector3(0,0,1)
const CAMERA_FOV = 39
const ARENA_EYE = [-1.30,-4.46,2.99]
const ARENA_TARGET = [.14,-.23,-.57]
const TOP_EYE = [0,-.001,7.1]
const ARENA_FOG = 0x0a121c
const WALL_HEIGHT = .20

function box(size, material, pos=[0,0,0]) {
  const mesh = new T.Mesh(new T.BoxGeometry(...size),material)
  mesh.position.fromArray(pos)
  mesh.castShadow=true; mesh.receiveShadow=true
  return mesh
}

// Unidentified devices keep their recorded physical envelope visible for inspection.
function envelope(size, name, pos=[0,0,0]) {
  const mesh=box(size,ENVELOPE,pos)
  mesh.userData.envelopeName=name
  mesh.castShadow=false
  mesh.receiveShadow=false
  return mesh
}

function roundBox([w,h,d], material, pos=[0,0,0]) {
  const r=Math.min(.0018,w*.12,h*.12), x=w/2, y=h/2
  const outline=new T.Shape()
  outline.moveTo(-x+r,-y)
  outline.lineTo(x-r,-y); outline.quadraticCurveTo(x,-y,x,-y+r)
  outline.lineTo(x,y-r); outline.quadraticCurveTo(x,y,x-r,y)
  outline.lineTo(-x+r,y); outline.quadraticCurveTo(-x,y,-x,y-r)
  outline.lineTo(-x,-y+r); outline.quadraticCurveTo(-x,-y,-x+r,-y)
  const geometry=new T.ExtrudeGeometry(outline,{depth:d,steps:1,curveSegments:5,bevelEnabled:false})
  geometry.translate(0,0,-d/2)
  const mesh=new T.Mesh(geometry,material)
  mesh.position.fromArray(pos); mesh.castShadow=true; mesh.receiveShadow=true
  return mesh
}

function cylinder(radius,height,material,position,sides=32) {
  const geometry=new T.CylinderGeometry(radius,radius,height,sides).rotateX(Math.PI/2)
  const mesh=new T.Mesh(geometry,material)
  mesh.position.fromArray(position); mesh.castShadow=true; mesh.receiveShadow=true
  return mesh
}

function probeLocknut({outer_radius,bore_radius,thickness}, z) {
  const outline=new T.Shape()
  const teeth=64
  for(let i=0;i<teeth*2;i++){
    const angle=i*Math.PI/teeth
    const r=outer_radius-(i%2)*.00038
    const x=r*Math.cos(angle),y=r*Math.sin(angle)
    if(i===0) outline.moveTo(x,y)
    else outline.lineTo(x,y)
  }
  outline.closePath()
  const bore=new T.Path()
  bore.absarc(0,0,bore_radius,0,2*Math.PI,true)
  outline.holes.push(bore)
  const geom=new T.ExtrudeGeometry(outline,{depth:thickness,bevelEnabled:false,curveSegments:40})
  geom.translate(0,0,-thickness/2)
  const nut=new T.Mesh(geom,RUBBER)
  nut.name='黄光电锁紧螺母'
  nut.position.z=z
  nut.castShadow=true;nut.receiveShadow=true
  return nut
}

function installReferenceFasteners(holder, fasteners) {
  for(const fastener of fasteners){
    if(fastener.kind==='probe_locknuts'){
      for(const z of fastener.axial_centers) holder.add(probeLocknut(fastener,z))
    }else if(fastener.kind==='screws'){
      const axis=new T.Vector3(...fastener.axis)
      for(const point of fastener.points){
        const head=cylinder(.0025,.0015,METAL,point)
        head.quaternion.setFromUnitVectors(Z,axis)
        holder.add(head)
      }
    }else if(fastener.kind==='nylon_standoffs'){
      const {height,board_thickness,support_thickness}=fastener
      for(const [x,y,z] of fastener.points){
        holder.add(cylinder(.00275,height,NYLON,[x,y,z-height/2],6),
                   cylinder(.00255,.0015,METAL,[x,y,z+board_thickness+.00075]),
                   cylinder(.0030,.0024,METAL,[x,y,z-height-support_thickness-.0012],6))
      }
    }else if(fastener.kind==='cable_tie'){
      const path=[fastener.anchors[0],...fastener.points,fastener.anchors[1]].map(p=>new T.Vector3(...p))
      for(let i=1;i<path.length;i++){
        const leg=path[i].clone().sub(path[i-1])
        const band=box([.004,.0008,leg.length()],RUBBER)
        band.position.addVectors(path[i],path[i-1]).multiplyScalar(.5)
        band.quaternion.setFromUnitVectors(Z,leg.normalize())
        holder.add(band)
      }
    }
  }
}

function rangefinderBoard(board, axialOffset=0) {
  const pcb=new T.Group()
  for(const section of board.sections??[board]){
    pcb.add(box(section.half_size.map(v=>2*v),RUBBER,section.center))
  }
  pcb.position.z=axialOffset
  return pcb
}

// Device local +Z points out of its optical window (except the horizontal lidar).
function opticalComponent(sensor, ray, retainedBoard) {
  const {kind,housing_size:housing}=sensor
  const probe=new T.Group()
  probe.position.fromArray(ray.pos)
  const direction=new T.Vector3().fromArray(ray.dir).normalize()
  if(kind==='lidar'){
    probe.rotation.z=Math.atan2(direction.y,direction.x)
    if(sensor.model==='stl-06nbj'){
      const upright=sensor.orientation==='upright'
      const [,height,bottom]=sensor.lidar_bounds??[.0193,.0335,-.0132]
      const housing=new T.Group()
      housing.name='stl-06nbj'
      // The shared GLB is registered 13.2 mm above the cap's outer end.
      housing.position.z=(upright?-bottom-height:bottom)+.0132
      if(upright) probe.rotateX(Math.PI)
      probe.add(housing)
      return probe
    }
    probe.add(cylinder(.028,.018,DEVICE,[0,0,-.010]),
              cylinder(.027,.006,LENS,[0,0,0]),
              cylinder(.024,.003,METAL,[0,0,.0045]),
              box([.009,.0015,.001],LABEL,[.016,0,.006]))
    return probe
  }
  if(sensor.model==='adc-2025'||sensor.upright){
    const side=new T.Vector3().crossVectors(Z,direction)
    if(side.lengthSq()<1e-14) side.set(0,1,0)
    else side.normalize()
    const up=new T.Vector3().crossVectors(direction,side).normalize()
    probe.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(side,up,direction))
  }else if(direction.z===-1 && direction.x===0 && direction.y===0){
    // MuJoCo chooses the X axis for an exactly downward probe.
    probe.quaternion.set(1,0,0,0)
  }else probe.quaternion.setFromUnitVectors(Z,direction)
  if(sensor.housing_roll) probe.rotateZ(sensor.housing_roll)
  if(ray.roll) probe.rotateZ(ray.roll)
  const [w,h,d]=housing??OPTICAL_SIZES[kind]
  if(sensor.model==='maixcam-pro'){
    const center=new T.Vector3(...sensor.housing_center)
    probe.position.add(center.clone().applyQuaternion(probe.quaternion))
    const shell=new T.Group()
    shell.name='maixcam-pro'
    const face=new T.Group()
    face.position.copy(center).negate()
    face.add(box([.060,.020,.005],BOARD,[0,0,-.0025]),cylinder(.0062,.003,LENS,[0,0,.001]))
    probe.add(shell,face)
    return probe
  }
  if((kind==='tag'||kind==='camera')&&sensor.housing_center&&SENSOR_ASSETS[sensor.model]){
    probe.position.add(new T.Vector3(...sensor.housing_center).applyQuaternion(probe.quaternion))
    probe.name=sensor.model
    probe.add(box([w,h,d],DEVICE))
    return probe
  }
  if(sensor.model==='starship-black-edge'||sensor.model==='yellow-68-cad'){
    probe.name=sensor.model
    if(sensor.model==='yellow-68-cad'){
      // The source CAD has a 16 mm barrel. Use the size recorded by this match.
      probe.scale.set(w/.016,h/.016,d/.068)
    }
    return probe
  }
  if(kind==='edge_yellow'){
    probe.add(cylinder(w/2,d,YELLOW_PROBE,[0,0,-d/2]),
              cylinder(w*.40,.0008,LENS,[0,0,-.0004]))
    return probe
  }
  if(sensor.model==='adc-2025'){
    probe.name='adc-2025'
    return probe
  }
  if(sensor.model==='starship-camera'){
    probe.add(box([w,h,d],BOARD,[0,0,-d/2]),
              cylinder(.0062,.003,LENS,[0,0,.001]))
    return probe
  }
  if(sensor.model==='starship-rangefinder'){
    const board=retainedBoard??sensor.retained_board
    if(board){
      const across=board.half_size[0]>board.half_size[1]
      const width=Math.min(w,h)*.58
      probe.add(roundBox([w,h,d],DEVICE,[0,0,-d/2]),
                box([width,width,.00045],LENS,[0,0,.00022]),
                cylinder(.0008,.00045,LENS,[across?-(w/2-.0015):0,across?0:-(h/2-.0015),.00023]))
      // Reference assemblies attach the PCB to their CAD-coordinate holder below.
      if(!retainedBoard) probe.add(rangefinderBoard(board,-d/2))
    }else{
      probe.add(roundBox([w,h,d],DEVICE,[0,0,-d/2]),
                roundBox([w*.64,h*.54,.0006],LENS,[0,0,.00028]))
    }
    return probe
  }
  if(kind==='edge'){
    probe.add(roundBox([w,h,d],DEVICE,[0,0,-d/2]),
              roundBox([w*.78,h*.77,.00035],LABEL,[0,0,-.00018]))
    return probe
  }
  if(kind==='gray'){
    probe.add(roundBox([w,h,d],BOARD,[0,0,-d/2]))
    for(const x of [-w*.22,w*.22])
      probe.add(roundBox([w*.28,h*.36,.0004],LENS,[x,0,-.0002]))
    return probe
  }
  const names={laser:'单点激光',tag:'Tag 相机',camera:'视觉板相机',adc:'红外测距'}
  probe.add(envelope([w,h,d],names[kind]??kind,[0,0,-d/2]))
  return probe
}

function boardComponent(kind) {
  const board=new T.Group()
  const w=kind==='imu'?.017:.028, h=kind==='imu'?.014:.019
  board.add(roundBox([w,h,.002],BOARD),box([w*.36,h*.40,.002],DEVICE,[0,0,.002]),
            box([w*.60,h*.17,.003],LABEL,[0,h*.36,.0015]))
  return board
}

function trackDevice(devices, name, node, offset=0, yaw=0) {
  devices.set(name,{node,parent:node.parent,pos:node.position.clone(),quat:node.quaternion.clone(),offset,yaw})
}

function installComponents(root, shovel, config, devices) {
  const cadMounts=new Map((config.reference_mounts??[]).filter(row=>row.cad_template).map(row=>[row.id,row]))
  if(config.servo){
    const {pos,size}=config.servo
    const servo=new T.Group()
    servo.position.fromArray(pos)
    servo.add(envelope(size,'舵机'))
    root.add(servo)
    trackDevice(devices,'servo',servo)
  }
  for(const sensor of config.sensors??[]){
    const frame=sensor.mount==='shovel'&&config.shovel==='lift'?shovel:root
    if(!frame) continue
    if(sensor.rays?.length&&(sensor.kind==='lidar'||Object.hasOwn(OPTICAL_SIZES,sensor.kind)||
                            (switchKinds.has(sensor.kind)&&sensor.housing_size))){
      sensor.rays.forEach((ray,i)=>{
        let node=opticalComponent(sensor,ray)
        const name=sensor.rays.length===1?sensor.id:sensor.id+'/'+(i+1)
        const fastening=config.hardware?.fasteners?.[name]
        if(fastening?.method==='locknuts'){
          // The CAD loader replaces children of the barrel node. Keep nuts
          // next to it under the same detachable device, at true metric scale.
          const holder=new T.Group()
          holder.position.copy(node.position); holder.quaternion.copy(node.quaternion)
          node.position.set(0,0,0); node.quaternion.identity()
          holder.add(node)
          for(const z of fastening.axial_centers) holder.add(probeLocknut(fastening,z-sensor.housing_size[2]/2))
          node=holder
        }
        const mount=cadMounts.get(name)
        if(mount){
          const [w,x,y,z]=mount.quat
          node.quaternion.set(x,y,z,w)
          node.position.addScaledVector(new T.Vector3(...ray.dir),-.0002)
        }
        const parent=(ray.mount??sensor.mount)==='shovel'&&config.shovel==='lift'?shovel:root
        parent.add(node)
        const bounds=sensor.lidar_bounds
        const offset=bounds?(sensor.orientation==='upright'?-1:1)*(-bounds[2]-bounds[1]/2):
          (sensor.kind==='lidar'||sensor.housing_center)?0:
          (sensor.housing_size??OPTICAL_SIZES[sensor.kind])[2]/2
        trackDevice(devices,name,node,offset,bounds&&!sensor.housing_follows_scan_yaw?node.rotation.z:0)
      })
    }else if(sensor.pos&&(sensor.kind==='imu'||sensor.kind==='power')){
      const board=boardComponent(sensor.kind)
      board.position.fromArray(sensor.pos)
      board.rotation.z=sensor.yaw??0
      frame.add(board)
      trackDevice(devices,sensor.id,board,-.002)
    }
  }
}

function powerModule(size, pos, yaw, battery, trim, roll=0, pitch=0) {
  const [w,h,d]=size
  const assembly=new T.Group()
  assembly.position.fromArray(pos); assembly.rotation.set(roll,pitch,yaw??0,'ZYX')
  assembly.add(roundBox(size,DEVICE),
               box([w*.54,h*.22,.0006],LABEL,[0,0,d/2+.0003]),
               box([w*.18,h*.26,.001],trim,[-w*.34,0,d/2+.0005]))
  if(!battery)
    for(const x of [-.30,-.20,-.10,.10,.20,.30])
      assembly.add(box([w*.046,h*.51,.0018],METAL,[w*x,h*.18,d/2+.0009]))
  return assembly
}

function addControllerHeaders(mount, [length, width, thickness], count=Math.floor(length*.90/.00254)) {
  for(const side of [-1,1]){
    const y=side*(width/2-.001)
    mount.add(box([length*.91,.002,.0016],DEVICE,[0,y,thickness/2-.0008]))
    for(let i=0;i<count;i++){
      const x=(i-(count-1)/2)*.00254
      mount.add(box([.001,.0013,.0005],METAL,[x,y,thickness/2-.00023]))
    }
  }
}

function addDualDistribution(mount, [length, width, thickness]) {
  const pcbBottom=-thickness/2+.001
  const pcbTop=pcbBottom+.0016
  mount.add(roundBox([length,width,.0016],BOARD,[0,0,pcbBottom+.0008]))
  const contactCount=15, pitch=.00254, pinHeight=.0013-pcbTop-.0022
  for(const side of [-1,1]){
    // The two top-entry XT60 sockets sit at opposite ends of the PCB.
    const x=side*.024, plugHeight=thickness/2-pcbTop
    mount.add(roundBox([.008,.016,plugHeight],YELLOW_PROBE,[x,0,pcbTop+plugHeight/2]))
    for(const polarity of [-1,1]){
      const socket=new T.Mesh(new T.CylinderGeometry(.0015,.0015,.0003,16).rotateX(Math.PI/2),DEVICE)
      socket.position.set(x,polarity*.00375,thickness/2+.00015)
      mount.add(socket)
    }
    const y=side*.0055
    for(const polarity of [-1,1]){
      const railY=y+polarity*.0025
      mount.add(box([.038,.0022,.0022],polarity<0?WIRE_BLACK:WIRE_RED,[0,railY,pcbTop+.0011]))
      for(let pin=0;pin<contactCount;pin++){
        const pinX=(pin-(contactCount-1)/2)*pitch
        mount.add(box([.00072,.00072,pinHeight],METAL,[pinX,railY,.0013-pinHeight/2]))
      }
    }
  }
}

function mountedElectronics(module, batteryKind, fastener) {
  const {size, pos, yaw, roll=0, pitch=0, kind, id}=module
  const highBattery=kind==='battery'&&batteryKind==='high'
  if(kind==='pdb-dual'){
    const mount=new T.Group()
    mount.position.fromArray(pos); mount.rotation.set(roll,pitch,yaw,'ZYX')
    addDualDistribution(mount,size)
    return mount
  }
  if(boardModels.has(kind)||highBattery){
    const mount=new T.Group(),component=new T.Group()
    mount.position.fromArray(pos);mount.rotation.set(roll,pitch,yaw,'ZYX')
    component.name=highBattery?'starship-battery':'board-'+kind
    component.position.z=-size[2]/2
    mount.add(component)
    if(kind==='stm32h7') addControllerHeaders(mount,size)
    if(highBattery){
      const [w,h,d]=size
      component.userData.shrinkWrap=true
      mount.add(box([w*.42,h*.23,.0003],LABEL,[-w*.06,0,d/2+.0002]))
      if(fastener?.method==='cable_tie'&&!fastener.loops){
        for(const x of [-w*.32,w*.29]){
          mount.add(box([.004,h+.0008,.0006],WIRE_BLACK,[x,0,d/2+.0004]))
          for(const y of [-h/2-.00025,h/2+.00025])
            mount.add(box([.004,.00055,d+.0006],WIRE_BLACK,[x,y,.00035]))
        }
      }
    }
    return mount
  }
  const [w,h,d]=size, model=new T.Group()
  model.position.fromArray(pos); model.rotation.set(roll,pitch,yaw,'ZYX')
  if(kind==='stm32f103'){
    model.add(roundBox([w,h,.0016],BOARD,[0,0,-d/2+.0008]),
              box([.007,.007,.0014],DEVICE,[0,0,-d/2+.0023]),
              box([.006,.008,.003],METAL,[-w/2+.003,0,-d/2+.0031]))
    addControllerHeaders(model,size,20)
  }else if(kind==='battery'&&batteryKind==='light'){
    model.add(roundBox(size,DEVICE),box([w*.42,h*.23,.0003],LABEL,[-w*.06,0,d/2+.0002]))
  }else if(kind==='luckfox-board'){
    model.name=kind
    model.add(box(size,BOARD))
    return model
  }else if(kind==='3v3'){
    model.add(box([w,h,.0016],BOARD,[0,0,-d/2+.0008]),
              box([w*.27,h*.45,.004],DEVICE,[-w*.06,0,-d/2+.004]),
              box([w*.16,h*.32,.005],METAL,[w*.39,0,-d/2+.0041]))
    for(const y of [-h*.42,h*.42]){
      model.add(box([w*.87,.0028,.0032],DEVICE,[0,y,d/2-.0018]))
      const pins=Math.floor(w*.87/.00254)
      for(let i=0;i<pins;i++)
        model.add(box([.00067,.00067,.001],METAL,[(i-(pins-1)/2)*.00254,y,d/2-.0005]))
    }
  }else{
    model.add(envelope(size,kind==='battery'?'轻型电池':kind==='stm32f1'?'STM32F1 主控板':kind))
  }
  model.name=id
  return model
}

function updateCable(wire, hinge, angle, releasedPoints=null) {
  if(!releasedPoints && !wire.released && wire.angle===angle) return
  wire.angle=angle
  wire.released=Boolean(releasedPoints)
  const {cable, meshes}=wire, c=Math.cos(angle), s=Math.sin(angle)
  const points=releasedPoints?releasedPoints.map(point=>new T.Vector3(...point)):
    cable.points.map(({frame,pos:[x,y,z]})=>frame==='shovel'?
      new T.Vector3(hinge[0]+x*c-z*s,hinge[1]+y,hinge[2]+x*s+z*c):new T.Vector3(x,y,z))
  const sides=points.map((point,i)=>{
    const dir=points[Math.min(i+1,points.length-1)].clone().sub(points[Math.max(i-1,0)])
    const axis=new T.Vector3(-dir.y,dir.x,0)
    return axis.lengthSq()>1e-10?axis.normalize():new T.Vector3(0,1,0)
  })
  const sourceSpan=!releasedPoints&&cable.source_span?.length ? new T.Vector3(...cable.source_span) : null
  const targetSpan=!releasedPoints&&cable.target_span?.length ? new T.Vector3(...cable.target_span) : null
  const strandPoint=(i,j,count)=>{
    const point=points[i].clone()
    const span=i<2&&sourceSpan || i>=points.length-2&&targetSpan
    if(span&&count===2) return point.addScaledVector(span,j===0?.5:-.5)
    return point.addScaledVector(sides[i],(j-(count-1)/2)*cable.diameter)
  }
  meshes.forEach((strands,i)=>strands.forEach((mesh,j)=>{
    const a=strandPoint(i,j,strands.length)
    const b=strandPoint(i+1,j,strands.length)
    const direction=b.clone().sub(a), length=direction.length()
    mesh.visible=length>1e-6
    if(!mesh.visible) return
    const radius=(cable.jacket_diameter || cable.diameter)/2
    mesh.position.copy(a).addScaledVector(direction,.5)
    direction.normalize()
    if(cable.ribbon_width){
      const side=new T.Vector3(-direction.y,direction.x,0)
      if(side.lengthSq()<1e-14) side.copy(Y)
      else side.normalize()
      const normal=new T.Vector3().crossVectors(direction,side)
      mesh.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(side,normal,direction))
      mesh.scale.set(cable.ribbon_width,cable.diameter,length)
    }else{
      mesh.quaternion.setFromUnitVectors(Y,direction)
      mesh.scale.set(radius,length+.0004,radius)
    }
  }))
}

function installWires(root, cables, hinge) {
  if(!cables.length) return []
  const geometry=new T.CylinderGeometry(1,1,1,7)
  const ribbonGeometry=new T.BoxGeometry(1,1,1)
  return cables.map(cable=>{
    const group=new T.Group()
    root.add(group)
    const colors=cable.ribbon_width?[CAMERA_RIBBON]:cable.jacket_diameter?[WIRE_JACKET]:
      cable.wire_color?[WIRE_COLORS[cable.wire_color]]:
      (cable.power||cable.gauge==='awg15')?[WIRE_RED,WIRE_BLACK]:[WIRE_WHITE,WIRE_BLACK,WIRE_RED]
    const strands=cable.jacket_diameter?1:cable.strands
    const segments=cable.points.slice(1).map(()=>new T.Group())
    const meshes=segments.map(segment=>{
      group.add(segment)
      return Array.from({length:strands},(_,i)=>{
        const mesh=new T.Mesh(cable.ribbon_width?ribbonGeometry:geometry,colors[i]); segment.add(mesh); return mesh
      })
    })
    const wire={cable,group,segments,meshes,angle:null,moving:cable.points.some(point=>point.frame==='shovel')}
    updateCable(wire,hinge,0)
    return wire
  })
}

function installHardware(root, config, trim, devices, cadModel=false) {
  if(!config.hardware){
    const design=config.design
    root.add(powerModule([.130,.102,.040],design.drive,design.drive_yaw,false,trim,design.drive_roll,design.drive_pitch),
             powerModule([.105,.055,.031],design.battery,design.battery_yaw,true,trim,design.battery_roll,design.battery_pitch))
    return []
  }
  for(const module of config.hardware.modules){
    const node=mountedElectronics(module,config.battery,config.hardware.fasteners?.[module.id])
    root.add(node)
    trackDevice(devices,module.id,node)
  }
  if(config.motor_model==='deke-z390-1100'){
    const {axle,track,width}=config.design
    for(const x of [axle,-axle]) for(const sign of [1,-1]){
      const motor=new T.Group()
      motor.name=config.motor_model
      motor.position.set(x,sign*(track-width/2),-.025)
      if(sign<0) motor.rotation.x=Math.PI
      root.add(motor)
    }
  }
  if(cadModel){
    for(const mount of Object.values(config.hardware.standoffs??{})){
      const end=mount.first_part+3*mount.holes.length
      for(const part of config.design.parts.slice(mount.first_part,end)){
        root.add(cylinder(part.size[0],part.size[1],part.material==='nylon'?NYLON:METAL,part.pos,6))
      }
    }
  }
  return installWires(root,config.hardware.cables,config.design.hinge)
}

function profile(points, width, material, axis='y') {
  const shape=new T.Shape()
  points.forEach(([x,y],i)=>i ? shape.lineTo(x,y) : shape.moveTo(x,y))
  shape.closePath()
  const geometry=new T.ExtrudeGeometry(shape,{depth:width,bevelEnabled:false})
  geometry.translate(0,0,-width/2)
  if(axis==='y') geometry.rotateX(Math.PI/2)
  const mesh=new T.Mesh(geometry,material)
  mesh.castShadow=true; mesh.receiveShadow=true
  return mesh
}

function exteriorFaceIndices(geometry) {
  const positions=geometry.attributes.position, normals=geometry.attributes.normal
  const faces=new Map()
  const vertex=i=>[positions.getX(i),positions.getY(i),positions.getZ(i)]
    .map(value=>Math.round(value*1e7)).join(',')
  for(let i=0;i<positions.count;i+=3){
    const key=[vertex(i),vertex(i+1),vertex(i+2)].sort().join('|')
    const same=faces.get(key)
    if(!same) faces.set(key,{index:i, internal:false})
    else if(!same.internal){
      const j=same.index
      const cosine=normals.getX(i)*normals.getX(j)+normals.getY(i)*normals.getY(j)+normals.getZ(i)*normals.getZ(j)
      if(cosine<-.99) same.internal=true
    }
  }
  const indices=[]
  for(const {index,internal} of faces.values()){
    if(!internal) indices.push(index,index+1,index+2)
  }
  return indices
}

function installProfileSurfaces(groups) {
  for(const {frame,meshes} of groups.values()){
    if(meshes.length===1){frame.add(meshes[0]);continue}
    const geometries=meshes.map(mesh=>{
      mesh.updateMatrix()
      return mesh.geometry.applyMatrix4(mesh.matrix)
    })
    const surface=mergeGeometries(geometries)
    for(const geometry of geometries) geometry.dispose()
    surface.setIndex(exteriorFaceIndices(surface))
    // Three's crease utility hashes positions in hundredths of a unit. Use
    // millimetres here so neighboring details never blend across a real gap.
    surface.scale(1000,1000,1000)
    const geometry=toCreasedNormals(surface,T.MathUtils.degToRad(24))
    surface.dispose()
    geometry.scale(.001,.001,.001)
    const mesh=new T.Mesh(geometry,meshes[0].material)
    mesh.castShadow=true;mesh.receiveShadow=true
    frame.add(mesh)
  }
}

const STOCK_WHEEL_RADIUS = .0335
const DEFAULT_TREAD_THICKNESS = .005
const STOCK_HUB_RADIUS = STOCK_WHEEL_RADIUS - DEFAULT_TREAD_THICKNESS
const HUB_BORE_RADIUS = .003
const WHEEL_FACE_ANGLE = 2 * Math.PI / 48

function fitWheelGeometry(geometry,radius,thickness) {
  if(radius===STOCK_WHEEL_RADIUS && thickness===DEFAULT_TREAD_THICKNESS) return
  const hubRadius=radius-thickness
  const hubStretch=(hubRadius-HUB_BORE_RADIUS)/(STOCK_HUB_RADIUS-HUB_BORE_RADIUS)
  const position=geometry.attributes.position, normal=geometry.attributes.normal
  const rotatedNormal=new T.Vector3()
  for(let i=0;i<position.count;i++){
    const x=position.getX(i), z=position.getZ(i), r=Math.hypot(x,z)
    const phase=Math.atan2(z,x)/WHEEL_FACE_ANGLE
    const angle=(phase-Math.floor(phase)-.5)*WHEEL_FACE_ANGLE
    // The CAD mating faces form a 48-sided polygon. Using its radius along
    // each ray keeps vertices on both meshes on the same flat mating face.
    const outline=Math.cos(WHEEL_FACE_ANGLE/2)/Math.cos(angle)
    const bore=HUB_BORE_RADIUS*outline
    if(r<=bore) continue
    const stockJoin=STOCK_HUB_RADIUS*outline, join=hubRadius*outline
    const outlineSlope=outline*Math.tan(angle)
    let fitted, radialStretch, angleSlope
    if(r>stockJoin){
      radialStretch=(radius-join)/(STOCK_WHEEL_RADIUS-stockJoin)
      fitted=join+(r-stockJoin)*radialStretch
      angleSlope=(hubRadius-STOCK_HUB_RADIUS*radialStretch)*outlineSlope*
        (STOCK_WHEEL_RADIUS-r)/(STOCK_WHEEL_RADIUS-stockJoin)
    }else{
      radialStretch=hubStretch
      fitted=bore+(r-bore)*hubStretch
      angleSlope=HUB_BORE_RADIUS*outlineSlope*(1-hubStretch)
    }
    const scale=fitted/r, cos=x/r, sin=z/r
    position.setXYZ(i,x*scale,position.getY(i),z*scale)
    // Preserve the CAD's smooth normals under the radial deformation.
    const nx=normal.getX(i), nz=normal.getZ(i)
    const radialNormal=(nx*cos+nz*sin)/radialStretch
    const tangentNormal=(-nx*sin+nz*cos-angleSlope*radialNormal/r)/scale
    rotatedNormal.set(radialNormal*cos-tangentNormal*sin,normal.getY(i),
                      radialNormal*sin+tangentNormal*cos).normalize()
    normal.setXYZ(i,rotatedNormal.x,rotatedNormal.y,rotatedNormal.z)
  }
  geometry.computeBoundingBox()
  geometry.computeBoundingSphere()
}

function tire(radius,width,thickness,rubber,hub,side) {
  const wheel=new T.Group(), assembly=new T.Group()
  assembly.name='deke-wheel-hub'
  assembly.userData.wheelTread=rubber===RUBBER?null:rubber
  assembly.userData.wheelHub=hub
  const fitted=thickness!==null
  if(fitted) assembly.userData.wheelFit={radius,thickness}
  const scale=fitted?1:radius/STOCK_WHEEL_RADIUS
  assembly.scale.set(scale,width/.040,scale)
  if(side<0) assembly.rotation.x=Math.PI
  const cylinderRadius=fitted?radius:STOCK_WHEEL_RADIUS
  const backup=new T.Mesh(new T.CylinderGeometry(cylinderRadius,cylinderRadius,.040,48),rubber)
  backup.castShadow=true; backup.receiveShadow=true
  assembly.add(backup)
  wheel.add(assembly)
  return wheel
}

function wheelMaterial(material,color,owned) {
  if(!paintHex.test(color??'')) return material
  const painted=(material??CARBON).clone()
  painted.color.set(color)
  owned.push(painted)
  return painted
}

function installWheels(root,{axle,track,radius,width,thickness},rubber,hub) {
  return WHEELS.map((name,i)=>{
    const node=tire(radius,width,thickness,rubber,hub,i%2?-1:1)
    node.name='wheel_'+name
    node.position.set(i<2?axle:-axle,i%2?-track:track,-.025)
    root.add(node)
    return {node,axis:new T.Vector3(0,1,0)}
  })
}

function kit(config,team) {
  const root=new T.Group()
  const {base,accent}=robotLivery(config)
  const finish=new T.MeshStandardMaterial({color:base,roughness:.48,metalness:.30})
  const trim=new T.MeshStandardMaterial({color:accent,roughness:.45,metalness:.24})
  const owned=[finish,trim]
  const reference=config.drive_profile==='deke-z390-1100'
  const design=config.design
  const track=design?.track??(reference?.1083:config.chassis==='wide'?.115:.099)
  const axle=design?.axle??(reference?.0635:.077)
  const radius=config.wheel_radius??(reference?.0335:.035)
  const width=config.wheel_width??(reference?.04:.026)
  const rubber=wheelMaterial(RUBBER,config.wheel_color,owned)
  const hub=wheelMaterial(HUB_MATERIALS[design?.hub_material],config.hub_color,owned)
  const thickness=design?(design.tread_thickness??DEFAULT_TREAD_THICKNESS):null
  const wheels=installWheels(root,{axle,track,radius,width,thickness},rubber,hub)
  const shovel=new T.Group()
  let wires=[]
  const devices=new Map()
  root.add(shovel)
  if(design){
    if(design.hinge.length) shovel.position.fromArray(design.hinge)
    const painted=new Map(), profiles=new Map()
    for(const part of design.parts){
      let material=part.material==='nylon'?NYLON:part.frame==='shovel'||part.material==='steel'?METAL:finish
      if(paintHex.test(part.color??'')){
        const key=material.id+part.color
        if(!painted.has(key)){
          const coating=material.clone()
          coating.color.set(part.color)
          painted.set(key,coating)
          owned.push(coating)
        }
        material=painted.get(key)
      }
      let mesh
      if(part.shape==='box') mesh=box(part.size,material)
      else if(part.shape==='profile') mesh=profile(part.outline,part.size[0],material,part.axis)
      else {
        const [radius,height]=part.size
        mesh=new T.Mesh(new T.CylinderGeometry(radius,radius,height,32).rotateX(Math.PI/2),material)
        mesh.castShadow=true; mesh.receiveShadow=true
      }
      mesh.position.fromArray(part.pos)
      mesh.rotation.z=part.yaw??0
      const frame=part.frame==='shovel'?shovel:root
      if(part.shape==='profile'){
        const key=[part.frame,part.material,material.id].join(':')
        if(!profiles.has(key)) profiles.set(key,{frame,meshes:[]})
        profiles.get(key).meshes.push(mesh)
      }else frame.add(mesh)
    }
    installProfileSurfaces(profiles)
    wires=installHardware(root,config,trim,devices)
    for(const loops of Object.values(config.cable_ties??{})) for(const loop of loops){
      const holder=loop.frame==='shovel'?shovel:root
      const points=loop.points.map(p=>new T.Vector3(...p).sub(holder===shovel?shovel.position:root.position))
      const across=new T.Vector3().subVectors(points[points.length-1],points[0]).cross(Z).normalize()
      for(let i=0;i<points.length;i++){
        const a=points[i], b=points[(i+1)%points.length]
        const direction=new T.Vector3().subVectors(b,a)
        const length=direction.length()
        direction.normalize()
        const normal=new T.Vector3().crossVectors(direction,across)
        const band=box([loop.width,loop.thickness,length+.00015],WIRE_BLACK)
        band.position.copy(a).add(b).multiplyScalar(.5)
        band.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(across,normal,direction))
        holder.add(band)
      }
    }
  }else{
    root.add(box([.21,2*(track-.009),.042],finish,[-.005,0,.001]),
             box([.144,track*1.48,.032],DEVICE,[-.024,0,.040]),
             box([.156,track*1.58,.005],finish,[-.024,0,.059]))
    for(const side of [-1,1])
      root.add(box([.127,.008,.003],trim,[-.026,side*track*.68,.063]))
    const lift=config.shovel==='lift'
    if(lift){
      shovel.position.set(.095,0,-.015)
      shovel.add(profile([[0,-.009],[.115,-.040],[.113,-.031],[.014,.012],[0,.012]],track*1.94,METAL))
    }else{
      root.add(profile([[.091,-.034],[.147,-.052],[.145,-.043],[.095,.036],[.084,.028]],track*1.94,METAL))
    }
    const direction=config.assist==='front'?1:-1
    const ramp=[[.078,-.050],[.100,-.050],[.148,.010],[.143,.022],[.079,-.037]].map(([x,z])=>[x*direction,z])
    for(const side of [-1,1]){
      const plate=profile(ramp,.023,METAL)
      plate.position.y=side*(track-.015)
      root.add(plate)
    }
    for(const sensor of config.sensors.filter(sensor=>!sensor.rays)){
      if(sensor.kind==='lidar'){
        root.add(opticalComponent(sensor,{pos:sensor.scan_origin??[0,0,.042],dir:[1,0,0]}))
      }else if(sensor.kind==='tag'){
        root.add(box([.014,.017,.097],METAL,[-.055,0,.103]),box([.038,.047,.033],DEVICE,[-.049,0,.165]))
      }else if(sensor.kind==='adc'){
        for(const y of [-.064,0,.064]) root.add(box([.015,.015,.017],DEVICE,[.106,y,.027]))
      }
    }
    const signal=new T.MeshBasicMaterial({color:teamPaint[team]})
    owned.push(signal)
    root.add(box([.042,.014,.004],signal,[0,0,.064]))
  }
  installComponents(root,shovel,config,devices)
  return {root,wheels,shovel:{node:shovel,axis:new T.Vector3(0,-1,0)},wires,devices,owned,label:'参数模型'}
}

function overviewMarker(team) {
  const canvas=document.createElement('canvas')
  canvas.width=canvas.height=32
  const ctx=canvas.getContext('2d')
  ctx.fillStyle=teamPaint[team]
  ctx.strokeStyle='#09131c';ctx.lineWidth=3
  ctx.beginPath();ctx.arc(16,16,12,0,Math.PI*2);ctx.fill();ctx.stroke()
  const texture=new T.CanvasTexture(canvas)
  texture.colorSpace=T.SRGBColorSpace
  const marker=new T.Sprite(new T.SpriteMaterial({map:texture,depthTest:false,fog:false,toneMapped:false}))
  marker.visible=false
  return marker
}

function energyBlock(team) {
  const canvas=document.createElement('canvas')
  canvas.width=128;canvas.height=128
  const ctx=canvas.getContext('2d')
  ctx.fillStyle=teamPaint[team]??'#dce2e4';ctx.fillRect(0,0,128,128)
  const texture=new T.CanvasTexture(canvas)
  texture.colorSpace=T.SRGBColorSpace
  const id={neutral:0,blue:1,yellow:2}[team]
  const marker=new Image()
  marker.onload=()=>{
    ctx.imageSmoothingEnabled=false
    ctx.drawImage(marker,12,12,104,104)
    texture.needsUpdate=true
  }
  marker.src=new URL(`textures/tag36h11-${id}.png`,import.meta.url).href
  return box([.15,.15,.15],new T.MeshStandardMaterial({map:texture,roughness:.84}))
}

function platformGeometry(vertical) {
  const vertices=[]
  const half=vertical?1.2:1.188
  const tiers=vertical?[[0,1.2],[.06,half]]:[[0,1.2],[.035,1.2],[.06,half]]
  for(const [z,r] of tiers)
    for(const [x,y] of [[-1,-1],[1,-1],[1,1],[-1,1]]) vertices.push(x*r,y*r,z)
  const top=4*(tiers.length-1)
  const indices=[top,top+1,top+2,top,top+2,top+3]
  for(let layer=0;layer<top;layer+=4) for(let i=0;i<4;i++){
    const a=layer+i,b=layer+(i+1)%4
    indices.push(a,b,b+4,a,b+4,a+4)
  }
  const geo=new T.BufferGeometry()
  geo.setAttribute('position',new T.Float32BufferAttribute(vertices,3))
  geo.setIndex(indices)
  const flat=geo.toNonIndexed();flat.computeVertexNormals();geo.dispose()
  const points=flat.getAttribute('position')
  const uv=[]
  for(let i=0;i<points.count;i++) uv.push(.5+points.getX(i)/(2*half),.5+points.getY(i)/(2*half))
  flat.setAttribute('uv',new T.Float32BufferAttribute(uv,2))
  flat.addGroup(0,6,0)
  flat.addGroup(6,24,1)
  if(!vertical) flat.addGroup(30,24,2)
  return flat
}

function platform() {
  const canvas=document.createElement('canvas')
  canvas.width=canvas.height=512
  const ctx=canvas.getContext('2d')
  const finish=ctx.createRadialGradient(256,256,0,256,256,Math.hypot(256,256))
  finish.addColorStop(0,'#eeeeec')
  finish.addColorStop(.23,'#b9b9b8')
  finish.addColorStop(.56,'#54565a')
  finish.addColorStop(.84,'#1c2025')
  finish.addColorStop(1,'#101318')
  ctx.fillStyle=finish;ctx.fillRect(0,0,512,512)
  const texture=new T.CanvasTexture(canvas)
  texture.colorSpace=T.SRGBColorSpace; texture.anisotropy=4
  const mesh=new T.Mesh(platformGeometry(false),[new T.MeshStandardMaterial({map:texture,roughness:1}),
    new T.MeshStandardMaterial({color:0x48505a,roughness:.9}),
    new T.MeshStandardMaterial({color:0x606b78,roughness:.9})])
  mesh.castShadow=true; mesh.receiveShadow=true
  return mesh
}

function venue() {
  const group=new T.Group()
  group.userData.cadReplayAssembly=true
  const backdrop=new T.Mesh(new T.PlaneGeometry(32,32),
    new T.MeshStandardMaterial({color:0x141f2a,roughness:1}))
  backdrop.position.z=-.10
  backdrop.receiveShadow=true
  group.add(backdrop)

  const seams=[]
  for(let p=-12;p<=12;p++){
    const line=p*.60
    seams.push(line,-9,-.099,line,9,-.099,-9,line,-.099,9,line,-.099)
  }
  const pattern=new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute(seams,3))
  group.add(new T.LineSegments(pattern,new T.LineBasicMaterial({
    color:0x5d7486,transparent:true,opacity:.13,
  })))

  const apron=new T.MeshBasicMaterial({color:0x23313d})
  const tape=new T.MeshBasicMaterial({color:0x496171})
  const brace=new T.MeshStandardMaterial({color:0x2c3c48,roughness:.70,metalness:.30})
  for(const side of [-1,1]){
    group.add(box([4.77,.018,.002],apron,[0,side*2.39,-.098]),
              box([.018,4.77,.002],apron,[side*2.39,0,-.098]))
    for(const end of [-1,1]){
      group.add(box([.18,.028,.002],tape,[end*2.29,side*2.39,-.096]),
                box([.028,.18,.002],tape,[end*2.39,side*2.29,-.096]),
                box([.12,.12,.075],brace,[end*1.98,side*1.98,-.049]))
    }
  }

  const base=new T.MeshStandardMaterial({color:0x303f4a,roughness:.79,metalness:.22})
  const surface=new T.MeshStandardMaterial({color:0x2a3541,roughness:.94})
  const rubber=new T.MeshStandardMaterial({color:0x1f2b34,roughness:.90})
  const cap=new T.MeshStandardMaterial({color:0x536471,roughness:.67,metalness:.17})
  group.add(box([3.96,3.96,.094],base,[0,0,-.048]),
            box([3.84,3.84,.024],surface,[0,0,-.012]),floorMark())
  const railMaterials=[
    new T.MeshBasicMaterial({color:0x28668a}),
    new T.MeshBasicMaterial({color:0x936b38}),
    new T.MeshBasicMaterial({color:0x465e70}),
  ]
  const capHeight=.005, wallBodyHeight=WALL_HEIGHT-capHeight
  for(const [x,y,sx,sy] of [[1.92,0,.04,3.88],[-1.92,0,.04,3.88],[0,1.92,3.88,.04],[0,-1.92,3.88,.04]]){
    group.add(box([sx,sy,wallBodyHeight],rubber,[x,y,wallBodyHeight/2]),
              box([sx,sy,capHeight],cap,[x,y,WALL_HEIGHT-capHeight/2]))
    const rail=railMaterials[x<0?0:x>0?1:2]
    const strip=new T.Mesh(new T.BoxGeometry(x?.004:3.58,x?3.58:.004,.014),rail)
    strip.position.set(x*1.033,y*1.033,-.023)
    group.add(strip)
  }
  const bolts=new T.InstancedMesh(new T.CylinderGeometry(.010,.010,.004,6).rotateX(Math.PI/2),brace,32)
  const placement=new T.Matrix4()
  let index=0
  for(const side of [-1,1]) for(let i=0;i<8;i++){
    const offset=-1.70+i*(3.4/7)
    bolts.setMatrixAt(index++,placement.makeTranslation(side*1.92,offset,WALL_HEIGHT))
    bolts.setMatrixAt(index++,placement.makeTranslation(offset,side*1.92,WALL_HEIGHT))
  }
  group.add(bolts)
  return group
}

function floorMark() {
  const canvas=document.createElement('canvas')
  canvas.width=canvas.height=256
  const ctx=canvas.getContext('2d')
  ctx.fillStyle='#e60000';ctx.fillRect(0,0,256,256)
  ctx.fillStyle='#ffffff';ctx.font='700 156px "Microsoft YaHei",sans-serif'
  ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText('武',128,137)
  const tex=new T.CanvasTexture(canvas);tex.colorSpace=T.SRGBColorSpace
  const mesh=new T.Mesh(new T.PlaneGeometry(.49,.49),new T.MeshStandardMaterial({map:tex,roughness:.81}))
  mesh.position.z=.06035;mesh.receiveShadow=true
  return mesh
}

function applyPose(node, pose) {
  node.position.fromArray(pose.pos)
  const [w,x,y,z]=pose.quat
  node.quaternion.set(x,y,z,w)
}

function poseDevice(scene, device, pose) {
  const {node,parent,pos,quat,offset,yaw}=device
  if(pose){
    if(node.parent!==scene) scene.add(node)
    applyPose(node,pose)
    node.translateZ(offset)
    node.rotateZ(yaw)
  }else if(node.parent!==parent){
    parent.add(node)
    node.position.copy(pos)
    node.quaternion.copy(quat)
  }
}

function setJoint(joint, angle) {
  joint.node.quaternion.copy(joint.rest)
  joint.node.rotateOnAxis(joint.axis,angle)
}

function paintSlot(node, legacy, reference) {
  for(let part=node;part;part=part.parent){
    if(legacy){
      if(/^(壳-2|侧边_支架_|_上层版_2)/.test(part.name)) return 'base'
      if(/^(测距_包裹|摄像头底板连接|相机支架2\.0)/.test(part.name)) return 'accent'
    }else if(reference){
      if(/^(上板保护|尾翼-)/.test(part.name)) return 'base'
      if(/^(尾翼柱|相机支架|最顶层激光雷达固定板)/.test(part.name)) return 'accent'
    }else if(part.name==='paint_base'||part.name==='paint_accent'){
      return part.name.slice(6)
    }
  }
  return null
}

const Y_UP_TO_Z_UP=new T.Quaternion().setFromAxisAngle(new T.Vector3(1,0,0),Math.PI/2)
const LEGACY_CAD_AXES=new T.Quaternion().setFromRotationMatrix(new T.Matrix4().makeBasis(
  new T.Vector3(0,1,0),new T.Vector3(1,0,0),new T.Vector3(0,0,-1)))

function decorateAssembly(model, config, referenceWires) {
  const root=new T.Group()
  const cad=new T.Group()
  cad.quaternion.copy(Y_UP_TO_Z_UP)
  const legacy=config.reference_model==='solidworks-2025'
  const reference=config.drive_profile==='deke-z390-1100'&&(!config.design||legacy)
  let wheels=[]
  let shovel
  const owned=new Set()
  const finishes=new Map()
  const livery=robotLivery(config)
  const carbonPlates=new Set((config.reference_plates??[]).map(plate=>plate.cad_node))
  if(legacy){
    // SolidWorks axes are left/front/down relative to the simulation's front/left/up frame.
    cad.quaternion.copy(LEGACY_CAD_AXES)
    cad.position.set(.02392175,0,-.040)
    for(const id of [3,1,4,2]){
      const node=model.getObjectByName('_轮子-'+id)
      if(!node) throw new Error('2025 SolidWorks assembly is missing a wheel')
      wheels.push({node,axis:new T.Vector3(0,0,id===3||id===4?-1:1)})
    }
    const bladeName='一体前铲-1'
    const blade=model.getObjectByName(bladeName)
    const pivot=new T.Group()
    const [x,y,z]=config.design.hinge
    pivot.position.set(y,x-cad.position.x,cad.position.z-z)
    model.add(pivot)
    model.updateMatrixWorld(true)
    const movingParts=[bladeName,'循迹保护-1','循迹保护_镜像-1','测距_包裹-1','红外_测距-4',
      '6012M激光测距传感器前下固定-1','6012M激光测距传感器20m上固定_单片-1']
    for(const name of movingParts){
      const part=model.getObjectByName(name)
      if(part) pivot.attach(part)
    }
    if(blade) shovel={node:pivot,axis:new T.Vector3(-1,0,0)}
  }else if(reference){
    // SolidWorks coordinates keep the midpoint of the wheel axles at x=-48, y=20 mm.
    cad.position.set(.048,0,-.045)
    if(config.side_rangefinder_guards){
      const coverName='激光连接件板-1'
      const left=model.getObjectByName('激光连接件整装配体-2')
      const right=model.getObjectByName('激光连接件整装配体-1')
      const cover=left?.children.find(part=>part.name.startsWith(coverName))
      const mount=right?.children.find(part=>part.name.startsWith(coverName))
      if(cover?.isMesh&&mount&&!mount.isMesh) mount.add(new T.Mesh(cover.geometry,cover.material))
    }
    model.updateMatrixWorld(true)
    for(const name of ['轮毂-3','轮毂-2','轮毂-4','轮毂-1']){
      const node=model.getObjectByName(name)
      if(!node) throw new Error(`SolidWorks export is missing ${name}`)
      const pivot=new T.Group()
      const center=new T.Box3().setFromObject(node,true).getCenter(new T.Vector3())
      model.worldToLocal(center)
      pivot.position.copy(center)
      model.add(pivot)
      model.updateMatrixWorld(true)
      pivot.attach(node)
      wheels.push({node:pivot,axis:new T.Vector3(0,0,-1)})
    }
  }else{
    for(const name of WHEELS){
      const node=model.getObjectByName('wheel_'+name)
      wheels.push(node?{node,axis:new T.Vector3(0,1,0)}:null)
    }
    const node=model.getObjectByName('shovel')
    if(node) shovel={node,axis:new T.Vector3(0,-1,0)}
  }
  model.traverse(node=>{
    if(!node.isMesh) return
    node.castShadow=true;node.receiveShadow=true
    for(let part=node;part;part=part.parent){
      if(carbonPlates.has(part.name)){node.material=CARBON;return}
    }
    const finish=paintSlot(node,legacy,reference)
    const recolor=material=>{
      if(!material.isMeshStandardMaterial||(!finish&&(reference||material.metalness<=.7))) return material
      const key=material.uuid+':'+finish
      if(finishes.has(key)) return finishes.get(key)
      const variant=material.clone()
      variant.metalness=.30
      variant.roughness=finish?.43:.52
      if(finish) variant.color.set(livery[finish])
      owned.add(variant)
      finishes.set(key,variant)
      return variant
    }
    node.material=Array.isArray(node.material)?node.material.map(recolor):recolor(node.material)
  })
  cad.add(model); root.add(cad)
  const components=[]
  const devices=new Map()
  let wires=[]
  const sensorNodes=new Map()
  const adcTemplate=config.reference_mounts?.some(row=>row.cad_template)&&
    model.getObjectByName('红外_测距-4')?.clone(true)
  if(reference&&!legacy&&config.front_guard_fill){
    const {profile:points,width}=config.front_guard_fill
    const material=new T.MeshStandardMaterial({color:livery.base,roughness:.43,metalness:.30})
    const fill=profile(points,width,material)
    fill.name='前护板填缝'
    root.add(fill)
    owned.add(material)
    components.push(fill)
  }
  if(reference&&!legacy&&referenceWires?.length){
    const wiring=new T.Group()
    wires=installWires(wiring,referenceWires,[])
    root.add(wiring)
    components.push(wiring)
  }
  if(reference&&!legacy&&config.reference_devices?.length){
    const mounted=new T.Group()
    for(const [index,sensor] of config.reference_devices.entries()){
      const row=config.reference_mounts?.find(r=>r.optical_index===index)
      const probe=sensor.kind==='imu'?boardComponent('imu'):opticalComponent(sensor,sensor.ray,row?.retained_board)
      if(sensor.kind==='imu'){
        probe.position.fromArray(sensor.pos)
        if(row?.fasteners?.some(f=>f.kind==='hot_glue')) probe.position.z-=.0018
      }
      mounted.add(probe)
      sensorNodes.set(index,probe)
    }
    root.add(mounted)
    components.push(mounted)
  }
  for(const row of config.reference_mounts??[]){
    if(row.replaces_cad_node){
      model.getObjectByName(T.PropertyBinding.sanitizeNodeName(row.replaces_cad_node))?.removeFromParent()
    }
    const holder=new T.Group()
    holder.position.fromArray(row.pos)
    if(row.link==='shovel') holder.position.add(new T.Vector3(...config.design.hinge))
    const [w,x,y,z]=row.quat
    holder.quaternion.set(x,y,z,w)
    root.add(holder)
    root.updateMatrixWorld(true)
    const cadPart=row.cad_node&&model.getObjectByName(T.PropertyBinding.sanitizeNodeName(row.cad_node))
    if(row.cad_asset){
      // Use the same installed solid as a contestant. Power leads are drawn by the harness.
      if(cadPart) cadPart.removeFromParent()
      const part=new T.Group(),asset=row.cad_asset
      part.name=asset.model
      part.position.fromArray(asset.pos)
      const [w,x,y,z]=asset.quat
      part.quaternion.set(x,y,z,w)
      holder.add(part)
    }else if(cadPart){
      holder.attach(cadPart)
      if(row.cad_raise_m) cadPart.position.z+=row.cad_raise_m
    }
    const sensor=sensorNodes.get(row.optical_index??row.id)
    if(sensor) holder.attach(sensor)
    if(!holder.children.length&&row.cad_template&&adcTemplate){
      const part=adcTemplate.clone(true)
      part.position.fromArray(row.template_center).negate()
      part.quaternion.identity()
      holder.add(part)
    }
    if(!holder.children.length){
      const [a,b,c]=row.size
      if(row.kind==='laser'&&row.model==='starship-rangefinder'){
        holder.add(opticalComponent({kind:'laser',model:row.model,housing_size:[2*a,2*b,2*c]},
                                    {pos:[0,0,c],dir:[0,0,1]},row.retained_board))
      }else if(switchKinds.has(row.kind)){
        const size=row.shape==='cylinder'?[2*a,2*a,2*b]:[2*a,2*b,2*c]
        holder.add(opticalComponent({kind:row.kind,model:row.model,housing_size:size},
                                    {pos:[0,0,size[2]/2],dir:[0,0,1]}))
      }else{
        holder.add(row.shape==='cylinder'?cylinder(a,b*2,DEVICE,[0,0,0]):box([a*2,b*2,c*2],DEVICE))
      }
    }
    if(row.retained_board){
      holder.add(rangefinderBoard(row.retained_board))
    }
    if(row.fasteners) installReferenceFasteners(holder,row.fasteners)
    if(row.link==='shovel'&&shovel) shovel.node.attach(holder)
    components.push(holder)
    if(config.reference_component_detachment!==false) trackDevice(devices,row.id,holder)
  }
  return {root,wheels,shovel,wires,devices,owned,components,label:legacy?'SolidWorks · 2025 国赛':'SolidWorks 装配'}
}

function assetURL(config) {
  if(config.reference_model==='solidworks-2025') return null // The public archive contains no national car CAD.
  if(!config.design&&config.drive_profile==='deke-z390-1100') return new URL('models/deke-2026.glb?v=2',import.meta.url)
  return null
}

function opaqueCADBatchKey(mesh) {
  if(!mesh.isMesh||mesh.isInstancedMesh||mesh.isSkinnedMesh||mesh.isBatchedMesh||mesh.morphTargetInfluences) return
  const {geometry,material}=mesh
  if(!material||material.transparent||material.transmission>0||material.wireframe||!material.depthTest||
    !material.depthWrite||Array.isArray(material)||material.isShaderMaterial||mesh.customDepthMaterial||
    mesh.customDistanceMaterial||mesh.onBeforeRender!==T.Object3D.prototype.onBeforeRender||
    mesh.onBeforeShadow!==T.Object3D.prototype.onBeforeShadow) return
  const count=geometry.index?.count??geometry.attributes.position?.count
  if(!count||geometry.drawRange.start!==0||geometry.drawRange.count<count) return
  const layout=Object.keys(geometry.attributes).sort().map(name=>{
    const attr=geometry.attributes[name]
    return [name,attr.itemSize,attr.normalized,(attr.array??attr.data.array).constructor.name].join('/')
  })
  return [material.id,Boolean(geometry.index),mesh.castShadow,mesh.receiveShadow,mesh.layers.mask,mesh.renderOrder,...layout].join(':')
}

function visibleInCADRoot(mesh,root) {
  for(let node=mesh;node!==root;node=node.parent) if(!node?.visible) return false
  return true
}

function configureCADBatch(batch,source) {
  batch.layers.mask=source.layers.mask
  batch.castShadow=source.castShadow
  batch.receiveShadow=source.receiveShadow
  batch.renderOrder=source.renderOrder
  batch.matrixAutoUpdate=false
}

function buildCADBatches(root) {
  const identical=new Map(), rigid=new Map(), batches=[]
  const add=(collection,key,mesh)=>{
    if(!collection.has(key)) collection.set(key,[])
    collection.get(key).push(mesh)
  }
  root.traverse(mesh=>{
    const key=opaqueCADBatchKey(mesh)
    if(key&&mesh.matrixWorld.determinant()>0) add(identical,key+'|'+mesh.geometry.id,mesh)
  })
  for(const meshes of identical.values()){
    const first=meshes[0]
    if(meshes.length>=3){
      const batch=new T.InstancedMesh(first.geometry,first.material,meshes.length)
      batch.instanceMatrix.setUsage(T.DynamicDrawUsage)
      batch.frustumCulled=false
      configureCADBatch(batch,first)
      batches.push({batch,meshes,frame:root,matrices:meshes.map(()=>new T.Matrix4()),ids:[]})
    }else{
      for(const mesh of meshes){
        let frame=mesh
        while(frame!==root&&!frame.userData.cadMotionFrame) frame=frame.parent
        if(visibleInCADRoot(mesh,root)) add(rigid,opaqueCADBatchKey(mesh)+'|'+frame.id,{mesh,frame})
      }
    }
  }
  for(const items of rigid.values()){
    if(items.length<2) continue
    const {frame,mesh:first}=items[0]
    const inverse=frame.matrixWorld.clone().invert()
    const inputs=items.map(({mesh})=>{
      const geometry=mesh.geometry, index=geometry.index
      const rest=new T.Matrix4().multiplyMatrices(inverse,mesh.matrixWorld)
      const attributes=Object.entries(geometry.attributes).map(([name,attr])=>[name,attr,attr.version??attr.data.version])
      return {mesh,geometry,index,indexVersion:index?.version,rest,attributes}
    })
    if(inputs.some(({rest})=>rest.determinant()<=0)) continue
    const geometry=mergeGeometries(inputs.map(({geometry,rest})=>geometry.clone().applyMatrix4(rest)))
    if(!geometry) continue
    const batch=new T.Mesh(geometry,first.material)
    configureCADBatch(batch,first)
    batches.push({batch,frame,inputs})
  }
  return {batches, shadows:buildCADShadowBatches(batches)}
}

function buildCADShadowBatches(batches) {
  const groups=new Map(), shadows=[]
  for(const {batch,frame,inputs} of batches){
    const {material,geometry}=batch
    if(!inputs||!batch.castShadow||material.alphaTest||material.alphaHash||material.displacementMap||
      material.clippingPlanes?.length||material.opacity!==1) continue
    const key=[frame.id,batch.layers.mask,material.side,material.shadowSide,Boolean(geometry.index)].join(':')
    if(!groups.has(key)) groups.set(key,{frame,solids:[]})
    groups.get(key).solids.push(batch)
  }
  for(const {frame,solids} of groups.values()){
    if(solids.length<3) continue
    const inputs=solids.map(({geometry})=>new T.BufferGeometry()
      .setAttribute('position',geometry.attributes.position).setIndex(geometry.index))
    const geometry=mergeGeometries(inputs)
    const first=solids[0]
    const material=new T.MeshBasicMaterial({colorWrite:false,depthWrite:false,
      side:first.material.side,shadowSide:first.material.shadowSide})
    const batch=new T.Mesh(geometry,material)
    configureCADBatch(batch,first)
    batch.receiveShadow=false
    shadows.push({batch,frame,solids})
  }
  return shadows
}

function sameCADDraw(mesh,batch,root) {
  return mesh.material===batch.material&&mesh.material.visible&&
    mesh.castShadow===batch.castShadow&&mesh.receiveShadow===batch.receiveShadow&&
    mesh.layers.mask===batch.layers.mask&&mesh.renderOrder===batch.renderOrder&&visibleInCADRoot(mesh,root)
}

function sameCADTransform(a,b) {
  return a.elements.every((value,index)=>Math.abs(value-b.elements[index])<=1e-10)
}

function updateVisibleWorld(node,force,underLOD=false) {
  if(!node.visible&&!underLOD) return
  if(node.updateMatrixWorld!==T.Object3D.prototype.updateMatrixWorld){
    node.updateMatrixWorld(force)
    return
  }
  if(node.matrixAutoUpdate) node.updateMatrix()
  if(node.matrixWorldNeedsUpdate||force){
    if(node.matrixWorldAutoUpdate){
      if(node.parent) node.matrixWorld.multiplyMatrices(node.parent.matrixWorld,node.matrix)
      else node.matrixWorld.copy(node.matrix)
    }
    node.matrixWorldNeedsUpdate=false
    force=true
  }
  for(const child of node.children) updateVisibleWorld(child,force,underLOD||node.isLOD)
}

export function batchCADDraws(draw,{preview=false}={}) {
  const cache=new Map()
  const inverse=new T.Matrix4(), parentInverse=new T.Matrix4(), relative=new T.Matrix4()
  return (scene,camera)=>{
    if(scene.overrideMaterial||!scene.children.some(node=>node.name==='championship-stadium-venue'&&node.visible)){
      return draw(scene,camera)
    }
    const roots=[]
    scene.traverseVisible(node=>{if(node.userData.cadReplayAssembly) roots.push(node)})
    if(!roots.length) return draw(scene,camera)
    const masked=[],added=[],shadowed=[]
    const manageWorld=preview&&scene.matrixWorldAutoUpdate
    if(manageWorld) updateVisibleWorld(scene,false)
    else scene.updateWorldMatrix(true,false)
    parentInverse.copy(scene.matrixWorld).invert()
    const addBatch=(batch,frame)=>{
      batch.matrix.multiplyMatrices(parentInverse,frame.matrixWorld)
      batch.matrixWorldNeedsUpdate=true
      added.push(batch)
      scene.add(batch)
      if(manageWorld) batch.updateWorldMatrix(false,false)
    }
    if(manageWorld) scene.matrixWorldAutoUpdate=false
    try {
      for(const root of roots){
        if(!manageWorld) root.updateWorldMatrix(true,true)
        const cad=cache.get(root)??buildCADBatches(root)
        cache.delete(root)
        if(cad.batches.length) cache.set(root,cad)
        for(const {batch,frame,meshes,matrices,ids,inputs} of cad.batches){
          if(batch.material.transparent||batch.material.transmission>0||batch.material.wireframe) continue
          inverse.copy(frame.matrixWorld).invert()
          if(meshes){
            let count=0, dirty=false
            for(const mesh of meshes){
              if(mesh.geometry!==batch.geometry||!sameCADDraw(mesh,batch,root)) continue
              relative.multiplyMatrices(inverse,mesh.matrixWorld)
              if(relative.determinant()<=0) continue
              if(ids[count]!==mesh.id||!sameCADTransform(relative,matrices[count])){
                batch.setMatrixAt(count,matrices[count].copy(relative))
                ids[count]=mesh.id
                dirty=true
              }
              masked.push(mesh,mesh.layers.mask)
              mesh.layers.mask=0
              count++
            }
            batch.count=count
            if(dirty) batch.instanceMatrix.needsUpdate=true
            if(!count) continue
          }else{
            const compatible=inputs.every(({mesh,geometry,index,indexVersion,rest,attributes})=>
              mesh.geometry===geometry&&geometry.index===index&&index?.version===indexVersion&&
              geometry.drawRange.start===0&&geometry.drawRange.count>=(index?.count??geometry.attributes.position.count)&&
              sameCADDraw(mesh,batch,root)&&sameCADTransform(relative.multiplyMatrices(inverse,mesh.matrixWorld),rest)&&
              attributes.every(([name,attr,version])=>geometry.attributes[name]===attr&&(attr.version??attr.data.version)===version))
            if(!compatible) continue
            for(const {mesh} of inputs){
              masked.push(mesh,mesh.layers.mask)
              mesh.layers.mask=0
            }
          }
          addBatch(batch,frame)
        }
        for(const {batch,frame,solids} of cad.shadows){
          if(!solids.every(solid=>solid.parent===scene&&solid.material.opacity===1&&
            !solid.material.alphaTest&&!solid.material.alphaHash&&!solid.material.displacementMap&&
            !solid.material.clippingPlanes?.length&&solid.material.side===batch.material.side&&
            solid.material.shadowSide===batch.material.shadowSide)) continue
          for(const solid of solids){
            solid.castShadow=false
            shadowed.push(solid)
          }
          addBatch(batch,frame)
        }
      }
      return draw(scene,camera)
    } finally {
      if(manageWorld) scene.matrixWorldAutoUpdate=true
      for(const batch of added) batch.removeFromParent()
      for(const batch of shadowed) batch.castShadow=true
      for(let i=0;i<masked.length;i+=2) masked[i].layers.mask=masked[i+1]
      // Formation shots can have all twelve cars in view together.
      const limit=preview?Math.max(8,roots.length):8
      while(cache.size>limit){
        const oldest=cache.keys().next().value
        const {batches,shadows}=cache.get(oldest)
        for(const {batch} of batches){
          if(batch.isInstancedMesh) batch.dispose()
          else batch.geometry.dispose()
        }
        for(const {batch} of shadows){
          batch.geometry.dispose()
          batch.material.dispose()
        }
        cache.delete(oldest)
      }
    }
  }
}

export class CADRenderer {
  constructor(canvas, invalidate) {
    this.canvas=canvas
    this.invalidate=invalidate
    this.webgl=new T.WebGLRenderer({canvas,antialias:true,alpha:false})
    this.webgl.setClearColor(ARENA_FOG)
    this.webgl.shadowMap.enabled=true
    this.webgl.shadowMap.type=T.PCFShadowMap
    this.webgl.toneMapping=T.ACESFilmicToneMapping
    this.webgl.toneMappingExposure=1.04
    this.scene=new T.Scene()
    this.scene.fog=new T.Fog(ARENA_FOG,5,13)
    this.camera=new T.PerspectiveCamera(CAMERA_FOV,1,.025,30)
    this.camera.up.copy(Z)
    this.cameraTarget=new T.Vector3()
    this.overviewCamera=new T.PerspectiveCamera(43,16/9,.025,30)
    this.overviewCamera.up.copy(Z)
    this.overviewCamera.position.fromArray(ARENA_EYE)
    this.overviewCamera.lookAt(...ARENA_TARGET)
    this.topCamera=new T.OrthographicCamera(-3.08,3.08,2.20,-2.20,.025,30)
    this.topCamera.up.copy(Z)
    this.topCamera.position.fromArray(TOP_EYE)
    this.topCamera.lookAt(0,0,0)
    this.desiredEye=new T.Vector3()
    this.desiredTarget=new T.Vector3()
    this.mainMode=null
    const manager=new T.LoadingManager().setURLModifier(url=>{
      if(url.startsWith('blob:')) return url
      const target=new URL(url,location.href)
      if(target.origin!==location.origin||!target.pathname.endsWith('.glb')) throw new Error('Expected a local self-contained GLB')
      return target.href
    })
    this.loader=new GLTFLoader(manager)
    this.models={}
    this.assets=new Map()
    this.mapMarkers=Object.fromEntries(TEAMS.map(team=>[team,overviewMarker(team)]))
    this.blocks=Object.fromEntries(['blue','yellow','neutral'].map(name=>[name,energyBlock(name)]))
    this.scan=new T.LineSegments(new T.BufferGeometry(),new T.LineBasicMaterial({color:0x58cfeb,transparent:true,opacity:.35}))
    this.scene.add(this.scan,...Object.values(this.blocks),...Object.values(this.mapMarkers))
    this.scene.add(new T.HemisphereLight(0xddeaff,0x566778,1.55))
    const key=new T.DirectionalLight(0xfff0df,2.05)
    key.position.set(-2.3,-3.1,5.2); key.castShadow=true
    key.shadow.mapSize.set(1536,1536)
    Object.assign(key.shadow.camera,{left:-3,right:3,top:3,bottom:-3,near:.2,far:9})
    key.shadow.bias=-.00019
    key.shadow.normalBias=.006
    key.shadow.camera.updateProjectionMatrix()
    const fill=new T.DirectionalLight(0xc3dcff,1.0);fill.position.set(3.2,2.5,3.2)
    const rim=new T.DirectionalLight(0xffcda7,.48);rim.position.set(3.3,-2.1,1.8)
    this.platform=platform()
    this.verticalEdge=false
    this.startPads=Object.fromEntries(TEAMS.map(team=>{
      const paint=new T.MeshStandardMaterial({color:team==='blue'?0x2457eb:0xffdf25,roughness:.96})
      const pad=new T.Mesh(new T.PlaneGeometry(1,1),paint)
      pad.receiveShadow=true
      this.scene.add(pad)
      return [team,pad]
    }))
    this.setStartZones()
    this.scene.add(key,fill,rim,venue(),this.platform)
  }

  setStartZones(zones={blue:[-1.595,.6,.40,.50],yellow:[1.595,-.6,.40,.50]}) {
    for(const team of TEAMS){
      const [x,y,width,depth]=zones[team]
      const pad=this.startPads[team]
      pad.position.set(x,y,.0006)
      pad.scale.set(width,depth,1)
    }
  }

  setStageEdge(vertical) {
    if(this.verticalEdge===vertical) return
    this.platform.geometry.dispose()
    this.platform.geometry=platformGeometry(vertical)
    this.verticalEdge=vertical
  }

  install(team, next) {
    const previous=this.models[team]
    if(previous?.root){
      for(const device of previous.devices.values()) poseDevice(this.scene,device)
      previous.root.removeFromParent()
      for(const material of previous.owned??[]) material.dispose()
      if(previous.label.startsWith('参数模型')) previous.root.traverse(node=>{
        if(node.isMesh) node.geometry.dispose()
      })
      else for(const component of previous.components??[]) component.traverse(node=>{
        if(node.isMesh) node.geometry.dispose()
      })
    }
    const envelopes=new Set()
    next.root.traverse(node=>{
      if(node.userData.envelopeName) envelopes.add(node.userData.envelopeName)
    })
    next.envelopes=[...envelopes]
    this.models[team]=next
    next.missingAssets=new Set()
    next.nameplateHeight=T.MathUtils.clamp(new T.Box3().setFromObject(next.root).max.z+.020,.095,.34)
    for(const joint of [...next.wheels,next.shovel].filter(Boolean)){
      joint.rest=joint.node.quaternion.clone()
      joint.node.userData.cadMotionFrame=true
    }
    for(const device of next.devices.values()) device.node.userData.cadMotionFrame=true
    next.root.userData.cadReplayAssembly=true
    this.scene.add(next.root)
    this.sensorAssets??=new Map()
    for(const [name,{url,rotation}] of Object.entries(SENSOR_ASSETS)){
      const sensors=next.root.getObjectsByProperty('name',name)
      if(!sensors.length) continue
      if(!this.sensorAssets.has(name)){
        this.sensorAssets.set(name,this.loader.loadAsync(new URL(url,import.meta.url).href)
          .then(gltf=>gltf.scene)
          .catch(error=>{
            this.sensorAssets.delete(name)
            console.warn('Could not load sensor CAD',name,error)
            return null
          }))
      }
      this.sensorAssets.get(name).then(template=>{
        if(this.models[team]!==next) return
        if(!template){
          next.missingAssets.add(name)
          this.invalidate()
          return
        }
        for(const sensor of sensors){
          for(const child of sensor.children) child.geometry.dispose()
          sensor.clear()
          const housing=template.clone(true)
          if(rotation) housing.rotateX(rotation)
          housing.traverse(node=>{
            if(!node.isMesh) return
            node.geometry=node.geometry.clone()
            if(sensor.userData.shrinkWrap) node.material=BATTERY_WRAP
            if(node.name==='road_hub'&&sensor.userData.wheelHub) node.material=sensor.userData.wheelHub
            if(node.name==='road_tread'&&sensor.userData.wheelTread) node.material=sensor.userData.wheelTread
            if(sensor.userData.wheelFit){
              const {radius,thickness}=sensor.userData.wheelFit
              fitWheelGeometry(node.geometry,radius,thickness)
            }
            node.castShadow=true;node.receiveShadow=true
          })
          sensor.add(housing)
        }
        if(this.portraitModel===next) this.portraitModel=null
        this.invalidate()
      })
    }
  }

  setRobots(robots) {
    if(this.robots===robots) return
    this.robots=robots
    for(const team of TEAMS){
      const config=robots[team]
      const url=assetURL(config)
      const hasOriginalAssembly=config.reference_model==='solidworks-2025'||(config.drive_profile==='deke-z390-1100'&&!config.design)
      if(url && hasOriginalAssembly){
        const marker=overviewMarker(team)
        marker.scale.setScalar(.10)
        this.install(team,{root:marker,wheels:[],shovel:null,wires:[],devices:new Map(),
          owned:[marker.material,marker.material.map],label:'正在加载整车 CAD'})
      }else {
        const body=kit(config,team)
        if(config.reference_model==='solidworks-2025') body.label='2025 国赛 · 回放简化外形'
        this.install(team,body)
      }
      if(!url) continue
      if(!this.assets.has(url.href)) this.assets.set(url.href,this.loader.loadAsync(url.href))
      this.assets.get(url.href).then(gltf=>{
        if(this.robots!==robots) return
        this.install(team,decorateAssembly(gltf.scene.clone(true),config,config.reference_cables))
        this.invalidate()
      }).catch(error=>{
        if(this.robots!==robots) return
        this.models[team].label=hasOriginalAssembly?'整车 CAD 未加载 · 显示场地位置':'参数模型 · CAD 未加载'
        console.warn('Could not load vehicle CAD',error)
        this.invalidate()
      })
    }
  }

  status(team){
    const model=this.models[team]
    if(model?.missingAssets.size) return model.label+' · 元器件 CAD 未加载（'+[...model.missingAssets].join('、')+'）'
    return model?.label
  }
  envelopes(team){return this.models[team]?.envelopes??[]}

  screenPan(pos){
    return T.MathUtils.clamp(new T.Vector3().fromArray(pos).project(this.camera).x,-.85,.85)
  }

  moveCamera(camera, currentTarget, followMs) {
    const eye=this.desiredEye,target=this.desiredTarget
    if(followMs===null){
      camera.position.copy(eye)
      currentTarget.copy(target)
    }else{
      const dt=Math.min(followMs,50)*.001
      const distance=Math.max(camera.position.distanceTo(eye),currentTarget.distanceTo(target))
      // A referee reset can move the target across the arena in a single frame.
      const f=Math.min(1-Math.exp(-dt/.125),distance>0?5*dt/distance:1)
      camera.position.lerp(eye,f)
      currentTarget.lerp(target,f)
    }
    camera.lookAt(currentTarget)
  }

  lookFree(dx, dy) {
    const direction=this.camera.getWorldDirection(new T.Vector3())
    const yaw=Math.atan2(direction.y,direction.x)-dx*.004
    const pitch=T.MathUtils.clamp(
      Math.atan2(direction.z,Math.hypot(direction.x,direction.y))-dy*.004,-Math.PI/2+.01,Math.PI/2-.01)
    direction.set(Math.cos(pitch)*Math.cos(yaw),Math.cos(pitch)*Math.sin(yaw),Math.sin(pitch))
    this.camera.lookAt(direction.add(this.camera.position))
  }

  moveFree(forward, right, up, alongView=false) {
    const direction=this.camera.getWorldDirection(new T.Vector3())
    const heading=new T.Vector3(direction.x,direction.y,0).normalize()
    const position=this.camera.position
    position.addScaledVector(alongView?direction:heading,forward)
    position.x+=heading.y*right
    position.y-=heading.x*right
    position.z=T.MathUtils.clamp(position.z+up,.014,10)
    position.x=T.MathUtils.clamp(position.x,-7,7)
    position.y=T.MathUtils.clamp(position.y,-7,7)
  }

  aim(camera, cars, followMs) {
    if(camera==='free'){
      if(this.mainMode===null) this.aim('arena',cars,null)
      this.mainMode=camera
      return
    }
    const target=this.desiredTarget.fromArray(ARENA_TARGET)
    const eye=this.desiredEye.fromArray(ARENA_EYE)
    const requestedCamera=camera
    if(cars){
      const available=TEAMS.filter(team=>cars[team].vehicle_state!==4)
      if(!available.length) cars=null
      else if(available.length===1&&TEAMS.includes(camera)) camera=available[0]
    }
    const single=TEAMS.includes(camera)
    const tracking=Boolean(cars)&&(camera==='follow'||single)
    if(camera==='top'){
      target.set(0,0,.018)
      eye.fromArray(TOP_EYE)
    }else if(camera==='follow'&&cars){
      const positions=TEAMS.filter(team=>cars[team].vehicle_state!==4).map(team=>cars[team].pos)
      const [a,b=a]=positions
      target.set((a[0]+b[0])*.5,(a[1]+b[1])*.5,(a[2]+b[2])*.5+.035)
      const span=Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])
      const distance=Math.max(1.76,span*1.16+1.0)
      eye.set(-.46,-.72,.52).multiplyScalar(distance).add(target)
    }else if(single&&cars){
      target.fromArray(cars[camera].pos); target.z+=.080
      const [w,x,y,z]=cars[camera].quat
      const yaw=Math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
      eye.set(.39,-.59,.33).applyAxisAngle(Z,yaw).add(target)
    }
    this.moveCamera(this.camera,this.cameraTarget,requestedCamera===this.mainMode&&tracking?followMs:null)
    this.mainMode=requestedCamera
  }

  frameCamera(camera) {
    // Preserve horizontal framing on portrait screens.
    const minimumAspect=TEAMS.includes(camera)?1.05:1.54
    const widen=Math.max(1,minimumAspect/this.camera.aspect)
    this.camera.fov=T.MathUtils.radToDeg(2*Math.atan(Math.tan(T.MathUtils.degToRad(CAMERA_FOV)/2)*widen))
    this.camera.near=camera==='free'?.008:.025
    this.camera.updateProjectionMatrix()
  }

  paintInsets(rects) {
    const scanVisible=this.scan.visible
    this.scan.visible=false
    this.webgl.shadowMap.autoUpdate=false
    this.webgl.setScissorTest(true)
    for(const {mode,x,y,width,height} of rects){
      const camera=mode==='top'?this.topCamera:this.overviewCamera
      const aspect=width/height
      if(camera.isOrthographicCamera){
        camera.right=2.20*Math.max(1,aspect)
        camera.left=-camera.right
      }else{
        camera.aspect=aspect
      }
      camera.updateProjectionMatrix()
      for(const team of TEAMS){
        const marker=this.mapMarkers[team]
        marker.visible=mode==='top'&&this.models[team].root.visible
        if(marker.visible) marker.scale.setScalar(30.8/height)
      }
      const bottom=this.height-y-height
      this.webgl.setViewport(x,bottom,width,height)
      this.webgl.setScissor(x,bottom,width,height)
      this.webgl.render(this.scene,camera)
    }
    this.webgl.setScissorTest(false)
    this.webgl.setViewport(0,0,this.width,this.height)
    this.webgl.shadowMap.autoUpdate=true
    this.scan.visible=scanVisible
    for(const marker of Object.values(this.mapMarkers)) marker.visible=false
  }

  lidar(scan,config) {
    this.scan.visible=Boolean(scan)
    if(!scan) return
    if(this.lidarPoints===scan.points&&this.lidarPose===scan.pose) return
    this.lidarPoints=scan.points
    this.lidarPose=scan.pose
    const [w,x,y,z]=scan.pose.quat
    const orientation=new T.Quaternion(x,y,z,w)
    const sensor=config.sensors.find(sensor=>sensor.id===scan.id)
    const ray=sensor?.rays?.[0]??(sensor?.scan_origin&&{pos:sensor.scan_origin,dir:[1,0,0]})
    const shovelMounted=ray&&sensor.mount==='shovel'&&config.shovel==='lift'
    const hinge=config.design?.hinge??[.095,0,-.015]
    const tilt=new T.Quaternion().setFromAxisAngle(new T.Vector3(0,-1,0),shovelMounted?scan.pose.lift:0)
    const offset=ray?.pos??[0,0,config.drive_profile==='deke-z390-1100'?.0215:.042]
    const sensorPos=new T.Vector3().fromArray(offset).applyQuaternion(tilt)
    if(shovelMounted) sensorPos.add(new T.Vector3().fromArray(hinge))
    const origin=sensorPos.applyQuaternion(orientation).add(new T.Vector3().fromArray(scan.pose.pos))
    const front=new T.Vector3(1,0,0).applyQuaternion(orientation)
    const aim=ray ? new T.Vector3().fromArray(ray.dir).applyQuaternion(tilt).applyQuaternion(orientation)
                  : new T.Vector3(Math.cos(Math.atan2(front.y,front.x)),Math.sin(Math.atan2(front.y,front.x)),0)
    const side=ray ? new T.Vector3().copy(Z).applyQuaternion(tilt).applyQuaternion(orientation).cross(aim).normalize()
                   : new T.Vector3(-aim.y,aim.x,0)
    const rays=[]
    for(let i=0;i<scan.points.length;i+=6){
      const range=scan.points[i]/1000
      if(range<=0) continue
      const a=2*Math.PI*i/scan.points.length
      const hit=origin.clone().addScaledVector(aim,range*Math.cos(a)).addScaledVector(side,range*Math.sin(a))
      rays.push(...origin,...hit)
    }
    this.scan.geometry.dispose()
    this.scan.geometry=new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute(rays,3))
  }

  paintPortrait(canvas, team) {
    const model=this.models[team]
    const width=canvas.clientWidth, height=canvas.clientHeight
    if(!model||!width||!height) return
    const ratio=Math.min(window.devicePixelRatio||1,1.65)
    const w=Math.round(width*ratio),h=Math.round(height*ratio)
    if(this.portraitModel===model&&canvas.width===w&&canvas.height===h) return

    const scene=new T.Scene()
    const figure=model.root.clone(true)
    figure.position.set(0,0,0)
    figure.quaternion.identity()
    figure.visible=true
    const bounds=new T.Box3().setFromObject(figure)
    const center=bounds.getCenter(new T.Vector3())
    figure.position.sub(center)
    const camera=new T.OrthographicCamera()
    camera.up.copy(Z)
    camera.position.set(.66,-.78,.53)
    camera.lookAt(0,0,0)
    camera.updateMatrixWorld()
    let spanX=0,spanY=0
    for(const x of [bounds.min.x,bounds.max.x])
      for(const y of [bounds.min.y,bounds.max.y])
        for(const z of [bounds.min.z,bounds.max.z]){
          const point=new T.Vector3(x,y,z).sub(center).applyMatrix4(camera.matrixWorldInverse)
          spanX=Math.max(spanX,Math.abs(point.x))
          spanY=Math.max(spanY,Math.abs(point.y))
        }
    const aspect=w/h
    const view=Math.max(spanX/aspect,spanY)*1.08
    Object.assign(camera,{left:-view*aspect,right:view*aspect,top:view,bottom:-view,near:.01,far:8})
    camera.updateProjectionMatrix()

    const key=new T.DirectionalLight(0xffefe0,1.85)
    key.position.set(.40,-.36,.62)
    const fill=new T.DirectionalLight(0xa4ccff,1.02)
    fill.position.set(-.35,.44,.21)
    scene.add(figure,key,fill,new T.HemisphereLight(0xe3efff,0x6c7687,1.52))
    const webgl=this.webgl
    const target=new T.WebGLRenderTarget(w,h,{samples:4,colorSpace:T.SRGBColorSpace})
    const previous=webgl.getRenderTarget(), color=webgl.getClearColor(new T.Color()),alpha=webgl.getClearAlpha()
    const pixels=new Uint8Array(w*h*4)
    try{
      webgl.setRenderTarget(target)
      webgl.setClearColor(0,0)
      webgl.render(scene,camera)
      webgl.readRenderTargetPixels(target,0,0,w,h,pixels)
    }finally{
      webgl.setRenderTarget(previous)
      webgl.setClearColor(color,alpha)
      target.dispose()
    }
    canvas.width=w
    canvas.height=h
    const ctx=canvas.getContext('2d')
    const image=ctx.createImageData(w,h),stride=w*4
    for(let row=0;row<h;row++) image.data.set(pixels.subarray(row*stride,(row+1)*stride),(h-row-1)*stride)
    ctx.putImageData(image,0,0)
    this.portraitModel=model
  }

  paint(frame, robots, camera, perspective, scan, followMs=null, insets=[]) {
    const width=this.canvas.clientWidth,height=this.canvas.clientHeight
    if(!width||!height) return
    const ratio=Math.min(window.devicePixelRatio||1,1.65)
    if(width!==this.width||height!==this.height||ratio!==this.pixelRatio){
      this.width=width;this.height=height;this.pixelRatio=ratio
      this.webgl.setPixelRatio(ratio); this.webgl.setSize(width,height,false)
      this.camera.aspect=width/height
      this.frameCamera(camera)
    }else if(camera!==this.mainMode){
      this.frameCamera(camera)
    }
    if(frame){
      this.setRobots(robots)
      for(const team of TEAMS){
        const car=frame.cars[team],model=this.models[team]
        model.root.visible=car.vehicle_state!==4
        applyPose(model.root,car)
        model.wheels.forEach((wheel,i)=>{if(wheel) setJoint(wheel,car.wheel_angles?.[i]??0)})
        if(model.shovel) setJoint(model.shovel,car.lift)
        const debris=car.debris
        for(const [name,device] of model.devices) poseDevice(this.scene,device,debris?.[name])
        for(const [i,wire] of model.wires.entries()){
          const {start_device,end_device}=wire.cable
          const releasedPoints=car.released_wire_paths?.[i]
          wire.group.visible=Boolean(releasedPoints)||!(debris?.[start_device]||debris?.[end_device])
          if(wire.moving||releasedPoints||wire.released)
            updateCable(wire,robots[team].design?.hinge,car.lift,releasedPoints)
          const severed=car.broken_wires?.[i]
          wire.segments.forEach((segment,j)=>{segment.visible=severed!==j})
        }
        this.mapMarkers[team].position.copy(model.root.position)
      }
      for(const [name,block] of Object.entries(this.blocks)){
        const pose=frame.blocks[name];block.visible=Boolean(pose)
        if(pose) applyPose(block,{pos:pose[0],quat:pose[1]})
      }
      this.lidar(scan,robots[perspective])
    }else{
      this.scan.visible=false
      for(const block of Object.values(this.blocks)) block.visible=false
      for(const model of Object.values(this.models))
        for(const device of model.devices.values()) poseDevice(this.scene,device)
    }
    this.aim(camera,frame?.cars,followMs)
    this.camera.updateMatrixWorld()
    const position=new T.Vector3()
    const anchors=frame&&Object.fromEntries(TEAMS.map(team=>{
      const model=this.models[team]
      if(!model.root.visible) return [team,null]
      const lift=frame.cars[team].lift??0
      const blade=(robots[team].design?.hinge?.[2]??0)+Math.sin(lift)*.16
      position.copy(model.root.position)
      position.z+=Math.max(model.nameplateHeight,blade+.030)
      position.project(this.camera)
      return [team,position.z<-1||position.z>1?null:[
        (position.x+1)*width/2,(1-position.y)*height/2,
      ]]
    }))
    this.nameplates??=new CarNameplates(this.canvas)
    this.nameplates.update(anchors,width,height)
    this.webgl.render(this.scene,this.camera)
    if(frame&&insets.length) this.paintInsets(insets)
  }
}
