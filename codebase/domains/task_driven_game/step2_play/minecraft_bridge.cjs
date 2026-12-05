const fs = require('node:fs'), path = require('node:path'), net = require('node:net')
const crypto = require('node:crypto'), readline = require('node:readline')
const {spawn} = require('node:child_process'), {once} = require('node:events')
const {createRequire} = require('node:module')
const req = createRequire(path.join(process.env.MC_RENDER_DEPS,'package.json'))
const {Vec3} = req('vec3')
const {pathfinder, Movements, goals} = req('mineflayer-pathfinder')
const {LiveRecorder} = require('./live_recorder.cjs')
console.log = (...a) => console.error(...a)
let bot, server, rcon, recorder, output, logging=false, activeAction=null, ticks=0
const send = x => process.stdout.write(JSON.stringify(x)+'\n')
const event = (kind,payload) => send({type:'event',kind,time_utc:new Date().toISOString(),payload})
const sleep = ms => new Promise(resolve=>setTimeout(resolve,ms))
async function deadline(p, ms, name) {
  let timer
  try { return await Promise.race([p,new Promise((_,reject)=>{timer=setTimeout(()=>reject(Error(`${name} timeout`)),ms)})]) }
  finally {clearTimeout(timer)}
}
async function port () {const s=net.createServer();await new Promise(r=>s.listen(0,'127.0.0.1',r));const p=s.address().port;await new Promise(r=>s.close(r));return p}
function point (p) {
  if (!p || !['x','y','z'].every(k=>Number.isInteger(p[k])) || Math.abs(p.x)>32 || Math.abs(p.z)>32 || p.y<60 || p.y>85) throw Error('Position outside scene bounds')
  return new Vec3(p.x,p.y,p.z)
}
function item (name) {const value=bot.registry.itemsByName[name];if(!value)throw Error('Unknown item '+name);return value}
function inHand (name) {return bot.inventory.items().find(i=>i.name===name)}
function count (value=1) {if(!Number.isInteger(value)||value<1||value>64)throw Error('Invalid count');return value}
function observe () {
  const inv={};for(const i of bot.inventory.items())inv[i.name]=(inv[i.name]||0)+i.count
  const interesting=bot.findBlocks({matching:b=>b && !['air','cave_air','void_air','grass_block','dirt','stone','sand','gravel','grass'].includes(b.name),maxDistance:40,count:80})
  const blocks=interesting.map(p=>{const b=bot.blockAt(p);return {name:b.name,position:p}})
  const containers=[]
  for(const p of bot.findBlocks({matching:b=>b && ['chest','barrel','furnace','crafting_table'].includes(b.name),maxDistance:40,count:20})) {
    const b=bot.blockAt(p);containers.push({name:b.name,position:p})
  }
  const drops=Object.values(bot.entities).filter(e=>e.name==='item').map(e=>({id:e.id,position:e.position})).slice(0,20)
  const pos=bot.entity.position
  return {position:{x:pos.x,y:pos.y,z:pos.z},yaw:bot.entity.yaw,pitch:bot.entity.pitch,
    health:bot.health,food:bot.food,inventory:inv,held_item:bot.heldItem?.name||null,blocks,workstations:containers,dropped_items:drops}
}
async function near (p,radius=2) {
  if(bot.entity.position.distanceTo(p.offset(0.5,0,0.5))<=radius+0.5)return
  await deadline(bot.pathfinder.goto(new goals.GoalNear(p.x,p.y,p.z,radius)),20000,'navigation')
}
async function execute (a) {
  const start=Date.now();const result={action:a.action,requested:a,ok:false}
  activeAction=a.action;if(recorder){recorder.label=a.action;recorder.active=true}
  try {
    const p=a.position?point(a.position):null
    switch(a.action) {
      case 'navigate': {
        if(!p)throw Error('Position required')
        const radius=a.radius??1;if(!Number.isFinite(radius)||radius<0.5||radius>2)throw Error('Invalid radius')
        await near(p,radius);break
      }
      case 'equip': {
        const held=inHand(a.item);if(!held)throw Error('Item not in inventory')
        await bot.equip(held,'hand');result.item=a.item;break
      }
      case 'dig': {
        if(!p)throw Error('Position required')
        await near(p,2);const b=bot.blockAt(p)
        if(!b||b.name==='air'||!bot.canDigBlock(b))throw Error('Block is not diggable or out of reach')
        result.block=b.name;await deadline(bot.dig(b,true),15000,'dig')
        await bot.waitForTicks(5)
        if(bot.blockAt(p)?.name===b.name)throw Error('Server has not confirmed block removal')
        break
      }
      case 'collect': {
        const drops=Object.values(bot.entities).filter(e=>e.name==='item').sort((a,b)=>a.position.distanceTo(bot.entity.position)-b.position.distanceTo(bot.entity.position)).slice(0,8)
        for(const e of drops)await near(e.position.floored(),0.5)
        await bot.waitForTicks(20);break
      }
      case 'withdraw': {
        if(!p)throw Error('Position required');await near(p,2)
        const b=bot.blockAt(p);if(!['chest','barrel'].includes(b?.name))throw Error('Expected chest or barrel')
        const win=await bot.openContainer(b)
        try {await win.withdraw(item(a.item).id,null,count(a.count))} finally {win.close()}
        result.item=a.item;break
      }
      case 'craft': {
        if(!p)throw Error('Position required');await near(p,2)
        const table=bot.blockAt(p);if(table?.name!=='crafting_table')throw Error('Expected crafting table')
        const recipes=bot.recipesFor(item(a.item).id,null,count(a.count),table)
        if(!recipes.length)throw Error('No craftable recipe with current inventory')
        await bot.craft(recipes[0],count(a.count),table);result.item=a.item;break
      }
      case 'smelt': {
        if(!p)throw Error('Position required');await near(p,2)
        const b=bot.blockAt(p);if(b?.name!=='furnace')throw Error('Expected furnace')
        const furnace=await bot.openFurnace(b)
        try {
          if(!furnace.fuelItem())await furnace.putFuel(item(a.fuel||'coal').id,null,1)
          await furnace.putInput(item(a.item).id,null,count(a.count))
          const until=Date.now()+20000
          while(!furnace.outputItem()&&Date.now()<until)await sleep(200)
          const out=furnace.outputItem();if(!out)throw Error('No furnace output within deadline')
          result.output=out.name;await furnace.takeOutput()
        } finally {furnace.close()}
        break
      }
      case 'place': {
        if(!p)throw Error('Support position required');await near(p,2)
        const held=inHand(a.item);if(!held)throw Error('Item not in inventory')
        await bot.equip(held,'hand');const support=bot.blockAt(p)
        if(!support||support.boundingBox!=='block')throw Error('Solid support required')
        const target=p.offset(0,1,0)
        await bot.placeBlock(support,new Vec3(0,1,0));await bot.waitForTicks(5)
        result.placed_block=bot.blockAt(target)?.name
        if(result.placed_block!==a.item)throw Error('Placed block does not match requested item')
        result.position=target;break
      }
      case 'look': if(!p)throw Error('Position required');await bot.lookAt(p.offset(0.5,0.5,0.5),true);break
      case 'move': {
        const n=a.ticks??10;if(!Number.isInteger(n)||n<1||n>40)throw Error('Invalid movement duration')
        const yaw=a.camera_yaw??0,pitch=a.camera_pitch??0
        if(!Number.isFinite(yaw)||Math.abs(yaw)>90||!Number.isFinite(pitch)||Math.abs(pitch)>30)throw Error('Invalid camera delta')
        await bot.look(bot.entity.yaw-yaw*Math.PI/180,Math.max(-Math.PI/2,Math.min(Math.PI/2,bot.entity.pitch-pitch*Math.PI/180)),true)
        try {for(const k of ['forward','back','left','right','jump','sprint'])bot.setControlState(k,!!a[k]);await bot.waitForTicks(n)}
        finally {bot.clearControlStates()};break
      }
      case 'wait': {
        const n=a.ticks??20;if(!Number.isInteger(n)||n<1||n>100)throw Error('Invalid wait duration')
        await bot.waitForTicks(n);break
      }
      default: throw Error('Unsupported gameplay action')
    }
    result.ok=true
  } catch(e) {
    result.error=String(e);bot.pathfinder.setGoal(null);bot.stopDigging();bot.clearControlStates()
  } finally {
    await sleep(300)
    if(recorder)recorder.active=false
    activeAction=null
    result.seconds=(Date.now()-start)/1000;event('action',result)
  }
  return result
}

async function initialize (request) {
  output=request.output;fs.mkdirSync(output,{recursive:true})
  const runtime=process.env.MC_PLAY_RUNTIME
  const accepted=JSON.parse(fs.readFileSync(path.join(runtime,'runtime.json')))
  if(!accepted.eula_accepted)throw Error('Minecraft EULA not accepted')
  const cwd=path.join(output,'server');fs.mkdirSync(cwd,{recursive:true})
  for(const name of ['libraries','versions']) {
    const dep=path.join(runtime,name);fs.mkdirSync(dep,{recursive:true})
    fs.symlinkSync(dep,path.join(cwd,name),'dir')
  }
  const serverPort=await port(),rconPort=await port(),password=crypto.randomBytes(24).toString('hex')
  fs.writeFileSync(path.join(cwd,'eula.txt'),'eula=true\n')
  const properties={
    'server-ip':'127.0.0.1','server-port':serverPort,'enable-rcon':'true','rcon.port':rconPort,'rcon.password':password,
    'online-mode':'false','enforce-secure-profile':'false','gamemode':'spectator','difficulty':'peaceful',
    'level-type':'minecraft:flat','generator-settings':JSON.stringify({biome:'minecraft:plains',layers:[{block:'minecraft:air',height:1}],structures:{structures:{}}}),
    'level-seed':'42','generate-structures':'false','view-distance':3,'simulation-distance':3,
    'spawn-protection':0,'max-players':1,'max-tick-time':60000,'enable-query':'false','sync-chunk-writes':'false',
    'allow-flight':'true','network-compression-threshold':256,
  }
  fs.writeFileSync(path.join(cwd,'server.properties'),Object.entries(properties).map(([k,v])=>`${k}=${String(v).replaceAll(':','\\:')}`).join('\n')+'\n',{mode:0o600})
  const log=fs.createWriteStream(path.join(output,'server.log'))
  const start=Date.now()
  server=spawn(path.join(runtime,'java17/bin/java'),['-Xms512M','-Xmx2G','-XX:ActiveProcessorCount=4','-jar',path.join(runtime,'server-1.20.1.jar'),'nogui'],{cwd,stdio:['pipe','pipe','pipe']})
  server.stderr.pipe(log,{end:false});server.stdout.pipe(log,{end:false})
  await deadline(new Promise((resolve,reject)=>{
    let recent='';server.stdout.on('data',b=>{recent=(recent+b.toString()).slice(-5000);if(/Done \([\d.]+s\)!/.test(recent))resolve()})
    server.once('error',reject);server.once('exit',c=>reject(Error('Minecraft exited '+c)))
  }),180000,'server startup')
  rcon=await req('rcon-client').Rcon.connect({host:'127.0.0.1',port:rconPort,password,timeout:20000})
  bot=req('mineflayer').createBot({host:'127.0.0.1',port:serverPort,username:'RSIPlayer',auth:'offline',version:'1.20.1',hideErrors:false})
  bot.on('error',e=>event('bot_error',{error:String(e)}))
  bot.on('kicked',reason=>event('bot_kicked',{reason:String(reason)}))
  await deadline(once(bot,'spawn'),60000,'player spawn')
  const setup=[]
  async function command (line,source) {
    const response=await rcon.send(line)
    setup.push({source,command:line,response})
    if(/Unknown|Incorrect|Incomplete|Expected|Invalid|not a valid|No player was found/i.test(response))throw Error(`Scene command failed: ${line}: ${response}`)
  }
  for(const line of ['gamerule doMobSpawning false','gamerule randomTickSpeed 0','gamerule keepInventory false'])await command(line,'runtime_environment')
  for(const name of ['scene.mcfunction','addtask.mcfunction']) {
    for(const raw of request.files[name].split('\n')) {
      const original=raw.trim();if(!original||original.startsWith('#'))continue
      const line=original.replace(/\b(?:minecraft:)?tallgrass\b/g,'minecraft:grass').replace(/\b(?:minecraft:)?short_grass\b/g,'minecraft:grass').replace(/\b(?:minecraft:)?yellow_flower\b/g,'minecraft:dandelion')
      if(line!==original)event('compatibility_alias',{original,executed:line})
      await command(line,name)
    }
  }
  await command('gamemode survival RSIPlayer','runtime_environment')
  await bot.waitForTicks(20)
  bot.loadPlugin(pathfinder)
  const movement=new Movements(bot);movement.canDig=false;movement.allow1by1towers=false;movement.allowParkour=false;movement.allowFreeMotion=false;movement.scafoldingBlocks=[]
  bot.pathfinder.setMovements(movement);bot.pathfinder.thinkTimeout=5000
  event('setup',{commands:setup,seconds:(Date.now()-start)/1000,minecraft_version:'1.20.1',backend:'Mineflayer + official Java server'})
  logging=true
  bot.on('physicsTick',()=>{
    if(logging && ++ticks%5===0)event('trajectory',{step:ticks,position:bot.entity.position,rotation:[bot.entity.yaw,bot.entity.pitch],action:activeAction,health:bot.health})
  })
  bot.on('blockUpdate',(before,after)=>{if(logging&&before?.name!==after?.name)event('block_update',{position:after?.position||before?.position,before:before?.name,after:after?.name})})
  bot.on('playerCollect',(collector,collected)=>{if(logging&&collector.id===bot.entity.id)event('pickup',{entity_id:collected.id,position:collected.position})})
  bot.on('death',()=>event('player_death',{}))
  if(request.record) {recorder=new LiveRecorder(bot,output);await recorder.start()}
  return observe()
}

async function close () {
  logging=false
  let video=null
  try {if(recorder)video=await recorder.stop()} catch(e){video={error:String(e)}}
  if(bot)bot.quit()
  if(rcon){try{await rcon.send('stop')}catch{};rcon.end()}
  if(server && server.exitCode===null){try{await deadline(once(server,'exit'),15000,'server shutdown')}catch{server.kill('SIGKILL')}}
  return {video}
}
process.on('SIGTERM',()=>close().finally(()=>process.exit(143)))
async function main () {
  for await (const line of readline.createInterface({input:process.stdin})) {
    let request
    try {
      request=JSON.parse(line);let value
      if(request.op==='init')value=await initialize(request)
      else if(request.op==='observe')value=observe()
      else if(request.op==='act') {
        if(!Array.isArray(request.actions)||request.actions.length<1||request.actions.length>4)throw Error('One to four actions required')
        const results=[]
        for(const a of request.actions){const r=await deadline(execute(a),45000,'gameplay action');results.push(r);if(!r.ok)break}
        value={results,state:observe()}
      } else if(request.op==='close'){
        value=await close()
        process.stdout.write(JSON.stringify({type:'response',id:request.id,value})+'\n',()=>process.exit(0))
        return
      }
      else throw Error('Unknown operation')
      send({type:'response',id:request.id,value})
    } catch(e){send({type:'response',id:request?.id,error:String(e)})}
  }
  await close()
}
main().catch(e=>{console.error(e);close().finally(()=>{process.exitCode=1})})
