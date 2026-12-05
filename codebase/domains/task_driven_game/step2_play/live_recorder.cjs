const fs = require('node:fs')
const path = require('node:path')
const http = require('node:http')
const { createRequire } = require('node:module')
const { spawn } = require('node:child_process')
const { once } = require('node:events')
const req = createRequire(path.join(process.env.MC_RENDER_DEPS, 'package.json'))
const { WorldView } = req('prismarine-viewer/viewer/lib/worldView')

class LiveRecorder {
  constructor (bot, output) {
    this.bot = bot; this.output = output; this.frames = []; this.active = false; this.label = 'Ready'
  }

  async start () {
    const app = req('express')()
    const dir = path.join(path.dirname(req.resolve('prismarine-viewer/package.json')), 'public')
    const original = fs.readFileSync(path.join(dir, 'index.js'), 'utf8')
    const hook = 'let h=new THREE.OrbitControls(u.camera,l.domElement);'
    if (original.split(hook).length !== 2) throw Error('Viewer bundle hook changed')
    app.get('/index.js', (_, res) => res.type('js').send(original.replace(hook, hook +
      'window.__mcPreview={viewer:u,renderer:l};')))
    app.use(req('express').static(dir))
    this.server = http.createServer(app)
    this.io = new (req('socket.io').Server)(this.server)
    this.io.on('connection', socket => {
      socket.emit('version', this.bot.version)
      const view = new WorldView(this.bot.world, 2, this.bot.entity.position, socket)
      view.init(this.bot.entity.position)
      const position = () => {
        socket.emit('position', {pos: this.bot.entity.position, yaw: this.bot.entity.yaw, pitch: this.bot.entity.pitch, addMesh: false})
        view.updatePosition(this.bot.entity.position)
      }
      this.bot.on('move', position)
      view.listenToBot(this.bot)
      position()
      socket.on('disconnect', () => {
        this.bot.removeListener('move', position)
        view.removeListenersFromBot(this.bot)
      })
    })
    await new Promise(resolve => this.server.listen(0, '127.0.0.1', resolve))
    this.profile = fs.mkdtempSync(path.join(process.env.MC_RENDER_DEPS, 'tmp', 'play-chrome-'))
    this.browser = await req('puppeteer-core').launch({
      executablePath: process.env.MC_CHROMIUM, userDataDir: this.profile, headless: true,
      args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-background-networking',
        '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
    })
    this.page = await this.browser.newPage()
    await this.page.setViewport({width: 960, height: 540, deviceScaleFactor: 1})
    const origin = `http://127.0.0.1:${this.server.address().port}/`
    await this.page.setRequestInterception(true)
    this.page.on('request', r => r.url().startsWith(origin) || /^(data|blob):/.test(r.url()) ? r.continue() : r.abort())
    await this.page.goto(origin, {waitUntil: 'networkidle0', timeout: 120000})
    await this.page.waitForFunction(() => {
      const v = window.__mcPreview?.viewer
      return v && Object.keys(v.world.loadedChunks).length > 0 && v.world.sectionsOutstanding.size === 0 && v.world.material.map?.image?.width > 0
    }, {timeout: 120000})
    this.webgl = await this.page.evaluate(() => {
      const gl = window.__mcPreview.renderer.getContext(), ext = gl.getExtension('WEBGL_debug_renderer_info')
      return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER)
    })
    if (!/swiftshader/i.test(this.webgl)) throw Error('CPU renderer not selected')
    await this.page.evaluate(() => {
      const label = document.createElement('div'); label.id = 'action-label'
      Object.assign(label.style, {position:'fixed',bottom:'0',left:'0',width:'100%',padding:'10px',color:'white',background:'#000b',font:'15px sans-serif'})
      document.body.appendChild(label)
    })
    this.encoder = spawn(process.env.MC_FFMPEG, ['-y','-loglevel','error','-f','image2pipe','-r','5','-c:v','mjpeg','-i','pipe:0',
      '-an','-c:v','libvpx','-deadline','realtime','-cpu-used','8','-b:v','1600k','-threads','4',path.join(this.output,'gameplay.webm')], {stdio:['pipe','ignore','pipe']})
    this.encoderError = ''
    this.encoder.stderr.on('data', b => { this.encoderError += b.toString() })
    this.encoder.stdin.on('error', () => {})
    this.encoderExit = new Promise(resolve => this.encoder.on('close', resolve))
    this.timer = setInterval(() => {
      if (this.active && !this.pending) this.pending = this.capture().catch(e => {this.error = String(e); this.active=false}).finally(() => {this.pending=null})
    }, 200)
    await this.capture()
  }

  async capture () {
    if (!this.page || !this.encoder) return
    const start = Date.now()
    const held = this.bot.heldItem?.name || 'empty hand'
    await this.page.evaluate(text => {document.getElementById('action-label').textContent = text},
      `LIVE MINECRAFT | ${this.label} | held ${held} | LLM thinking pauses omitted`)
    const jpeg = await this.page.screenshot({type:'jpeg',quality:85})
    if (this.encoder.exitCode !== null) throw Error(`Encoder stopped ${this.encoderError}`)
    if (!this.encoder.stdin.write(jpeg)) await once(this.encoder.stdin,'drain')
    this.frames.push({time_utc:new Date(start).toISOString(),seconds:(Date.now()-start)/1000,action:this.label})
  }

  async stop () {
    clearInterval(this.timer); this.active = false
    if (this.pending) await this.pending
    if (this.page && this.encoder && !this.error) {
      await new Promise(resolve => setTimeout(resolve, 300))
      await this.page.waitForFunction(() => window.__mcPreview.viewer.world.sectionsOutstanding.size === 0, {timeout:10000})
      await this.capture()
      await this.page.screenshot({path:path.join(this.output,'final_view.png')})
    }
    if (this.encoder) {
      this.encoder.stdin.end()
      const code = await this.encoderExit
      if (code !== 0) this.error = `Encoder exit ${code}: ${this.encoderError}`
    }
    if (this.browser) await this.browser.close()
    if (this.io) this.io.close()
    if (this.server) this.server.close()
    if (this.profile) fs.rmSync(this.profile,{recursive:true,force:true})
    const result = {renderer:'prismarine-viewer',backend:this.webgl,frames:this.frames,fps:5,error:this.error || null,
      note:'Live game state and first-person camera; thinking pauses omitted. Viewer does not draw the held hand or vanilla crack animation.'}
    fs.writeFileSync(path.join(this.output,'video_meta.json'),JSON.stringify(result,null,2)+'\n')
    return result
  }
}
module.exports = {LiveRecorder}
