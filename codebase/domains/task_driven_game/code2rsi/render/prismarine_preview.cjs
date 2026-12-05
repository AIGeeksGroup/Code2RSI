const fs = require('node:fs')
const path = require('node:path')
const os = require('node:os')
const crypto = require('node:crypto')
const http = require('node:http')
const { createRequire } = require('node:module')
const { spawn } = require('node:child_process')
const { once } = require('node:events')
const { performance } = require('node:perf_hooks')

const [snapshotFile, outputDir] = process.argv.slice(2)
if (!snapshotFile || !outputDir || !process.env.MC_RENDER_DEPS) {
  throw Error('Usage: MC_RENDER_DEPS=... node prismarine_preview.cjs snapshot.json output_dir')
}
const req = createRequire(path.join(process.env.MC_RENDER_DEPS, 'package.json'))
const puppeteer = req('puppeteer-core')
const express = req('express')
const { Server } = req('socket.io')
const { Vec3 } = req('vec3')
const version = '1.20.1'
const Chunk = req('prismarine-chunk')(version)
const data = req('minecraft-data')(version)
const snapshot = JSON.parse(fs.readFileSync(snapshotFile, 'utf8'))
const sha = b => crypto.createHash('sha256').update(b).digest('hex')
const started = performance.now()
const seconds = () => (performance.now() - started) / 1000
const frames = 120
const fps = 15
const width = 960
const height = 540
fs.mkdirSync(outputDir, { recursive: true })
const metadata = {
  status: 'running', started_at: new Date().toISOString(),
  kind: 'minecraft_textured_static_scene_preview',
  limitations: [
    'Scene visualization, not a Minecraft game execution or task completion result.',
    'Uses parsed placements with default block states. NBT and block state properties are not rendered.',
    'No physics, crafting, inventory actions, entities, or game ticks are simulated.',
    'Legacy block aliases are visualization-only and do not change source artifacts or evaluation.',
  ],
  episode_key: snapshot.episode_key, artifact_hash: snapshot.episode.artifact_hash,
  snapshot_sha256: sha(fs.readFileSync(snapshotFile)), renderer_source_sha256: sha(fs.readFileSync(__filename)),
  dependency_lock_sha256: sha(fs.readFileSync(path.join(process.env.MC_RENDER_DEPS, 'package-lock.json'))),
  prismarine_viewer_version: req('prismarine-viewer/package.json').version,
  minecraft_version: version, device: 'CPU', requested_backend: 'ANGLE SwiftShader',
  host: os.hostname(), slurm_job_id: process.env.SLURM_JOB_ID,
  cpus: process.env.SLURM_CPUS_PER_TASK, node_version: process.version,
  frames, fps, resolution: [width, height], api_calls: 0, api_cost_usd: 0,
  preparation_seconds: snapshot.preparation_seconds,
  frame_seconds: [], aliases: {}, browser_errors: [],
}
function saveMeta () {
  const filename = path.join(outputDir, 'render_meta.json')
  fs.writeFileSync(filename + '.tmp', JSON.stringify(metadata, null, 2) + '\n')
  fs.renameSync(filename + '.tmp', filename)
}

async function main () {
  let browser, server, io, encoder, profile
  saveMeta()
  try {
    const chunks = new Map()
    const prompt = snapshot.case?.prompt || ''
    const sceneMatch = prompt.match(/with a (forest|beach|desert|jungle|taiga) scene/i)
    const biomeName = process.env.MC_PREVIEW_BIOME || (sceneMatch ? sceneMatch[1].toLowerCase() : 'plains')
    const biome = data.biomesByName[biomeName]
    if (!biome) throw Error(`Unknown preview biome ${biomeName}`)
    metadata.biome = { name: biomeName, id: biome.id, source: process.env.MC_PREVIEW_BIOME ? 'explicit_environment' : sceneMatch ? 'dataset_prompt' : 'default_plains' }
    const aliases = { tallgrass: 'grass', short_grass: 'grass' }
    for (const [x, y, z, name] of snapshot.blocks) {
      const translated = aliases[name] || name
      if (!data.blocksByName[translated]) throw Error(`Unknown Minecraft ${version} block ${name}`)
      if (translated !== name) metadata.aliases[name] = translated
      const cx = Math.floor(x / 16), cz = Math.floor(z / 16)
      const key = `${cx},${cz}`
      if (!chunks.has(key)) chunks.set(key, new Chunk())
      const column = chunks.get(key)
      column.setBlockStateId(new Vec3(((x % 16) + 16) % 16, y, ((z % 16) + 16) % 16), data.blocksByName[translated].defaultState)
    }
    const columns = []
    for (const [key, column] of chunks) {
      for (let y = 60; y <= 82; y++) {
        for (let x = 0; x < 16; x++) for (let z = 0; z < 16; z++) {
          const pos = new Vec3(x, y, z)
          column.setSkyLight(pos, 15)
          column.setBiome(pos, biome.id)
        }
      }
      const [cx, cz] = key.split(',').map(Number)
      columns.push({ x: cx * 16, z: cz * 16, chunk: column.toJson() })
    }
    metadata.block_count = snapshot.blocks.length
    metadata.chunk_count = chunks.size
    const coords = [0, 1, 2].map(i => snapshot.blocks.map(b => b[i]))
    const lo = coords.map(c => Math.min(...c)), hi = coords.map(c => Math.max(...c) + 1)
    const center = lo.map((n, i) => (n + hi[i]) / 2)
    const size = Math.max(hi[0] - lo[0], hi[2] - lo[2], 8)
    metadata.camera = { mode: 'scripted_150_degree_orbit', center, radius: size * 1.1, height: size * 0.7 }

    const viewerDir = path.dirname(req.resolve('prismarine-viewer/package.json'))
    const publicDir = path.join(viewerDir, 'public')
    const original = fs.readFileSync(path.join(publicDir, 'index.js'), 'utf8')
    const hook = 'let h=new THREE.OrbitControls(u.camera,l.domElement);'
    if (original.split(hook).length !== 2) throw Error('Viewer bundle hook changed')
    const bundle = original.replace(hook, hook + 'window.__mcPreview={viewer:u,renderer:l,freeze:()=>{if(h){h.dispose();h=null}}};')
    metadata.original_bundle_sha256 = sha(original)
    const app = express()
    app.get('/index.js', (_, res) => res.type('js').send(bundle))
    app.use(express.static(publicDir))
    server = http.createServer(app)
    io = new Server(server)
    io.on('connection', socket => {
      socket.emit('version', version)
      for (const column of columns) socket.emit('loadChunk', column)
      socket.emit('position', { pos: { x: center[0], y: center[1], z: center[2] }, addMesh: false })
    })
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
    const port = server.address().port
    metadata.world_setup_seconds = seconds()

    profile = fs.mkdtempSync(path.join(process.env.MC_RENDER_DEPS, 'tmp', 'chrome-'))
    browser = await puppeteer.launch({
      executablePath: process.env.MC_CHROMIUM,
      userDataDir: profile, headless: true,
      args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-background-networking',
        '--disable-extensions', '--use-gl=angle', '--use-angle=swiftshader',
        '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
    })
    metadata.browser_version = await browser.version()
    const page = await browser.newPage()
    await page.setViewport({ width, height, deviceScaleFactor: 1 })
    await page.setRequestInterception(true)
    page.on('request', request => {
      const url = request.url()
      if (url.startsWith(`http://127.0.0.1:${port}/`) || url.startsWith('data:') || url.startsWith('blob:')) request.continue()
      else request.abort()
    })
    page.on('pageerror', error => metadata.browser_errors.push(String(error)))
    page.on('console', message => { if (message.type() === 'error') metadata.browser_errors.push(message.text()) })
    await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'networkidle0', timeout: 120000 })
    await page.waitForFunction(count => {
      const v = window.__mcPreview?.viewer
      return v && Object.keys(v.world.loadedChunks).length === count &&
        v.world.sectionsOutstanding.size === 0 && v.world.material.map?.image?.width > 0 &&
        Object.keys(v.world.sectionMeshs).length > 0
    }, { timeout: 120000 }, columns.length)
    metadata.webgl = await page.evaluate(() => {
      const r = window.__mcPreview.renderer
      const gl = r.getContext(), ext = gl.getExtension('WEBGL_debug_renderer_info')
      return { renderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
        vendor: ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR) }
    })
    if (!/swiftshader/i.test(metadata.webgl.renderer)) throw Error('CPU SwiftShader renderer was not selected')
    await page.evaluate(type => {
      window.__mcPreview.freeze()
      window.__mcPreview.viewer.camera.fov = 55
      window.__mcPreview.viewer.camera.updateProjectionMatrix()
      const label = document.createElement('div')
      label.textContent = `MINECRAFT SCENE PREVIEW | ${type.toUpperCase()} | No gameplay simulation`
      Object.assign(label.style, { position: 'fixed', left: '0', bottom: '0', padding: '10px 16px',
        color: 'white', background: '#000a', font: '14px sans-serif', width: '100%', boxSizing: 'border-box' })
      document.body.appendChild(label)
    }, snapshot.task.task_type)
    metadata.browser_setup_seconds = seconds() - metadata.world_setup_seconds
    saveMeta()

    const videoFile = path.join(outputDir, 'scene_preview.webm')
    const encoderArgs = ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-r', String(fps), '-c:v', 'mjpeg', '-i', 'pipe:0',
      '-an', '-c:v', 'libvpx', '-deadline', 'realtime', '-cpu-used', '8', '-b:v', '1800k',
      '-threads', process.env.SLURM_CPUS_PER_TASK || '4', videoFile]
    metadata.encoder = { executable: process.env.MC_FFMPEG, arguments: encoderArgs, codec: 'VP8', container: 'WebM' }
    encoder = spawn(process.env.MC_FFMPEG, encoderArgs, { stdio: ['pipe', 'ignore', 'pipe'] })
    let encoderError = ''
    encoder.stderr.on('data', data => { encoderError += data.toString() })
    const encoderExit = new Promise((resolve, reject) => {
      encoder.on('error', reject)
      encoder.on('close', code => resolve(code))
    })
    encoder.stdin.on('error', () => {})
    const renderStarted = seconds()
    for (let frame = 0; frame < frames; frame++) {
      const tick = seconds()
      const angle = (-65 + 150 * frame / (frames - 1)) * Math.PI / 180
      await page.evaluate(({ center, size, angle }) => {
        const { viewer, renderer } = window.__mcPreview
        viewer.camera.position.set(center[0] + size * 1.1 * Math.cos(angle), center[1] + size * 0.7, center[2] + size * 1.1 * Math.sin(angle))
        viewer.camera.lookAt(...center)
        viewer.camera.updateMatrixWorld()
        renderer.render(viewer.scene, viewer.camera)
      }, { center, size, angle })
      if (frame === 0) await page.screenshot({ path: path.join(outputDir, 'preview.png'), type: 'png' })
      const jpeg = await page.screenshot({ type: 'jpeg', quality: 90 })
      if (encoder.exitCode !== null) throw Error(`Encoder stopped: ${encoderError}`)
      if (!encoder.stdin.write(jpeg)) await once(encoder.stdin, 'drain')
      metadata.frame_seconds.push(seconds() - tick)
      if ((frame + 1) % 15 === 0) {
        console.log(`Rendered ${frame + 1}/${frames} frames in ${(seconds() - renderStarted).toFixed(1)} seconds`)
        saveMeta()
      }
    }
    encoder.stdin.end()
    const code = await encoderExit
    if (code !== 0) throw Error(`Encoder failed (${code}): ${encoderError}`)
    metadata.render_encode_seconds = seconds() - renderStarted
    metadata.video_bytes = fs.statSync(videoFile).size
    if (!metadata.video_bytes) throw Error('Empty video')
    metadata.video_sha256 = sha(fs.readFileSync(videoFile))
    metadata.status = 'complete'
    console.log(`Video saved to ${videoFile}`)
  } catch (error) {
    console.error(error)
    metadata.status = 'failed'
    metadata.error = error.stack
    process.exitCode = 1
  } finally {
    if (encoder && encoder.exitCode === null) encoder.kill('SIGTERM')
    if (browser) await browser.close()
    if (io) io.close()
    if (server) server.close()
    if (profile) fs.rmSync(profile, { recursive: true, force: true })
    metadata.total_seconds = seconds()
    metadata.ended_at = new Date().toISOString()
    saveMeta()
  }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
