'use strict'
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const { spawn } = require('node:child_process')
const { Readable, Transform } = require('node:stream')
const { pipeline } = require('node:stream/promises')

const REPO = 'T8mars/Comfyui-Vidu-S3-T8'
const LATEST = 'https://api.github.com/repos/'+REPO+'/releases/latest'
const RELEASES = 'https://github.com/'+REPO+'/releases'
const META = 'desktop-update.json'
const PAYLOAD = 'Vidu-S3-Desktop-Update.zip'
const MAX_ASSET = 96*1024*1024
const HEADERS = {'User-Agent':'Vidu-S3-T8star-Desktop','Accept':'application/json'}
const VERSION = /^(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})$/

function compare(a,b) {
  if (!VERSION.test(a)||!VERSION.test(b)) throw Error('Invalid application version')
  const left=a.split('.').map(Number),right=b.split('.').map(Number)
  return left[0]-right[0] || left[1]-right[1] || left[2]-right[2]
}
function read(file) {
  try { return JSON.parse(fs.readFileSync(file,'utf8')) } catch { return null }
}
function save(file,data) {
  const tmp=file+'.new-'+crypto.randomBytes(6).toString('hex')
  try {
    fs.writeFileSync(tmp,JSON.stringify(data),{flag:'wx'})
    fs.renameSync(tmp,file)
  } finally {
    fs.rmSync(tmp,{force:true})
  }
}
function directory(dir,create=true) {
  if (create) fs.mkdirSync(dir,{recursive:true})
  const info=fs.lstatSync(dir)
  if (info.isSymbolicLink()||!info.isDirectory()) throw Error('Invalid update directory')
  return dir
}
const updateRoot=resources=>path.join(resources,'.vidu-updates')
const versionDir=(root,version)=>path.join(root,'versions',version)
const downloadUrl=(tag,name)=>RELEASES+'/download/'+tag+'/'+name

function installed(root,version,runtime) {
  if (!VERSION.test(version||'')) return null
  try {
    directory(root,false)
    directory(path.join(root,'versions'),false)
    const dir=directory(versionDir(root,version),false)
    const pkg=read(path.join(dir,'package.json'))
    if (pkg?.version===version && pkg.viduRuntime===runtime && fs.statSync(path.join(dir,'main.js')).isFile()) return dir
  } catch {}
  return null
}
function bootTarget(resources,base) {
  const root=updateRoot(resources),active=read(path.join(root,'active.json'))
  if (!VERSION.test(active?.version||'')||compare(active.version,base.version)<=0) return null
  return installed(root,active.version,base.viduRuntime) || installed(root,active.previous,base.viduRuntime)
}
function confirmBoot(resources,version) {
  const root=updateRoot(resources),file=path.join(root,'active.json'),active=read(file)
  if (active?.version===version&&active.trial) save(file,{...active,trial:false})
}
function rollback(resources,version, force=false) {
  const root=updateRoot(resources),file=path.join(root,'active.json'),active=read(file)
  if (active?.version!==version||(!force&&!active.trial)) return false
  save(file,{version:active.previous||null,failed:version})
  return true
}
async function verifiedDownload(fetcher,url,file,asset,onProgress) {
  const res=await fetcher(url,{headers:{'User-Agent':HEADERS['User-Agent']},signal:AbortSignal.timeout(300000)})
  if (!res.ok||!res.body) throw Error('Download failed (HTTP '+res.status+')')
  const expected=Number(res.headers.get('content-length'))
  if (expected && expected!==asset.bytes) throw Error('Unexpected download size')
  const sha=crypto.createHash('sha256')
  let received=0
  await pipeline(Readable.fromWeb(res.body),new Transform({
    transform(chunk,_encoding,next) {
      received+=chunk.length
      if (received>asset.bytes) return next(Error('Unexpected download size'))
      sha.update(chunk)
      onProgress(received)
      next(null,chunk)
    }
  }),fs.createWriteStream(file,{flags:'wx'}))
  if (received!==asset.bytes||sha.digest('hex')!==asset.sha256) throw Error('Update failed SHA-256 verification')
}
function extract(runtime,script,archive,folder,version,compatibility) {
  return new Promise((resolve,reject)=>{
    const child=spawn(runtime,['-I','-B','-X','utf8',script,archive,folder,version,compatibility],
      {windowsHide:true,stdio:['ignore','ignore','pipe']})
    let details=''
    child.stderr.on('data',data=>{details=(details+data.toString()).slice(-950)})
    child.on('error',reject)
    child.on('close',code=>code===0?resolve():reject(Error(details.trim()||'Cannot extract application update')))
  })
}

class Updates {
  constructor({ enabled, resources, profile, runtime, script, pkg, fetcher=fetch, extracter=extract }) {
    this.enabled=enabled
    this.root=updateRoot(resources)
    this.prefs=path.join(profile,'updates.json')
    this.runtime=runtime
    this.script=script
    this.pkg=pkg
    this.fetch=fetcher
    this.extract=extracter
    this.automatic=read(this.prefs)?.automatic!==false
    this.state={phase:enabled?'idle':'unavailable',version:pkg.version}
    const pending=enabled&&read(path.join(this.root,'prepared.json'))
    if (pending?.version&&installed(this.root,pending.version,pkg.viduRuntime)&&compare(pending.version,pkg.version)>0) {
      this.state={...this.state,phase:'ready',next:pending.version}
    }
  }
  status() { return {...this.state,automatic:this.automatic,enabled:this.enabled} }
  setAutomatic(value) {
    const automatic=value===true
    save(this.prefs,{automatic})
    this.automatic=automatic
    return this.status()
  }
  start(action) {
    if (!this.enabled||this.operation) return this.status()
    this.operation=action().catch(error=>{
      this.state={...this.state,phase:'error',error:String(error?.message||error).slice(-1000)}
    }).finally(()=>{this.operation=null})
    return this.status()
  }
  check(download=false) {
    if (this.state.phase==='ready'&&download===true) return this.status()
    return this.start(async()=>{
      this.candidate=null
      this.state={version:this.pkg.version,phase:'checking'}
      const response=await this.fetch(LATEST,{headers:HEADERS,signal:AbortSignal.timeout(15000)})
      if (!response.ok) throw Error('GitHub releases (HTTP '+response.status+')')
      const release=await response.json(), tag=release.tag_name
      const next=typeof tag==='string'&&tag.startsWith('v')?tag.slice(1):''
      if (release.draft||release.prerelease||!VERSION.test(next)) throw Error('Invalid stable release')
      if (compare(next,this.pkg.version)<=0) { this.state.phase='current';return }
      this.state={...this.state,next}
      const releases=Array.isArray(release.assets)?release.assets:[]
      const asset=(name)=>releases.find(x=>x.name===name&&x.browser_download_url===downloadUrl(tag,name))
      if (!asset(META)||!asset(PAYLOAD)) { this.state.phase='manual';return }
      const meta=await this.fetch(downloadUrl(tag,META),{headers:HEADERS,signal:AbortSignal.timeout(15000)})
      if (!meta.ok) throw Error('Update manifest (HTTP '+meta.status+')')
      const raw=await meta.text()
      if (raw.length>8192) throw Error('Invalid update manifest size')
      const info=JSON.parse(raw), payload=info.asset
      if (info.schema!==1||info.version!==next||payload?.name!==PAYLOAD||!/^[a-f0-9]{64}$/.test(payload.sha256)
        ||!Number.isInteger(payload.bytes)||payload.bytes<1||payload.bytes>MAX_ASSET||asset(PAYLOAD).size!==payload.bytes) {
        throw Error('Invalid update manifest')
      }
      if (info.runtime!==this.pkg.viduRuntime) { this.state.phase='manual';return }
      if (read(path.join(this.root,'prepared.json'))?.version===next&&installed(this.root,next,this.pkg.viduRuntime)) {
        this.state.phase='ready';return
      }
      this.state={...this.state,phase:'available',total:payload.bytes}
      this.candidate={next,tag,payload}
      if (download) await this.downloadCandidate()
    })
  }
  download() {
    if (this.state.phase==='ready') return this.status()
    if (!this.candidate) return this.check(true)
    return this.start(()=>this.downloadCandidate())
  }
  async downloadCandidate() {
    const {next,tag,payload}=this.candidate
    this.state={version:this.pkg.version,next,phase:'downloading',received:0,total:payload.bytes}
    directory(this.root)
    const versions=directory(path.join(this.root,'versions'))
    const work=fs.mkdtempSync(path.join(this.root,'download-'))
    const archive=path.join(work,'app.zip'), fresh=path.join(work,'app')
    try {
      await verifiedDownload(this.fetch,downloadUrl(tag,PAYLOAD),archive,payload,n=>{this.state.received=n})
      this.state.phase='verifying'
      await this.extract(this.runtime,this.script,archive,fresh,next,this.pkg.viduRuntime)
      const final=path.join(versions,next)
      if (fs.existsSync(final)) {
        directory(final,false)
        if (read(path.join(this.root,'active.json'))?.version===next) throw Error('Update is already active')
        fs.rmSync(final,{recursive:true})
      }
      fs.renameSync(fresh,final)
      save(path.join(this.root,'prepared.json'),{version:next})
      this.state.phase='ready'
    } finally {
      fs.rmSync(work,{recursive:true,force:true})
    }
  }
  install() {
    const next=this.state.next
    if (this.state.phase!=='ready'||!installed(this.root,next,this.pkg.viduRuntime)||
        read(path.join(this.root,'prepared.json'))?.version!==next||compare(next,this.pkg.version)<=0) throw Error('No verified update is ready')
    const file=path.join(this.root,'active.json')
    const previous=installed(this.root,this.pkg.version,this.pkg.viduRuntime)?this.pkg.version:null
    save(file,{version:next,previous,trial:true})
  }
}

module.exports={ Updates, compare, bootTarget, confirmBoot, rollback, RELEASES, REPO, META, PAYLOAD }
