const { contextBridge, ipcRenderer } = require('electron')
let flushDraft=()=>true
if(location.protocol==='http:'&&location.hostname==='127.0.0.1'&&location.pathname==='/'){
  const allowed=/^(draft\.(avatar|editing)|language|skin|task|file\.[a-f0-9]{32}\.[a-z0-9]+)$/
  const data=ipcRenderer.sendSync('draft:load')
  for(const [k,v] of Object.entries(data||{})){
    if(allowed.test(k)&&typeof v==='string'&&localStorage.getItem(k)===null)localStorage.setItem(k,v)
  }
  let last='',warned=false
  flushDraft=()=>{
    const saved=Object.fromEntries(Object.entries(localStorage).filter(([key])=>allowed.test(key)))
    const next=JSON.stringify(saved)
    if(next===last)return true
    if(ipcRenderer.sendSync('draft:save',saved)){
      last=next;warned=false
      return true
    }else if(!warned){
      warned=true
      window.dispatchEvent(new Event('vidu-draft-save-failed'))
    }
    return false
  }
  window.addEventListener('pagehide',flushDraft)
  setInterval(flushDraft,1000)
}
contextBridge.exposeInMainWorld('vidu', Object.freeze({
  windows: process.platform === 'win32',
  flushDraft,
  pick: path => ipcRenderer.invoke('folder:pick', path),
  openFolder: path => ipcRenderer.invoke('folder:open', path),
  reveal: path => ipcRenderer.invoke('result:show', path),
  social: id => ipcRenderer.invoke('social:open',id),
  updates: (command,value) => ipcRenderer.invoke('update:command',command,value)
}))
