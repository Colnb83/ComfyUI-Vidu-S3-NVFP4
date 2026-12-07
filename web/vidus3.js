import { app } from "../../scripts/app.js"
import { api } from "../../scripts/api.js"

const panels = new Map()
const english = () => document.documentElement.lang.toLowerCase().startsWith("en")

function showPanel(ticket) {
  const existing = panels.get(ticket)
  if (existing?.open) {
    existing.querySelector("button").focus()
    return
  }
  const dialog = document.createElement("dialog")
  dialog.setAttribute("aria-label",english()?"Vidu S3 live panel":"Vidu S3 实时面板")
  dialog.style.cssText = "padding:14px;border:1px solid #f5cddd;border-radius:18px;width:min(95vw,1550px);height:92vh;background:#fff7fa;box-shadow:0 14px 50px #140a1940;"
  const close = document.createElement("button")
  close.textContent = "结束并关闭 · Close"
  close.style.cssText = "cursor:pointer;float:right;border:0;border-radius:9px;background:#bd285c;color:#fff;font:14px sans-serif;padding:8px 14px;margin-bottom:8px"
  const frame = document.createElement("iframe")
  const url = api.apiURL("/vidus3/"+encodeURIComponent(ticket)+"/")
  frame.src = url+(english()?"?lang=en":"")
  frame.allow = "camera; microphone; fullscreen; autoplay"
  frame.setAttribute("title","Vidu S3")
  frame.style.cssText = "width:100%;height:calc(100% - 45px);border:none;display:block"
  close.onclick = () => dialog.close()
  const messages = new AbortController()
  window.addEventListener("message",event=>{
    if(event.origin===location.origin&&event.source===frame.contentWindow&&event.data?.type==="vidus3:close"){
      dialog.close()
    }
  },{signal:messages.signal})
  dialog.onclose = () => {
    messages.abort()
    frame.remove()
    dialog.remove()
    if (panels.get(ticket)===dialog) panels.delete(ticket)
  }
  dialog.append(close,frame)
  document.body.appendChild(dialog)
  panels.set(ticket,dialog)
  dialog.showModal()
}

app.registerExtension({
  name: "T8starAix.ViduS3",
  async beforeRegisterNodeDef(type, data) {
    if (!["T8ViduS3Live","T8ViduS3Inspect","T8ViduS3Release"].includes(data.name)) return
    const isLive = data.name === "T8ViduS3Live"
    const created = type.prototype.onNodeCreated
    const done = type.prototype.onExecuted
    type.prototype.onNodeCreated = function (...args) {
      const result = created?.apply(this,args)
      if (isLive) {
        const b=this.addWidget("button","打开实时面板 · Live",null,()=>{
          if (!this.viduTicket) return app.extensionManager.toast.add({severity:"info",summary:"Vidu S3",detail:"请先执行一次此节点 / Run this node first",life:3500})
          showPanel(this.viduTicket)
        })
        b.serialize=false
      }
      const status=this.addWidget("button","查看状态 · Status",null,()=>{
        const d=document.createElement("dialog")
        d.setAttribute("aria-label",english()?"Vidu S3 node status":"Vidu S3 节点状态")
        const pre=document.createElement("pre")
        pre.style.cssText="white-space:pre-wrap;max-height:62vh;max-width:75vw;overflow:auto;overflow-wrap:anywhere"
        pre.textContent=this.viduStatus||"请先执行节点 / Run the node first"
        const close=document.createElement("button")
        close.textContent="关闭 · Close"
        close.onclick=()=>d.close()
        d.onclose=()=>d.remove()
        d.append(pre,close);document.body.appendChild(d);d.showModal()
      })
      status.serialize=false
      return result
    }
    type.prototype.onExecuted = function(message) {
      done?.apply(this,arguments)
      this.viduTicket=message?.vidu_live?.[0]
      this.viduStatus=message?.text?.[0]||""
      if(!isLive){try{this.viduStatus=JSON.stringify(JSON.parse(this.viduStatus),null,2)}catch{}}
      this.setDirtyCanvas(true,true)
    }
  }
})
