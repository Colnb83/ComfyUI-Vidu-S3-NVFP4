"""Expose an ephemeral Vidu panel on ComfyUI's own aiohttp event loop."""
from __future__ import annotations
import asyncio
from pathlib import Path
import time
import threading

from aiohttp import web,WSMsgType

from .vidus3.request import Request

LOCK=threading.RLock()
HUBS={}
HOST=None


def issue(model,resolution,seed):
    from .vidus3.live import LiveHub
    job=Request(model.model,model.root,Path("live.mp4"),"",seed=seed,resolution=resolution,gpu=model.gpu,
                placement=model.placement,attention=model.attention,precision=model.precision,text_device=model.text_device)
    hub=LiveHub(job,allow_model=False)
    with LOCK:
        if len(HUBS)>=32:
            idle=(k for k,h in HUBS.items() if not h.busy and not h.sockets and not h.network)
            key=min(idle,key=lambda k:HUBS[k].last_seen,default=None)
            if key is None:
                raise RuntimeError("实时会话已满，请先结束会话或关闭联网导演")
            old=HUBS.pop(key)
            if HOST is not None and not HOST.loop.is_closed():
                closing=old.close()
                try:
                    asyncio.run_coroutine_threadsafe(closing,HOST.loop)
                except RuntimeError:
                    closing.close()
        HUBS[hub.urlkey]=hub
    return hub.urlkey


async def handler(request):
    ticket=request.match_info["ticket"]
    with LOCK:
        hub=HUBS.get(ticket)
    if not hub:
        raise web.HTTPGone(text="会话已过期，请重新执行 Vidu S3 实时节点")
    route=request.match_info["tail"]
    prefix=request.path[:len(request.path)-len(route)].rstrip("/")
    if request.method=="POST":
        origin=request.headers.get("Origin","")
        if origin not in ("http://"+request.host,"https://"+request.host):
            raise web.HTTPForbidden()
    upgrade=request.headers.get("Upgrade","").lower()=="websocket"
    scope={"type":"websocket" if upgrade else "http","asgi":{"version":"3.0","spec_version":"2.4"},
           "http_version":"1.1","scheme":request.scheme,"method":request.method,"root_path":prefix,
           "path":request.path,"raw_path":request.path.encode(),"query_string":request.query_string.encode(),
           "headers":[(k.lower(),v) for k,v in request.raw_headers],
           "client":(request.remote or "127.0.0.1",0),"server":(request.url.host,request.url.port or 80)}
    if upgrade:
        scope["scheme"]="wss" if request.secure else "ws"
        scope["subprotocols"]=[]
        socket=web.WebSocketResponse(max_msg_size=32*1024**2,heartbeat=30)
        connected=False
        async def receive():
            nonlocal connected
            if not connected:
                connected=True
                return {"type":"websocket.connect"}
            message=await socket.receive()
            if message.type==WSMsgType.TEXT:
                return {"type":"websocket.receive","text":message.data}
            if message.type==WSMsgType.BINARY:
                return {"type":"websocket.receive","bytes":message.data}
            return {"type":"websocket.disconnect","code":socket.close_code or 1000}
        async def send(message):
            if message["type"]=="websocket.accept":
                await socket.prepare(request)
            elif message["type"]=="websocket.close":
                if not socket.prepared:
                    raise web.HTTPForbidden()
                await socket.close(code=message.get("code",1000))
            elif message.get("bytes") is not None:
                await socket.send_bytes(message["bytes"])
            else:
                await socket.send_str(message["text"])
        try:
            await hub(scope,receive,send)
        finally:
            if socket.prepared and not socket.closed:
                await socket.close()
        return socket
    result=None
    sent=False
    async def receive():
        nonlocal sent
        if sent:
            while request.transport and not request.transport.is_closing():
                await asyncio.sleep(.2)
            return {"type":"http.disconnect"}
        sent=True
        return {"type":"http.request","body":await request.read(),"more_body":False}
    async def send(message):
        nonlocal result
        if message["type"]=="http.response.start":
            result=web.StreamResponse(status=message["status"])
            for k,v in message.get("headers",[]):
                result.headers.add(k.decode("latin1"),v.decode("latin1"))
            result.headers["Cache-Control"]="no-store"
            result.headers["Referrer-Policy"]="no-referrer"
            result.headers["X-Frame-Options"]="SAMEORIGIN"
            await result.prepare(request)
        elif message["type"]=="http.response.body":
            await result.write(message.get("body",b""))
            if not message.get("more_body"):
                await result.write_eof()
    await hub(scope,receive,send)
    return result


async def sweep(host):
    try:
        while True:
            await asyncio.sleep(180)
            with LOCK:
                old=[HUBS.pop(k) for k,h in list(HUBS.items()) if not h.busy and not h.sockets and time.monotonic()-h.last_seen>3600]
            for hub in old:
                await hub.close()
    except asyncio.CancelledError:
        pass


def register(host):
    global HOST
    if host is None or getattr(host,"vidus3_registered",False):
        return
    path="/vidus3/{ticket}/{tail:.*}"
    host.routes.get(path)(handler)
    host.routes.post(path)(handler)
    host.vidus3_registered=True
    HOST=host
    async def cleanup(app):
        task=asyncio.create_task(sweep(host))
        try:
            yield
        finally:
            task.cancel()
            await task
            with LOCK:
                hubs=list(HUBS.values())
                HUBS.clear()
            await asyncio.gather(*(h.close() for h in hubs),return_exceptions=True)
    host.app.cleanup_ctx.append(cleanup)
