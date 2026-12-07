"""Bind upstream Director clients to the containing extension's Python workers."""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from urllib.parse import urlsplit

current=ContextVar("vidus3_live",default=None)


class Channel:
    """WebSocket-shaped asynchronous Python queues. No network or engine process."""
    def __init__(self,host,url):
        self.host=host
        self.path=urlsplit(url).path
        self.incoming=asyncio.Queue(32)
        self.outgoing=asyncio.Queue(64)
        self.accepted=asyncio.Event()
        self.task=None
        self.closed=False

    async def run(self):
        from starlette.websockets import WebSocket
        try:
            engine=await self.host.engine()
            endpoints={"/editing/control":"control","/editing/prepare":"prepare","/control":"control"}
            if self.path not in endpoints or self.path.startswith("/editing/")!=(self.host.job.task=="editing"):
                raise ValueError("所选工作区和当前模型不匹配")
            scope={"type":"websocket","path":self.path,"scheme":"ws","headers":[],"query_string":b"",
                   "server":("127.0.0.1",0),"client":("127.0.0.1",0),"app":engine.app}
            await getattr(engine,endpoints[self.path])(WebSocket(scope,self.incoming.get,self._emit))
        finally:
            self.accepted.set()
            if not self.closed:
                await self.outgoing.put(None)

    async def _emit(self,event):
        if event["type"]=="websocket.accept":
            self.accepted.set()
            return
        if event["type"]=="websocket.close":
            await self.outgoing.put(None)
        else:
            await self.outgoing.put(event.get("text") if event.get("text") is not None else event.get("bytes"))

    async def start(self):
        if not self.task:
            self.incoming.put_nowait({"type":"websocket.connect"})
            self.task=asyncio.create_task(self.run())
            await self.accepted.wait()
            if self.task.done() and self.task.exception():
                raise self.task.exception()
        return self

    def __await__(self):
        return self.start().__await__()

    async def __aenter__(self):
        return await self.start()

    async def __aexit__(self,*_):
        await self.close()

    def __aiter__(self):
        return self

    async def __anext__(self):
        value=await self.outgoing.get()
        if value is None:
            raise StopAsyncIteration
        return value

    async def recv(self):
        value=await self.outgoing.get()
        if value is None:
            from websockets.exceptions import ConnectionClosedOK
            raise ConnectionClosedOK(None,None)
        return value

    async def send(self,value):
        if self.closed or self.task.done():
            raise ConnectionError("本机视频会话已结束")
        field="text" if isinstance(value,str) else "bytes"
        await self.incoming.put({"type":"websocket.receive",field:value})

    async def close(self,*args,**kwargs):
        if self.closed:
            return
        self.closed=True
        if self.task:
            if not self.task.done() and not self.incoming.full():
                self.incoming.put_nowait({"type":"websocket.disconnect","code":1000})
            if not self.task.done():
                done,_=await asyncio.wait([self.task],timeout=5)
                if not done:
                    self.task.cancel()
            await asyncio.gather(self.task,return_exceptions=True)


def connect(url,**kwargs):
    host=current.get()
    if host is None:
        raise RuntimeError("请先开启本机 Vidu S3 会话")
    return Channel(host,url)
