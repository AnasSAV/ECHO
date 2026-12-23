import asyncio


class CancelOnDisconnect:
    """
    Stops working on a request once the browser has given up on it, for requests that compute
    something. Work that has already started is finished, and its result kept (see results.py).
    """

    def __init__(self, app, prefixes: tuple[str, ...]):
        self.app = app
        self.prefixes = prefixes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith(self.prefixes):
            return await self.app(scope, receive, send)

        watcher = None
        answered = False
        disconnected = False

        async def wait_for_disconnect():
            nonlocal disconnected
            message = await receive()
            while message["type"] != "http.disconnect":
                message = await receive()
            if not answered:
                disconnected = True
                handler.cancel()
            return message

        async def watched_receive():
            nonlocal watcher
            if watcher is not None:
                return await asyncio.shield(watcher)
            message = await receive()
            if message["type"] == "http.request" and not message.get("more_body"):
                # The whole request has arrived, so all that can follow is the end of the connection
                watcher = asyncio.create_task(wait_for_disconnect())
            return message

        async def watched_send(message):
            nonlocal answered
            if message["type"] == "http.response.body" and not message.get("more_body"):
                answered = True
            await send(message)

        handler = asyncio.create_task(self.app(scope, watched_receive, watched_send))
        try:
            await handler
        except asyncio.CancelledError:
            if not disconnected:
                handler.cancel()  # the server itself is stopping
                raise
        finally:
            if watcher is not None:
                watcher.cancel()
