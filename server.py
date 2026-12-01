import asyncio
from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from voice_assistant_terminal import Conversation
import uvicorn

app = FastAPI()
voice = Conversation()
root = Path(__file__).resolve().parent

@app.get('/')
def home():
    return FileResponse(root / 'index.html')

@app.get('/style.css')
def css():
    return FileResponse(root / 'style.css', media_type='text/css')

@app.get('/app.js')
def javascript():
    return FileResponse(root / 'app.js', media_type='text/javascript')

def snapshot():
    status, history, partial, metrics, error = voice.snapshot()
    return dict(status=status, history=history, partial=partial, metrics=metrics, error=error, active=voice.active())

def run_command(command):
    if command == 'start':
        voice.start()
    elif command == 'end':
        if voice.active():
            voice.end()
    elif command == 'clear':
        if voice.active():
            return 'End conversation first.'
        with voice.lock:
            voice.history.clear()
            voice.metrics.clear()
            voice.partial = ''
            voice.error = ''
            voice.status = 'Ready'
    else:
        return 'Unknown conversation command.'
    return ''

@app.websocket('/ws')
async def conversation_socket(socket: WebSocket):
    origin = socket.headers.get('origin')
    scheme = 'https' if socket.url.scheme == 'wss' else 'http'
    host = socket.headers.get('host')
    # Only the local app's own browser page may control the microphone.
    if origin is not None and (
        socket.url.hostname not in ('localhost', '127.0.0.1', '::1')
        or origin != f'{scheme}://{host}'
    ):
        await socket.close(code=1008)
        return

    await socket.accept()
    incoming = asyncio.create_task(socket.receive_text())
    previous = None
    try:
        while True:
            current = snapshot()
            if current != previous:
                await socket.send_json({'state': current})
                previous = current

            done, _ = await asyncio.wait({incoming}, timeout=0.25)
            if done:
                command = incoming.result()
                error = run_command(command)
                previous = snapshot()
                await socket.send_json({'state': previous, 'command': command, 'error': error})
                incoming = asyncio.create_task(socket.receive_text())
    except WebSocketDisconnect:
        pass
    finally:
        incoming.cancel()
        await asyncio.gather(incoming, return_exceptions=True)

if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)
