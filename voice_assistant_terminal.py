"""Terminal-only continuous voice assistant. Run: python voice_assistant.py."""
import sys
import shutil
import os
import queue
import re
import threading
import time
from collections import deque

import numpy as np
import webrtcvad
from faster_whisper import WhisperModel
from kokoro import KPipeline
from ollama import Client

# ======================== CONFIGURATION ========================
OLLAMA_MODEL = 'gemma3:1b'
OLLAMA_HOST = 'http://127.0.0.1:11434'
OLLAMA_TIMEOUT = 180.0
OLLAMA_MAX_TOKENS = 500
ASR_MODEL = 'small'
ASR_DEVICE = 'cpu'
ASR_LANGUAGE = 'en'
ASR_BEAM_SIZE = 5
ASR_COMPUTE_CPU = 'int8'
ASR_COMPUTE_CUDA = 'float16'
ASR_RATE = 16000
TTS_REPO = 'hexgrad/Kokoro-82M'
TTS_DEVICE = 'cpu'
TTS_LANGUAGE = 'a'
TTS_VOICE = 'af_heart'
TTS_SPEED = 1.0
TTS_RATE = 24000
TTS_MIN_WORDS = 5
TTS_TARGET_WORDS = 15
TTS_MAX_WORDS = 30
VAD_MODE = 2
SILENCE_SECONDS = 1.0
FRAME_MS = 20
PRE_SPEECH_MS = 300
SPEECH_WINDOW_FRAMES = 5
SPEECH_START_FRAMES = 3
MAX_RECORD_SECONDS = 60
PLAYBACK_BLOCK_MS = 40
UI_REFRESH_SECONDS = 0.12
MIC_REOPEN_DELAY = 0.15
SYSTEM_PROMPT = ('You are a friendly conversational voice assistant. Reply in '
                 'complete, natural spoken English sentences. Use natural punctuation. '
                 'Usually reply in two to four sentences. Avoid markdown and lists.')
FRAME_SIZE = ASR_RATE * FRAME_MS // 1000

# ======================== AUDIO INPUT ==========================
def record(stop, status):
    import sounddevice as sd

    frames = queue.Queue()
    vad = webrtcvad.Vad(VAD_MODE)
    pre = deque(maxlen=PRE_SPEECH_MS // FRAME_MS)
    recent = deque(maxlen=SPEECH_WINDOW_FRAMES)
    captured = []
    started = False
    silent = 0
    limit = round(SILENCE_SECONDS * 1000 / FRAME_MS)
    status('Listening')

    def callback(indata, frame_count, timing, flags):
        frames.put(bytes(indata))

    with sd.RawInputStream(samplerate=ASR_RATE, channels=1, dtype='int16',
                           blocksize=FRAME_SIZE, callback=callback):
        while not stop.is_set():
            try:
                frame = frames.get(timeout=0.1)
            except queue.Empty:
                continue
            if len(frame) != FRAME_SIZE * 2:
                continue
            voiced = vad.is_speech(frame, ASR_RATE)
            if not started:
                pre.append(frame)
                recent.append(voiced)
                if sum(recent) >= SPEECH_START_FRAMES:
                    started = True
                    captured.extend(pre)
                    status('Hearing you')
                continue
            captured.append(frame)
            silent = 0 if voiced else silent + 1
            if silent >= limit or len(captured) * FRAME_MS >= MAX_RECORD_SECONDS * 1000:
                break
    if stop.is_set() or not captured:
        return np.empty(0, dtype=np.float32)
    return np.frombuffer(b''.join(captured), dtype='<i2').astype(np.float32) / 32768


def take_chunks(buffer, final=False):
    """Prefer complete sentences, then clauses; never split an unfinished word."""
    chunks = []
    while buffer.strip():
        cut = None
        # Require whitespace after punctuation unless the stream has finished.
        for match in re.finditer(r'[.!?]+["”\']?(?=\s|$)', buffer):
            end = match.end()
            if end == len(buffer) and not final:
                continue
            candidate = buffer[:end]
            if re.search(r'\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|e\.g|i\.e)\.$',
                         candidate, re.IGNORECASE):
                continue
            if re.search(r'(?:\b[A-Za-z]\.)+$', candidate):
                continue
            cut = end
            break
        if cut is None:
            for match in re.finditer(r'[,;:](?=\s|$)', buffer):
                if match.end() == len(buffer) and not final:
                    continue
                if len(buffer[:match.end()].split()) >= TTS_MIN_WORDS:
                    cut = match.end()
                    break
        if cut is None:
            words = list(re.finditer(r'\S+(?=\s)', buffer))
            if len(words) >= TTS_MAX_WORDS:
                cut = words[TTS_TARGET_WORDS - 1].end()
        if cut is None:
            if final:
                chunks.append(buffer.strip())
                buffer = ''
            break
        chunk = buffer[:cut].strip()
        buffer = buffer[cut:].lstrip()
        if chunk:
            chunks.append(chunk)
    return chunks, buffer

# ======================== MODEL ENGINE =========================
class Assistant:
    def __init__(self):
        self.whisper = WhisperModel(ASR_MODEL, device=ASR_DEVICE,
            compute_type=ASR_COMPUTE_CPU if ASR_DEVICE == 'cpu' else ASR_COMPUTE_CUDA)
        self.kokoro = KPipeline(lang_code=TTS_LANGUAGE, repo_id=TTS_REPO, device=TTS_DEVICE)
        self.client = Client(host=OLLAMA_HOST, timeout=OLLAMA_TIMEOUT)

    def transcribe(self, audio):
        segments, _ = self.whisper.transcribe(audio, language=ASR_LANGUAGE,
            beam_size=ASR_BEAM_SIZE, vad_filter=True)
        return ' '.join(s.text.strip() for s in segments).strip()

    def respond(self, history, stop, emit, status):
        # Three concurrent stages: token generation -> TTS -> speaker.
        text_queue = queue.Queue()
        audio_queue = queue.Queue()
        failures = queue.Queue()
        finished = threading.Event()
        started = time.perf_counter()
        metrics = {}
        parts = []

        def failed(exc):
            failures.put(exc)
            stop.set()

        def synthesize():
            total = 0.0
            try:
                while not stop.is_set():
                    try:
                        phrase = text_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if phrase is None:
                        break
                    tick = time.perf_counter()
                    for _, _, audio in self.kokoro(phrase, voice=TTS_VOICE, speed=TTS_SPEED):
                        if stop.is_set():
                            break
                        if audio is not None:
                            if hasattr(audio, 'detach'):
                                audio = audio.detach().cpu().numpy()
                            audio_queue.put(np.asarray(audio, dtype=np.float32).ravel().copy())
                    total += time.perf_counter() - tick
            except Exception as exc:
                failed(exc)
            finally:
                metrics['TTS'] = total
                audio_queue.put(None)

        def playback():
            stream = None
            try:
                import sounddevice as sd

                while not stop.is_set():
                    try:
                        audio = audio_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if audio is None:
                        break
                    if not audio.size:
                        continue
                    if stream is None:
                        stream = sd.OutputStream(samplerate=TTS_RATE, channels=1, dtype='float32',
                                                 blocksize=0, latency='low')
                        stream.start()
                        metrics['First audio'] = time.perf_counter() - started
                        status('Speaking')
                    step = TTS_RATE * PLAYBACK_BLOCK_MS // 1000
                    for offset in range(0, len(audio), step):
                        if stop.is_set():
                            break
                        stream.write(audio[offset:offset + step].reshape(-1, 1))
            except Exception as exc:
                failed(exc)
            finally:
                if stream is not None:
                    try:
                        if stop.is_set():
                            stream.abort()
                        else:
                            stream.stop()  # Wait for pending audio to finish.
                    except Exception as exc:
                        failed(exc)
                    finally:
                        stream.close()
                finished.set()

        tts = threading.Thread(target=synthesize, daemon=True)
        speaker = threading.Thread(target=playback, daemon=True)
        tts.start()
        speaker.start()
        stream = None
        pending = ''
        try:
            stream = self.client.chat(model=OLLAMA_MODEL,
                messages=[{'role': 'system', 'content': SYSTEM_PROMPT}, *history],
                stream=True, options={'num_predict': OLLAMA_MAX_TOKENS})
            for chunk in stream:
                if stop.is_set():
                    break
                token = chunk.message.content or ''
                if not token:
                    continue
                if not parts:
                    metrics['TTFT'] = time.perf_counter() - started
                parts.append(token)
                emit(token)
                pending += token
                chunks, pending = take_chunks(pending)
                for phrase in chunks:
                    text_queue.put(phrase)
            if not stop.is_set():
                chunks, pending = take_chunks(pending, final=True)
                for phrase in chunks:
                    text_queue.put(phrase)
                if not ''.join(parts).strip():
                    raise RuntimeError('Ollama returned an empty response.')
        except Exception as exc:
            failed(exc)
        finally:
            if stream is not None and hasattr(stream, 'close'):
                try:
                    stream.close()
                except Exception as exc:
                    failed(exc)
            metrics['LLM'] = time.perf_counter() - started
            text_queue.put(None)
            tts.join()
            speaker.join()
        if not failures.empty():
            raise failures.get()
        return ''.join(parts).strip(), metrics

# ======================== SESSION CONTROLLER ===================
class Conversation:
    def __init__(self):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.engine = None
        self.history = []
        self.partial = ''
        self.status = 'Ready'
        self.error = ''
        self.metrics = {}

    def set_status(self, status):
        with self.lock:
            self.status = status

    def emit(self, token):
        with self.lock:
            self.partial += token

    def snapshot(self):
        with self.lock:
            return (self.status, [dict(m) for m in self.history], self.partial,
                    dict(self.metrics), self.error)

    def active(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self):
        if self.active():
            return
        self.stop_event.clear()
        with self.lock:
            self.error = ''
            self.partial = ''
            self.status = 'Loading models' if self.engine is None else 'Listening'
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def end(self):
        self.stop_event.set()
        self.set_status('Stopping')

    def run(self):
        stop = self.stop_event
        try:
            if self.engine is None:
                self.engine = Assistant()
            while not stop.is_set():
                audio = record(stop, self.set_status)
                if stop.is_set():
                    break
                if not audio.size:
                    continue
                submitted = time.perf_counter()
                self.set_status('Transcribing')
                text = self.engine.transcribe(audio)
                asr = time.perf_counter() - submitted
                if stop.is_set():
                    break
                if not text:
                    continue
                with self.lock:
                    self.history.append({'role': 'user', 'content': text})
                    self.partial = ''
                    self.metrics = {}
                    history = [dict(m) for m in self.history]
                self.set_status('Thinking')
                reply, metrics = self.engine.respond(history, stop, self.emit, self.set_status)
                with self.lock:
                    if reply and not stop.is_set():
                        self.history.append({'role': 'assistant', 'content': reply})
                    self.partial = ''
                    self.metrics = {'ASR': asr, **metrics}
                    if 'First audio' in metrics:
                        self.metrics['Response latency'] = asr + metrics['First audio']
                # Mic opens only after speaker has drained; avoid self-transcription.
                stop.wait(MIC_REOPEN_DELAY)
        except Exception as exc:
            with self.lock:
                self.error = f'{type(exc).__name__}: {exc}'
                self.partial = ''
        finally:
            with self.lock:
                self.status = 'Error' if self.error else 'Ended'


# ======================== TERMINAL UI ===========================
def cli():
    controller = Conversation()
    print('Voice AI | Whisper Small + Gemma 3:1B + Kokoro')
    print('Speak naturally. Press Ctrl+C to end.\n', flush=True)
    controller.start()
    seen = 0
    printed = ''
    last_status = None
    try:
        while True:
            status, history, partial, metrics, error = controller.snapshot()
            if len(history) > seen:
                for message in history[seen:]:
                    if message['role'] == 'user':
                        if printed:
                            print()
                        printed = ''
                        print(f"\nYou: {message['content']}", flush=True)
                    else:
                        if not printed:
                            print('AI: ', end='', flush=True)
                        if message['content'].startswith(printed):
                            print(message['content'][len(printed):], end='', flush=True)
                        else:
                            print('\nAI: ' + message['content'], end='', flush=True)
                        print()
                        printed = ''
                        if metrics:
                            print(' | '.join(f'{k}: {v:.2f}s' for k, v in metrics.items()), flush=True)
                seen = len(history)
            if status != last_status:
                # Avoid inserting status messages into streamed response text.
                if not printed:
                    print(f'[{status}]', flush=True)
                else:
                    print(f'\n[{status}] ', end='', flush=True)
                last_status = status
            if partial and partial.startswith(printed):
                if not printed:
                    print('AI: ', end='', flush=True)
                print(partial[len(printed):], end='', flush=True)
                printed = partial
            if not controller.active():
                break
            time.sleep(UI_REFRESH_SECONDS)
    except KeyboardInterrupt:
        controller.end()
        print('\nEnding conversation...', flush=True)
    finally:
        controller.stop_event.set()
        controller.thread.join(timeout=2)
        if controller.error:
            print(f'Error: {controller.error}')
        print('\nConversation ended.')

if __name__ == '__main__':
    cli()
