Local Voice Web
===============

A local voice assistant for Ubuntu. Whisper Small transcribes speech, Gemma 3
1B generates replies through Ollama, and Kokoro reads them aloud. The browser
uses one WebSocket for conversation controls, status, and live transcripts.

Setup
-----

1. Use Python 3.12 and run these commands from this folder. If you already have
   a Python 3.12 environment activated, skip the first two lines.

     python3.12 -m venv .venv
     source .venv/bin/activate
     python -m pip install -r requirements.txt

2. Install PortAudio on Ubuntu if needed.

     sudo apt install libportaudio2

3. Install Ollama using the Linux guide at https://docs.ollama.com/linux.
   If Ollama is not already running, run `ollama serve` in another terminal.
   Download the model once.

     ollama pull gemma3:1b

Run
---

  python server.py

Open http://127.0.0.1:8000 and click Start conversation. The first conversation
may take longer while Whisper and Kokoro download their model files and load.

The app uses the microphone and speakers on the machine running Python. Use it
from your Ubuntu desktop session so Python has access to the audio devices.
Click End conversation before closing the browser tab. Closing the tab leaves
the shared local conversation running. Press Ctrl+C in the terminal to stop
the web server.
