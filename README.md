# Nova Demo

Voice chat with Amazon Nova Sonic.

## Run the demo

1. **Add your AWS keys.** Copy `.env.example` to `.env` and fill in an IAM access key:

   ```
   AWS_ACCESS_KEY_ID=AKIA...
   AWS_SECRET_ACCESS_KEY=...
   AWS_REGION=us-east-1
   ```

2. **Install** (Python 3.12+):

   ```bash
   uv venv --python 3.12
   uv pip install -r requirements.txt
   ```

3. **Start the voice chat:**

   ```bash
   .venv/bin/python nova_sonic_voice.py
   ```

   Allow microphone access when macOS asks, wear headphones, and start talking.
   Press `Ctrl+C` to quit.
