# Nova Demo

Voice training simulator built on Amazon Nova Sonic. A new-grad engineer talks through a
fab scenario with an AI mentor, then gets feedback on how they handled it.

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

3. **Run the scenario:**

   ```bash
   .venv/bin/python nova_sonic_voice.py
   ```

   Read the briefing and spec chart, press Enter, and talk to Sam, your mentor at the etch tool.
   When you've made your decision, press `Ctrl+C` to end and get feedback.
   Allow microphone access when macOS asks, and wear headphones.

   For a plain voice chat with no scenario, run `.venv/bin/python nova_sonic_voice.py chat`.

Each session's transcript and feedback are saved to `logs/` as a `.txt` (to read) and a `.json`
(for analysis). `logs/` is git-ignored.

Scenarios live in `scenarios.py`. The numbers and hidden facts in the first scenario are placeholders.
