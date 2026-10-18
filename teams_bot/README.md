# MS Teams Bot Integration

This is a **Microsoft Teams bot adapter** that connects the HR Policy RAG chatbot to Microsoft Teams.

## Quick Start

### Step 1: Start the main backend (in a separate terminal)
```
cd backend
.\venv\Scripts\activate
uvicorn main:app --reload
```

### Step 2: Start the Teams bot (in another terminal)
```
cd teams_bot
.\venv\Scripts\activate
python app.py
```
Bot will run at `http://localhost:3978`

### Step 3: Download & open Bot Framework Emulator
1. Download from: https://github.com/microsoft/BotFramework-Emulator/releases
2. Install and open it
3. Click **"Open Bot"**
4. Enter Bot URL: `http://localhost:3978/api/messages`
5. Leave **Microsoft App ID** and **Password** blank
6. Click **Connect**
7. Start chatting!

## Files
- `app.py` — Server entry point (port 3978)
- `bot.py` — Bot logic (receives Teams messages → calls /chat API → formats response)
- `.env` — Configuration
- `requirements.txt` — Python dependencies
