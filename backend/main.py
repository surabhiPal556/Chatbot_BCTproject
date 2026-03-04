import os
import uvicorn
import webbrowser
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI

# ===============================
# 1. LOAD ENVIRONMENT VARIABLES
# ===============================
# load_dotenv() reads the .env file located in the same folder as this script
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

# ===============================
# 2. APP CONFIGURATION
# ===============================
app = FastAPI()

# Jinja2Templates looks for your index.html inside the 'templates' folder
templates = Jinja2Templates(directory="templates")

# ===============================
# 3. API CLIENT (GROQ)
# ===============================
# Using the OpenAI-compatible client for Groq API integration
client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)

# ===============================
# 4. DATA MODELS & MEMORY
# ===============================
class UserInput(BaseModel):
    message: str

# In-memory chat history (this resets if you restart the server)
messages = [
    {"role": "system", "content": "You are a helpful assistant."}
]

# ===============================
# 5. ROUTES
# ===============================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Renders the main Chatbot UI."""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/chat")
async def chat(user_input: UserInput):
    """Processes messages and returns AI responses using Groq."""
    
    # Add the user's message to the conversation history
    messages.append({"role": "user", "content": user_input.message})

    try:
        # UPDATED MODEL: llama-3.1-8b-instant
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant", 
            messages=messages
        )

        reply = response.choices[0].message.content

        # Add the AI's response to the conversation history
        messages.append({"role": "assistant", "content": reply})
        
        return {"reply": reply}

    except Exception as e:
        print(f"Error during API call: {e}")
        return {"reply": "Sorry, I encountered an internal error with the API."}

@app.post("/clear")
async def clear_chat():
    """Resets the chat history memory."""
    global messages
    messages = [
        {"role": "system", "content": "You are a helpful assistant."}
    ]
    return {"status": "cleared"}

# ===============================
# 6. AUTOMATED LOCAL STARTUP
# ===============================
if __name__ == "__main__":
    # Automatically opens your browser to the local address
    webbrowser.open("http://127.0.0.1:8000")
    
    # Starts the FastAPI server programmatically
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)