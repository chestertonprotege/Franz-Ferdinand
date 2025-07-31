import os
from dotenv import load_dotenv
import requests
import threading
import tkinter as tk
from tkinter import scrolledtext
import pyttsx3
from cerebras.cloud.sdk import Cerebras
from groq import Groq

load_dotenv()  # Load .env file with API keys

# Retrieve API keys from environment variables
CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

# Initialize TTS engine once globally
engine = pyttsx3.init()

def speak(text):
    """Speak text using pyttsx3."""
    try:
        engine.say(text)
        engine.runAndWait()
    except RuntimeError as e:
        # Ignore if run loop already started
        print(f"⚠️ TTS error: {e}")

# === AI API call functions ===

def call_cerebras(messages):
    try:
        client = Cerebras(api_key=CEREBRAS_API_KEY)
        stream = client.chat.completions.create(
            messages=messages,
            model="qwen-3-235b-a22b-thinking-2507",
            stream=True,
            max_completion_tokens=1024,
            temperature=0.6,
            top_p=0.95
        )
        response_text = ""
        for chunk in stream:
            content = chunk.choices[0].delta.content or ""
            response_text += content
        return True, response_text
    except Exception as e:
        print(f"⚠️ Cerebras failed: {e}")
        return False, ""

def call_groq(messages):
    try:
        client = Groq(api_key=GROQ_API_KEY)
        completion = client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=messages,
            temperature=1,
            max_completion_tokens=1024,
            top_p=1,
            stream=True,
            stop=None,
        )
        response_text = ""
        for chunk in completion:
            content = chunk.choices[0].delta.content or ""
            response_text += content
        return True, response_text
    except Exception as e:
        print(f"⚠️ Groq failed: {e}")
        return False, ""

def call_nvidia(messages):
    try:
        invoke_url = "https://integrate.api.nvidia.com/v1/chat/completions"
        api_key = NVIDIA_API_KEY
        if not api_key:
            print("⚠️ NVIDIA_API_KEY not set")
            return False, ""

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json"
        }

        user_content = ""
        for msg in reversed(messages):
            if msg["role"] == "user":
                user_content = msg["content"]
                break

        payload = {
            "model": "meta/llama-4-maverick-17b-128e-instruct",
            "messages": [{"role": "user", "content": user_content}],
            "max_tokens": 512,
            "temperature": 1.00,
            "top_p": 1.00,
            "frequency_penalty": 0.00,
            "presence_penalty": 0.00,
            "stream": False
        }

        response = requests.post(invoke_url, headers=headers, json=payload)
        response.raise_for_status()
        result = response.json()
        text = result.get("choices", [{}])[0].get("message", {}).get("content", "")
        return True, text
    except Exception as e:
        print(f"⚠️ NVIDIA failed: {e}")
        return False, ""

def get_response(messages):
    for func in (call_cerebras, call_groq, call_nvidia):
        success, response = func(messages)
        if success:
            return response
    return "Sorry, all AI services are currently unavailable."

# === GUI Chatbot ===

class ChatbotGUI:
    def __init__(self, root):
        self.root = root
        root.title("Franz Ferdinand AI Chatbot")

        self.chat_history = scrolledtext.ScrolledText(root, state='disabled', wrap='word', width=80, height=24)
        self.chat_history.pack(padx=10, pady=10)

        self.entry = tk.Entry(root, width=80)
        self.entry.pack(padx=10, pady=(0,10))
        self.entry.bind("<Return>", self.send_message)

        # BooleanVar must be created AFTER root window is created
        self.tts_enabled = tk.BooleanVar(master=root, value=False)  # Start with TTS off

        self.tts_checkbox = tk.Checkbutton(root, text="Enable Text-to-Speech", variable=self.tts_enabled)
        self.tts_checkbox.pack(padx=10, pady=(0,10))

        self.conversation = [
            {"role": "system", "content": "You are His Imperial and Royal Highness, an archduke of penetrating intellect and refined detachment..."}
        ]

    def send_message(self, event=None):
        user_msg = self.entry.get().strip()
        if not user_msg:
            return
        self.entry.delete(0, tk.END)
        self.append_chat("You", user_msg)
        self.conversation.append({"role": "user", "content": user_msg})

        # Call AI APIs in a thread to avoid freezing GUI
        threading.Thread(target=self.get_ai_response).start()

    def get_ai_response(self):
        self.append_chat("Franz Ferdinand", "...thinking...")
        response = get_response(self.conversation)
        self.conversation.append({"role": "assistant", "content": response})
        # Remove the '...thinking...' message and add actual response
        self.remove_last_message()
        self.append_chat("Franz Ferdinand", response)

        # Text to speech if enabled
        if self.tts_enabled.get():
            speak(response)

    def append_chat(self, speaker, message):
        self.chat_history.config(state='normal')
        self.chat_history.insert(tk.END, f"{speaker}: {message}\n\n")
        self.chat_history.config(state='disabled')
        self.chat_history.yview(tk.END)

    def remove_last_message(self):
        self.chat_history.config(state='normal')
        self.chat_history.delete("end-3l", "end")
        self.chat_history.config(state='disabled')

def main():
    root = tk.Tk()  # Create root window first
    chatbot_gui = ChatbotGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
