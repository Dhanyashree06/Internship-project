# PromptCraft AI — Prompt Engineering Studio & Chatbot

A modern, interactive AI Prompt Engineering Studio and Chatbot application built with Flask, Vanilla JavaScript, and a modern CSS design system.

## Features

- **Auth System**:
  - Sign In (`Username or Email`, `Password`)
  - Sign Up (`Full Name`, `Username or Email`, `Password`, `Confirm Password`)
  - Demo Admin Account (`admin` or `admin@promptcraft.ai` / `password123`)
  - Persistent user sessions
- **Home / Dashboard Landing Page**:
  - Hero banner with gradient typography: *Master AI Prompting — Simple, Smart & Interactive*
  - Quick action to jump straight into the AI Chatbot
- **Prompt Engineering AI Chatbot**:
  - Empty state with quick starter prompt pills:
    - 🤖 *What is Prompt Engineering?*
    - 🧠 *Chain of Thought (CoT)*
    - 🎯 *Zero-Shot vs Few-Shot*
    - 📜 *System Prompt Guide*
  - Rich chat stream with formatted headers, code tags, bullet lists, and 💡 *Pro Tip* callouts
  - Docked bottom bar with suggestion chips (*Best Practices*, *ReAct Framework*, *Temperature & Top-P*, *Anti-Hallucination*, *Summarization Template*)
  - Clear conversation button (`🗑`) & smooth auto-scroll
  - Light & Dark mode toggle (Sun / Moon)
- **AI Integration & Built-in Knowledge Base**:
  - Claude API integration via `ANTHROPIC_API_KEY`
  - Instant built-in prompt engineering knowledge base fallback for offline or zero-key usage.

## Setup & Running

```bash
cd ai-study-assistant
pip install -r requirements.txt

# Optional: Set Anthropic API key
# Windows (PowerShell): $env:ANTHROPIC_API_KEY="sk-ant-..."
# Linux / macOS: export ANTHROPIC_API_KEY="sk-ant-..."

python app.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.
