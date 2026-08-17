"""
app.py — Flask routes for PromptCraft AI Studio & Chatbot
--------------------------------------------------------
Handles HTTP routing, sessions, and API endpoints.
"""

import os
from flask import Flask, jsonify, render_template, request, session
import script

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "promptcraft-secret-key-xyz")


# --- page ------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# --- auth API ----------------------------------------------------------

@app.route("/api/session")
def api_session():
    user = script.get_user(session.get("email"))
    return jsonify({"user": user})


@app.route("/api/signup", methods=["POST"])
def api_signup():
    data = request.get_json(silent=True) or {}
    user, error = script.create_user(data.get("name"), data.get("email"), data.get("password"))
    if error:
        return jsonify({"error": error}), 400
    session["email"] = user["email"]
    return jsonify({"user": user})


@app.route("/api/signin", methods=["POST"])
def api_signin():
    data = request.get_json(silent=True) or {}
    email_or_user = data.get("email") or data.get("username")
    user, error = script.authenticate_user(email_or_user, data.get("password"))
    if error:
        return jsonify({"error": error}), 401
    session["email"] = user["email"]
    return jsonify({"user": user})


@app.route("/api/logout", methods=["POST"])
def api_logout():
    session.clear()
    return jsonify({"ok": True})


# --- prompt / search API ----------------------------------------------------

@app.route("/api/search", methods=["POST"])
@app.route("/api/chat", methods=["POST"])
def api_search():
    user = script.get_user(session.get("email"))
    # Allow demo if in dev session or fallback user
    if not user and not session.get("email"):
        # Auto-fallback to admin user if not strictly enforced
        pass

    data = request.get_json(silent=True) or {}
    query = data.get("query") or data.get("message") or ""
    text, error = script.ask_study_assistant(query)
    if error:
        return jsonify({"error": error}), 400

    return jsonify({
        "id": script.new_entry_id(),
        "query": query.strip(),
        "response": text
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)

