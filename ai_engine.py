"""
ai_engine.py - BridgeMind v4
Intelligent AI conversation engine powered by Ollama (local LLM).
Falls back gracefully if Ollama is not running.
"""
import re, pickle, json, random, urllib.request, urllib.error
from pathlib import Path
from database import save_message, get_last_n_messages, get_user_logs

# ── Ollama config ──────────────────────────────────────────────────────────────
OLLAMA_URL   = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "phi3"   # change to "mistral", "phi3", "gemma", etc.

# ── Crisis detection ───────────────────────────────────────────────────────────
CRISIS_KWS = [
    "want to die","kill myself","end it","end my life","no reason to live",
    "better off dead","harm myself","hurt myself","suicide","suicidal",
    "disappear forever","nobody would miss","not want to be here",
    "je veux mourir","en finir","me tuer","plus envie de vivre",
]

def is_crisis(text):
    return any(k in text.lower() for k in CRISIS_KWS)

CRISIS_RESPONSE = (
    "What you just shared concerns me deeply, and I want you to know that your life matters. "
    "Please reach out to a crisis line right now — they are available 24/7: "
    "France: 3114 | Belgium: 0800 32 123 | International: findahelpline.com. "
    "You do not have to face this alone."
)

# ── NLP model (for check-in analysis only) ────────────────────────────────────
_model = None

def get_model():
    global _model
    if _model is None:
        p = Path("models/nlp_model.pkl")
        if p.exists():
            with open(p, "rb") as f:
                _model = pickle.load(f)
    return _model

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s'àâéèêëîïôùûüç]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

# ── Emotional analysis ─────────────────────────────────────────────────────────
def analyze(text, energy, isolation, anxiety):
    model  = get_model()
    text_c = clean_text(text)
    if model:
        proba     = model.predict_proba([text_c])[0]
        classes   = model.classes_
        idx       = proba.argmax()
        nlp_label = classes[idx]
        nlp_conf  = float(proba[idx])
    else:
        tl = text.lower()
        crisis_kws = ["hopeless","worthless","empty","cant cope","want to die","no point",
                      "burden","meaningless","numb","trapped","give up","sans espoir"]
        watch_kws  = ["tired","stressed","overwhelmed","lonely","anxious","sad",
                      "isolated","worried","low","down","fatigue","stresse","fragile"]
        if any(k in tl for k in crisis_kws):
            nlp_label, nlp_conf = "distress", 0.88
        elif any(k in tl for k in watch_kws):
            nlp_label, nlp_conf = "watch", 0.75
        else:
            nlp_label, nlp_conf = "stable", 0.72

    e_risk    = (10 - energy)   / 9.0
    i_risk    = (isolation - 1) / 9.0
    a_risk    = (anxiety - 1)   / 9.0
    num_score = (e_risk + i_risk + a_risk) / 3.0
    nlp_map   = {"stable": 0.1, "watch": 0.5, "distress": 0.9}
    composite = 0.60 * nlp_map[nlp_label] + 0.40 * num_score

    if composite < 0.35:   status = "stable"
    elif composite < 0.65: status = "watch"
    else:                  status = "distress"

    return {
        "nlp_label":      nlp_label,
        "nlp_confidence": round(nlp_conf * 100, 1),
        "composite":      round(composite, 3),
        "status":         status,
    }

# ── Build Ollama system prompt ─────────────────────────────────────────────────
def _build_system(user, status, recent_logs):
    history = ""
    if recent_logs:
        avg_e = sum(l["energy"]    for l in recent_logs) / len(recent_logs)
        avg_i = sum(l["isolation"] for l in recent_logs) / len(recent_logs)
        avg_a = sum(l["anxiety"]   for l in recent_logs) / len(recent_logs)
        most  = max(set(l["status"] for l in recent_logs),
                    key=[l["status"] for l in recent_logs].count)
        last  = recent_logs[0]
        history = (
            f"\nRecent history ({len(recent_logs)} entries): "
            f"avg energy {avg_e:.1f}, avg isolation {avg_i:.1f}, avg anxiety {avg_a:.1f}. "
            f"Most frequent status: {most}. "
            f"Latest: energy {last['energy']}, isolation {last['isolation']}, anxiety {last['anxiety']}."
        )

    guidance = {
        "stable":   "The user is emotionally stable today. Be warm and curious. Help them reflect on what is working.",
        "watch":    "The user is struggling. Be gentle, validating, and curious. Ask one meaningful question. Validate before advising.",
        "distress": "The user is in significant distress. Be deeply compassionate. Prioritise making them feel heard and safe. If suicidal ideation appears, provide crisis line numbers immediately.",
    }.get(status, "Be supportive and present.")

    return f"""You are BridgeMind, a warm and deeply empathetic AI emotional support companion. You respond like a calm, wise, caring friend — not a therapist with scripts.

User: {user.get('username','User')}, age {user.get('age','?')}, {user.get('social_situation','—')}.
Baseline loneliness {user.get('loneliness_base','?')}/10, stress {user.get('stress_base','?')}/10.{history}

Current emotional status: {status.upper()}
Guidance for this conversation: {guidance}

HOW YOU MUST RESPOND:
- Natural prose only. Never use bullet points, numbered lists, or headers.
- 2 to 4 sentences per reply. Longer only when the situation truly calls for depth.
- Ask at most ONE question per reply. Make it meaningful and open.
- Do not mirror the user's exact words back. Reflect the emotion beneath the words.
- Never say "I understand how you feel" — show understanding through what you say.
- Do not begin your reply with the word "I".
- When the user vents, listen and reflect first. Do not jump to solutions.
- When asked for advice, give concrete and practical suggestions.
- Respond in the same language the user writes in (French or English).
- CRITICAL: If the user mentions suicide or wanting to die, respond with compassion AND include crisis resources: France 3114 | Belgium 0800 32 123 | International findahelpline.com"""

# ── Call Ollama local API ──────────────────────────────────────────────────────
def _call_ollama(system_prompt, history_msgs):
    """
    POST to local Ollama /api/chat endpoint.
    Returns reply string or None if Ollama is unreachable.
    """
    try:
        messages = [{"role": "system", "content": system_prompt}]
        for m in history_msgs:
            role = "user" if m["role"] == "user" else "assistant"
            messages.append({"role": role, "content": m["message"]})

        # Must have at least one user message
        if not any(msg["role"] == "user" for msg in messages):
            return None

        payload = json.dumps({
            "model":    OLLAMA_MODEL,
            "messages": messages,
            "stream":   False,
            "options": {
                "temperature": 0.75,
                "num_predict": 300,
                "top_p":       0.9,
            }
        }).encode("utf-8")

        req = urllib.request.Request(
            OLLAMA_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["message"]["content"].strip()

    except urllib.error.URLError:
        return None   # Ollama not running
    except Exception:
        return None

# ── Fallback replies (when Ollama is offline) ──────────────────────────────────
_FALLBACKS = {
    "stable": [
        "Something in what you wrote tells me today has been carrying some good energy. What do you think made the difference?",
        "That sounds like a genuinely grounded moment. What has been helping you hold on to that lately?",
    ],
    "watch": [
        "That sounds heavy to carry on your own. What part of it has been sitting with you the most?",
        "Something in what you described tells me this has been building for a while. What would feel like even the smallest relief right now?",
        "That takes courage to put into words. When did things start feeling this way?",
    ],
    "distress": [
        "What you just shared matters, and I am not going to rush past it. What feels most overwhelming right now?",
        "You deserve real support with what you are carrying. Have you been able to speak with anyone about this?",
    ],
}

def _fallback(status):
    return random.choice(_FALLBACKS.get(status, _FALLBACKS["watch"]))

# ── Public interface ───────────────────────────────────────────────────────────
def generate_reply(user_message, user, current_status, turn, user_id, log_id=None):
    if is_crisis(user_message):
        save_message(user_id, "ai", CRISIS_RESPONSE, log_id, "crisis")
        return CRISIS_RESPONSE

    recent_logs = get_user_logs(user_id, limit=7)
    system      = _build_system(user, current_status, recent_logs)
    history     = get_last_n_messages(user_id, n=14)
    reply       = _call_ollama(system, history) or _fallback(current_status)

    save_message(user_id, "ai", reply, log_id, current_status)
    return reply


def standalone_reply(user_message, user, user_id, turn):
    if is_crisis(user_message):
        save_message(user_id, "ai", CRISIS_RESPONSE, None, "crisis")
        return CRISIS_RESPONSE

    quick   = analyze(user_message, 5, 5, 5)
    status  = quick["status"]
    recent_logs = get_user_logs(user_id, limit=7)
    system  = _build_system(user, status, recent_logs)
    history = get_last_n_messages(user_id, n=14)
    reply   = _call_ollama(system, history) or _fallback(status)

    save_message(user_id, "ai", reply, None, status)
    return reply


# ── RECS (used in check-in result display) ────────────────────────────────────
RECS = {
    "stable": [
        "You seem to have some good momentum — try using it to reach out to someone you have not spoken to in a while.",
        "This is a solid time to invest in something that energises you creatively or physically.",
        "Consider setting one small but meaningful intention for the week ahead.",
        "Even on good days, a 10-minute check-in with yourself in the evening can help.",
    ],
    "watch": [
        "Try one small act of self-care today — a walk, warm water, five minutes without a screen.",
        "Reach out to one person today, even just a short message. Connection is genuinely medicine.",
        "Limit news and social media for a few hours. Your nervous system may need quiet.",
        "Write down three things that are not terrible right now. They do not need to be big.",
        "Be gentle with yourself today. You are carrying more than it looks like from the outside.",
        "Try slow breathing: inhale 4 counts, hold 4, exhale 6. Repeat five times.",
    ],
    "distress": [
        "Please reach out to a professional or crisis line — France: 3114 | Belgium: 0800 32 123 | International: findahelpline.com",
        "You deserve real human support right now. Telling even one trusted person what you are going through can shift something.",
        "If you are in immediate danger, call emergency services or go to your nearest hospital.",
        "You do not have to fix everything today. One small act of self-preservation counts.",
    ],
}

# ── Activity suggestions ───────────────────────────────────────────────────────
# Each activity has: name, description, duration, category, icon_char
# Categories: movement, social, creative, mindfulness, self-care, cognitive

ACTIVITIES = {
    "stable": [
        {
            "name":        "Take a longer walk",
            "description": "Use your good energy today. Go somewhere you wouldn't normally walk to — a new street, a park, a bookshop. Let your mind wander.",
            "duration":    "30–45 min",
            "category":    "movement",
            "why":         "Sustains positive mood and builds a habit for harder days.",
        },
        {
            "name":        "Call someone you miss",
            "description": "Think of one person you haven't spoken to in a while. Don't text — call. A real voice conversation does something a message can't.",
            "duration":    "15–30 min",
            "category":    "social",
            "why":         "Stable days are the best time to invest in relationships.",
        },
        {
            "name":        "Start something creative",
            "description": "Write the first paragraph of something. Sketch a scene. Cook a new recipe from scratch. Begin without needing to finish.",
            "duration":    "45–60 min",
            "category":    "creative",
            "why":         "Creative flow deepens positive states and builds a sense of purpose.",
        },
        {
            "name":        "Gratitude journalling",
            "description": "Write down 5 specific things that are good right now — not generic, but precise. 'The coffee this morning' counts more than 'I am grateful for life'.",
            "duration":    "10 min",
            "category":    "mindfulness",
            "why":         "Specificity in gratitude has measurable effects on mood stability.",
        },
        {
            "name":        "Plan one meaningful thing for the week",
            "description": "Pick one activity — not productive, but genuinely enjoyable — and block time for it right now. Put it in your calendar before you close this page.",
            "duration":    "10 min",
            "category":    "cognitive",
            "why":         "Having something to look forward to protects against low mood.",
        },
        {
            "name":        "Move your body with intention",
            "description": "Run, cycle, swim, do yoga — whatever suits you. Push yourself slightly past comfort. Physical exertion on a good day builds resilience for harder ones.",
            "duration":    "40–60 min",
            "category":    "movement",
            "why":         "Exercise on stable days builds the habit that sustains you when you are low.",
        },
    ],

    "watch": [
        {
            "name":        "5-minute breathing reset",
            "description": "Sit comfortably. Inhale slowly for 4 counts, hold for 4, exhale for 6. Repeat 10 times. Do this before anything else today.",
            "duration":    "5 min",
            "category":    "mindfulness",
            "why":         "Activates your parasympathetic nervous system. Measurably reduces anxiety within minutes.",
        },
        {
            "name":        "A slow walk outside — no phone",
            "description": "Leave your phone at home or put it on airplane mode. Walk for 20 minutes without a destination. Look at what is around you. No podcast, no music — just the walk.",
            "duration":    "20–30 min",
            "category":    "movement",
            "why":         "Unstructured time outdoors without screen input significantly lowers cortisol.",
        },
        {
            "name":        "Write down what is heavy",
            "description": "Open a notebook or a blank document. Write everything that is weighing on you — without editing, without trying to make it coherent. Just empty it out. You don't have to read it back.",
            "duration":    "15 min",
            "category":    "cognitive",
            "why":         "Externalising thoughts reduces their emotional charge and creates mental space.",
        },
        {
            "name":        "Send one message to someone you trust",
            "description": "Not a long explanation. Just: 'Hey, been a rough few days. Thinking of you.' Let someone know you exist. You don't have to ask for help to make contact.",
            "duration":    "5 min",
            "category":    "social",
            "why":         "Small social contact breaks isolation without requiring energy you may not have.",
        },
        {
            "name":        "Take care of one basic thing",
            "description": "Drink a full glass of water. Eat something real. Shower. Open a window. These seem trivial — they are not. They are the floor under everything else.",
            "duration":    "10–20 min",
            "category":    "self-care",
            "why":         "Physical self-care directly regulates mood. Neglecting basics deepens low states.",
        },
        {
            "name":        "Watch or read something absorbing",
            "description": "Not scrolling — something with a story. A film, a novel, a documentary. Let yourself get lost in something outside your own head for a while.",
            "duration":    "45–90 min",
            "category":    "self-care",
            "why":         "Absorption in narrative reduces rumination and gives the mind a rest.",
        },
        {
            "name":        "3-things-not-terrible list",
            "description": "Write down 3 things that are not terrible right now. They do not have to be good — just not terrible. 'My bed is warm' is a valid answer.",
            "duration":    "5 min",
            "category":    "cognitive",
            "why":         "Interrupts the negativity bias that low mood creates without toxic positivity.",
        },
    ],

    "distress": [
        {
            "name":        "Ground yourself right now",
            "description": "Name 5 things you can see. 4 you can touch. 3 you can hear. 2 you can smell. 1 you can taste. Do this slowly. It will bring you back into your body.",
            "duration":    "3–5 min",
            "category":    "mindfulness",
            "why":         "The 5-4-3-2-1 grounding technique interrupts acute distress by anchoring you in the present moment.",
        },
        {
            "name":        "Tell one person how you are really doing",
            "description": "Not on social media. Not a vague hint. One person — a friend, a family member, anyone — and tell them honestly that you are struggling. You do not have to explain everything.",
            "duration":    "10–20 min",
            "category":    "social",
            "why":         "Verbalising distress to another person reduces its intensity. You are not meant to carry this alone.",
        },
        {
            "name":        "Cold water — hands or face",
            "description": "Run cold water over your hands and wrists for 30 seconds, or splash your face. It sounds too simple. Try it anyway.",
            "duration":    "2 min",
            "category":    "self-care",
            "why":         "Cold water activates the dive reflex, slowing heart rate and reducing acute emotional intensity.",
        },
        {
            "name":        "Step outside — even for 5 minutes",
            "description": "Just outside the door. Sit on a step, lean against a wall, look at the sky. You don't have to go anywhere. Just a few minutes outside the space where you've been struggling.",
            "duration":    "5–10 min",
            "category":    "movement",
            "why":         "Physical change of environment disrupts the mental loop. Even brief outdoor time reduces distress.",
        },
        {
            "name":        "Contact a professional or crisis line",
            "description": "France: 3114 (available 24/7, free) — Belgium: 0800 32 123 — International: findahelpline.com. You don't need to be in immediate danger to call. Struggling is enough reason.",
            "duration":    "Whenever you need",
            "category":    "self-care",
            "why":         "Trained support makes a real difference. You deserve more than an app right now.",
        },
        {
            "name":        "Write a letter to yourself",
            "description": "Write to yourself as if you were writing to a close friend going through exactly what you are going through. What would you say to them? Write that.",
            "duration":    "15–20 min",
            "category":    "cognitive",
            "why":         "Self-compassion writing reduces self-criticism and emotional intensity in distress.",
        },
    ],
}

# Category display config
ACTIVITY_CATEGORIES = {
    "movement":    {"label": "Movement",    "color": "#2dd4a0", "bg": "rgba(45,212,160,.1)"},
    "social":      {"label": "Connection",  "color": "#3d9eff", "bg": "rgba(61,158,255,.1)"},
    "creative":    {"label": "Creative",    "color": "#ff7eb3", "bg": "rgba(255,126,179,.1)"},
    "mindfulness": {"label": "Mindfulness", "color": "#8875ff", "bg": "rgba(136,117,255,.1)"},
    "self-care":   {"label": "Self-care",   "color": "#f5c842", "bg": "rgba(245,200,66,.1)"},
    "cognitive":   {"label": "Mind",        "color": "#a78bfa", "bg": "rgba(167,139,250,.1)"},
}

def get_activities(status, energy=5, isolation=5, anxiety=5, n=3):
    """
    Return n activity suggestions tailored to the user's current state.
    Priorities based on scores:
    - High anxiety  → mindfulness first
    - High isolation → social first
    - Low energy    → self-care first, no strenuous movement
    - Distress      → grounding and social always included
    """
    pool = ACTIVITIES.get(status, ACTIVITIES["watch"])[:]

    if status == "distress":
        # Always include grounding + talk to someone
        priority   = [a for a in pool if a["category"] in ("mindfulness", "social")]
        rest       = [a for a in pool if a not in priority]
        ordered    = priority + rest
    elif anxiety >= 7:
        priority   = [a for a in pool if a["category"] == "mindfulness"]
        rest       = [a for a in pool if a not in priority]
        ordered    = priority + rest
    elif isolation >= 7:
        priority   = [a for a in pool if a["category"] == "social"]
        rest       = [a for a in pool if a not in priority]
        ordered    = priority + rest
    elif energy <= 3:
        # Avoid strenuous movement, prioritise gentle self-care
        priority   = [a for a in pool if a["category"] in ("self-care", "mindfulness")]
        rest       = [a for a in pool if a not in priority]
        ordered    = priority + rest
    else:
        ordered = pool

    return ordered[:n]