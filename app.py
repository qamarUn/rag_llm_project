"""
Feelings Wheel Coach — an agentic Streamlit app built on the Feelings Wheel.

Agents (all powered by Groq's free-tier LLMs):
  1. Safety Agent      – local crisis screening that runs BEFORE any LLM call.
  2. Navigator Agent   – maps free-text into Core > Secondary > Tertiary wheel emotions.
  3. Coach Agent       – builds a 5-step change plan (Name > Understand > Regulate > Reframe > Act).
  4. Companion Agent   – tool-calling chat agent (wheel lookup, regulation techniques,
                         mood history, micro-goal saving).
  5. Reflection Agent  – finds patterns across your saved check-ins.

Everything is stored locally in SQLite. No paid services are required.
Not a medical device and not a replacement for professional care.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from groq import Groq

# ──────────────────────────────────────────────────────────────────────────────
# 1. THE FEELINGS WHEEL  (Core > Secondary > Tertiary)
# ──────────────────────────────────────────────────────────────────────────────
WHEEL: dict[str, dict[str, list[str]]] = {
    "Happy": {
        "Playful": ["Aroused", "Cheeky"],
        "Content": ["Free", "Joyful"],
        "Interested": ["Curious", "Inquisitive"],
        "Proud": ["Successful", "Confident"],
        "Accepted": ["Respected", "Valued"],
        "Powerful": ["Courageous", "Creative"],
        "Peaceful": ["Loving", "Thankful"],
        "Trusting": ["Sensitive", "Intimate"],
        "Optimistic": ["Hopeful", "Inspired"],
    },
    "Surprised": {
        "Startled": ["Shocked", "Dismayed"],
        "Confused": ["Disillusioned", "Perplexed"],
        "Amazed": ["Astonished", "Awe"],
        "Excited": ["Eager", "Energetic"],
    },
    "Bad": {
        "Tired": ["Unfocused", "Sleepy"],
        "Stressed": ["Out of control", "Overwhelmed"],
        "Busy": ["Rushed", "Pressured"],
        "Bored": ["Apathetic", "Indifferent"],
    },
    "Fearful": {
        "Scared": ["Helpless", "Frightened"],
        "Anxious": ["Overwhelmed", "Worried"],
        "Insecure": ["Inadequate", "Inferior"],
        "Weak": ["Worthless", "Insignificant"],
        "Rejected": ["Excluded", "Persecuted"],
        "Threatened": ["Nervous", "Exposed"],
    },
    "Angry": {
        "Let down": ["Betrayed", "Resentful"],
        "Humiliated": ["Disrespected", "Ridiculed"],
        "Bitter": ["Indignant", "Violated"],
        "Mad": ["Furious", "Jealous"],
        "Aggressive": ["Provoked", "Hostile"],
        "Frustrated": ["Infuriated", "Annoyed"],
        "Distant": ["Withdrawn", "Numb"],
        "Critical": ["Sceptical", "Dismissive"],
    },
    "Disgusted": {
        "Disapproving": ["Judgemental", "Embarrassed"],
        "Disappointed": ["Appalled", "Revolted"],
        "Awful": ["Nauseated", "Detestable"],
        "Repelled": ["Horrified", "Hesitant"],
    },
    "Sad": {
        "Lonely": ["Isolated", "Abandoned"],
        "Vulnerable": ["Victimized", "Fragile"],
        "Despair": ["Grief", "Powerless"],
        "Guilty": ["Ashamed", "Remorseful"],
        "Depressed": ["Empty", "Inferior"],
        "Hurt": ["Disappointed", "Embarrassed"],
    },
}

CORE_COLORS = {
    "Happy": "#F6D55C", "Surprised": "#B39DDB", "Bad": "#81C995",
    "Fearful": "#F4A261", "Angry": "#E76F6F", "Disgusted": "#9E9E9E", "Sad": "#6FA8DC",
}

# What each core family is usually "asking for" (used by tools + prompts)
NEEDS = {
    "Happy": "Savor it, understand what created it, and repeat the conditions that support it.",
    "Surprised": "Orientation: time to absorb what happened and decide what it means for you.",
    "Bad": "Capacity: rest, prioritisation, boundaries, or meaning — your system is depleted or under-stimulated.",
    "Fearful": "Safety and certainty: information, preparation, support, or a smaller next step.",
    "Angry": "Respect and boundaries: something important was violated, blocked or ignored.",
    "Disgusted": "Values alignment: distance from something that conflicts with your standards.",
    "Sad": "Connection and comfort: acknowledgement of loss, support, self-compassion, gentle activity.",
}

ALL_PATHS = [(c, s, t) for c, secs in WHEEL.items() for s, ters in secs.items() for t in ters]
WHEEL_PROMPT = "\n".join(
    f"{c}: " + "; ".join(f"{s} ({', '.join(t)})" for s, t in secs.items())
    for c, secs in WHEEL.items()
)


def normalize_path(core, sec, ter) -> tuple[str, str, str]:
    """Snap any (possibly messy / inconsistent) LLM output onto a valid wheel path."""
    core, sec, ter = (str(x or "").strip().lower() for x in (core, sec, ter))
    best, best_score = ("Bad", "Stressed", "Overwhelmed"), 0
    for c, s, t in ALL_PATHS:
        score = (c.lower() == core) + 2 * (s.lower() == sec) + 4 * (t.lower() == ter)
        if score > best_score:
            best, best_score = (c, s, t), score
    return best


# ──────────────────────────────────────────────────────────────────────────────
# 2. REGULATION TECHNIQUE LIBRARY (local, evidence-informed: CBT / DBT / ACT)
# ──────────────────────────────────────────────────────────────────────────────
ALL_CORES = list(WHEEL)
TECHNIQUES = {
    "physiological_sigh": {
        "name": "Physiological sigh (body reset)", "minutes": 2, "body": True,
        "cores": ["Fearful", "Angry", "Bad", "Surprised"],
        "steps": ["Inhale through the nose, then a short second sip of air on top.",
                  "Exhale slowly through the mouth, longer than the inhale.",
                  "Repeat 3–5 times, then notice your shoulders and jaw soften."],
    },
    "box_breathing": {
        "name": "Box breathing 4-4-4-4", "minutes": 4, "body": True,
        "cores": ["Fearful", "Angry", "Bad"],
        "steps": ["Inhale for 4 counts.", "Hold for 4.", "Exhale for 4.", "Hold for 4. Repeat for 4 rounds."],
    },
    "grounding_54321": {
        "name": "5-4-3-2-1 grounding", "minutes": 3, "body": True,
        "cores": ["Fearful", "Surprised", "Sad", "Bad"],
        "steps": ["Name 5 things you can see.", "4 you can feel (touch).", "3 you can hear.",
                  "2 you can smell.", "1 you can taste. Then take one slow breath."],
    },
    "name_it": {
        "name": "Name it to tame it (affect labelling)", "minutes": 2, "body": False,
        "cores": ALL_CORES,
        "steps": ["Say: \"I notice I'm feeling ___\" using the most specific wheel word you can.",
                  "Rate the intensity 0–10.", "Rate it again after 60 seconds of simply watching it."],
    },
    "self_compassion": {
        "name": "Self-compassion break", "minutes": 3, "body": False,
        "cores": ["Sad", "Disgusted", "Fearful"],
        "steps": ["Say: \"This is a moment of suffering.\"",
                  "Say: \"Struggling like this is part of being human.\"",
                  "Hand on chest: \"May I be kind to myself right now.\""],
    },
    "time_out_return": {
        "name": "Time-out and return", "minutes": 20, "body": True,
        "cores": ["Angry"],
        "steps": ["Say \"I need a short break, I'll come back at ___\".", "Walk, cold water on wrists, slow exhale.",
                  "Return and start with one 'I feel… when… because…' sentence."],
    },
    "thought_record": {
        "name": "Mini thought record", "minutes": 8, "body": False,
        "cores": ["Fearful", "Angry", "Disgusted", "Sad"],
        "steps": ["Write the automatic thought.", "List evidence FOR and AGAINST it.",
                  "Write a balanced alternative you'd tell a friend.", "Re-rate your feeling 0–10."],
    },
    "behavioral_activation": {
        "name": "10-minute behavioural activation", "minutes": 10, "body": True,
        "cores": ["Sad", "Bad"],
        "steps": ["Pick one tiny activity (shower, short walk, tidy one surface, text a friend).",
                  "Set a 10-minute timer; start before you feel like it.",
                  "Afterwards rate mood 0–10 — action usually leads motivation."],
    },
    "brain_dump_triage": {
        "name": "Brain-dump and triage", "minutes": 6, "body": False,
        "cores": ["Bad", "Fearful"],
        "steps": ["Write every open loop for 3 minutes.", "Mark each: Do today / Schedule / Delegate / Drop.",
                  "Circle the ONE next action and start it."],
    },
    "reach_out": {
        "name": "Reach-out message", "minutes": 5, "body": False,
        "cores": ["Sad", "Fearful"],
        "steps": ["Pick one safe person.", "Send: \"Having a heavy day — could we talk/walk for 10 minutes?\"",
                  "If no reply in an hour, try someone else or a support line."],
    },
    "savoring": {
        "name": "Savouring + gratitude", "minutes": 5, "body": False,
        "cores": ["Happy", "Surprised"],
        "steps": ["Describe the good moment in 3 sentences.", "Note what you did that helped create it.",
                  "Share it with someone or schedule a repeat."],
    },
}


def pick_techniques(core: str, intensity: int, n: int = 2) -> list[str]:
    ids = [k for k, v in TECHNIQUES.items() if core in v["cores"]]
    # High intensity → body-based techniques first; low intensity → cognitive first
    ids.sort(key=lambda k: (not TECHNIQUES[k]["body"]) if intensity >= 7 else TECHNIQUES[k]["body"])
    return ids[:n] or ["name_it"]


# ──────────────────────────────────────────────────────────────────────────────
# 3. SAFETY AGENT (local — never depends on an LLM)
# ──────────────────────────────────────────────────────────────────────────────
CRISIS_RE = re.compile(
    r"\b(kill myself|killing myself|suicid\w*|end (my|it all)|end my life|want to die|wanna die|"
    r"don'?t want to (live|be here|exist)|better off dead|no reason to live|self[- ]?harm|"
    r"hurt myself|cut myself|overdose|take my own life|harm (someone|him|her|them))\b",
    re.IGNORECASE,
)

CRISIS_MESSAGE = """
### 💛 I'm really glad you told me — your safety matters most right now.
What you're describing sounds heavier than a coaching app should handle alone. Please reach out to a real person now:

- **Immediate danger:** call your local emergency number (**112** in the EU, **911** in the US, **999** in the UK).
- **US:** call or text **988** (Suicide & Crisis Lifeline).
- **UK & Ireland:** Samaritans **116 123**.
- **Anywhere:** find a free helpline in your country at **https://findahelpline.com**.
- If you can, tell someone close to you where you are and that you're not okay.

I've paused the coaching exercises. When you're safe and supported, I'm here to continue.
"""


def crisis_check(*texts: str) -> bool:
    return any(CRISIS_RE.search(t or "") for t in texts)


# ──────────────────────────────────────────────────────────────────────────────
# 4. LOCAL STORAGE (SQLite)
# ──────────────────────────────────────────────────────────────────────────────
DB_PATH = Path(os.getenv("FEELINGS_DB", "feelings_coach.db"))


@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS checkins (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, situation TEXT,
            core TEXT, secondary TEXT, tertiary TEXT, intensity INTEGER,
            behavior_to_change TEXT, plan_json TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS actions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, checkin_id INTEGER, ts TEXT,
            text TEXT, done INTEGER DEFAULT 0)""")


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def save_checkin(situation, core, sec, ter, intensity, behavior, plan) -> int:
    with db() as c:
        cur = c.execute(
            "INSERT INTO checkins (ts, situation, core, secondary, tertiary, intensity, behavior_to_change, plan_json)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (now(), situation, core, sec, ter, intensity, behavior, json.dumps(plan or {})),
        )
        return cur.lastrowid


def add_action(checkin_id: int | None, text: str) -> None:
    with db() as c:
        c.execute("INSERT INTO actions (checkin_id, ts, text) VALUES (?,?,?)", (checkin_id, now(), text))


def get_checkins(limit: int | None = None) -> list[dict]:
    q = "SELECT * FROM checkins ORDER BY ts DESC" + (f" LIMIT {int(limit)}" if limit else "")
    with db() as c:
        return [dict(r) for r in c.execute(q).fetchall()]


def get_actions() -> list[dict]:
    with db() as c:
        return [dict(r) for r in c.execute("SELECT * FROM actions ORDER BY done ASC, ts DESC").fetchall()]


def set_action_done(action_id: int, done: bool) -> None:
    with db() as c:
        c.execute("UPDATE actions SET done=? WHERE id=?", (int(done), action_id))


# ──────────────────────────────────────────────────────────────────────────────
# 5. LLM LAYER (Groq)
# ──────────────────────────────────────────────────────────────────────────────
# Groq retires model IDs regularly, so the sidebar loads the live list from your account.
# This fallback is only used if that request fails.
FALLBACK_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile"]
PREFERRED = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
NON_CHAT = ("whisper", "tts", "orpheus", "guard", "safeguard", "compound", "embed")


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_models(api_key: str) -> list[str]:
    """Ask Groq which chat models this key can use right now."""
    if not api_key:
        return FALLBACK_MODELS
    try:
        ids = [m.id for m in Groq(api_key=api_key).models.list().data]
        ids = [i for i in ids if not any(x in i.lower() for x in NON_CHAT)]
        ids.sort(key=lambda i: (PREFERRED.index(i) if i in PREFERRED else len(PREFERRED), i))
        return ids or FALLBACK_MODELS
    except Exception:
        return FALLBACK_MODELS


def chat_extra() -> dict:
    """Reasoning models (gpt-oss) think before answering; keep that short for speed and token budget."""
    return {"extra_body": {"reasoning_effort": "low"}} if "gpt-oss" in model_name() else {}


def get_api_key() -> str:
    key = st.session_state.get("api_key") or os.getenv("GROQ_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            key = ""
    return key.strip()


def get_client() -> Groq | None:
    key = get_api_key()
    return Groq(api_key=key) if key else None


def model_name() -> str:
    return st.session_state.get("model") or FALLBACK_MODELS[0]


def llm_json(system: str, user: str, temperature: float = 0.3, max_tokens: int = 3000) -> dict:
    client = get_client()
    resp = client.chat.completions.create(
        model=model_name(),
        messages=[{"role": "system", "content": system + "\nRespond with a single valid JSON object only."},
                  {"role": "user", "content": user}],
        temperature=temperature, max_tokens=max_tokens,
        response_format={"type": "json_object"}, **chat_extra(),
    )
    return json.loads(resp.choices[0].message.content)


# ── Navigator Agent ──────────────────────────────────────────────────────────
NAVIGATOR_SYSTEM = f"""You are the Navigator Agent: an experienced, warm psychotherapist who helps people
find precise emotion words using the Feelings Wheel. Map what the person writes to ONE best-fit path
(core > secondary > tertiary) using ONLY words from this wheel:

{WHEEL_PROMPT}

Return JSON with keys:
  "core", "secondary", "tertiary"  (exact wheel words),
  "alternatives": list of up to 2 objects with the same three keys (other plausible feelings),
  "reasoning": one or two plain sentences explaining why, speaking to the person ("you"),
  "clarifying_question": one gentle question that would help refine the feeling."""


def run_navigator(text: str) -> dict:
    data = llm_json(NAVIGATOR_SYSTEM, "Person wrote:\n" + text, temperature=0.2)
    c, s, t = normalize_path(data.get("core"), data.get("secondary"), data.get("tertiary"))
    alts = []
    for a in (data.get("alternatives") or [])[:2]:
        if isinstance(a, dict):
            alts.append(normalize_path(a.get("core"), a.get("secondary"), a.get("tertiary")))
    return {"path": (c, s, t), "alternatives": alts,
            "reasoning": data.get("reasoning", ""), "question": data.get("clarifying_question", "")}


# ── Coach Agent (5 steps to change) ──────────────────────────────────────────
COACH_SYSTEM = """You are the Coach Agent: a seasoned therapist-coach blending CBT, DBT and ACT.
You are NOT diagnosing and NOT replacing therapy. Be warm, direct, concrete and non-judgemental.
Never shame the person; treat unhelpful behaviours as understandable attempts to meet a need.
Return JSON with EXACTLY these keys:
{
 "name_it": "1-2 sentence validation using the specific emotion word",
 "body_signals": ["2-3 likely body sensations"],
 "likely_thoughts": ["2-3 automatic thoughts that may accompany this feeling"],
 "need": "the underlying need this feeling points to (one sentence)",
 "loop": {"trigger": "", "thought": "", "feeling": "", "urge": "", "behavior": "", "short_term_payoff": "", "long_term_cost": ""},
 "technique_id": "ONE id chosen from the candidate technique ids provided",
 "reframe": {"unhelpful_thought": "", "evidence_question": "", "balanced_thought": ""},
 "micro_actions": [{"action": "specific, doable action", "minutes": 5, "why": "short"}],
 "if_then": "an implementation intention: 'If [cue], then I will [new behaviour]'",
 "closing_question": "one reflective question"
}
micro_actions must contain exactly 3 items, each doable in 10 minutes or less and replacing or interrupting the
behaviour the person wants to change. Keep every string short."""


def run_coach(situation: str, path: tuple, intensity: int, behavior: str) -> dict:
    core, sec, ter = path
    cands = pick_techniques(core, intensity)
    user = (f"Situation: {situation}\nFeeling (wheel): {core} > {sec} > {ter}\nIntensity: {intensity}/10\n"
            f"Behaviour they want to change/improve: {behavior or 'not specified'}\n"
            f"Candidate technique ids: {cands}\nCore-emotion need hint: {NEEDS[core]}")
    plan = llm_json(COACH_SYSTEM, user, temperature=0.4, max_tokens=3500)
    if plan.get("technique_id") not in TECHNIQUES:
        plan["technique_id"] = cands[0]
    return plan


# ── Reflection Agent ─────────────────────────────────────────────────────────
def run_reflection(rows: list[dict]) -> str:
    compact = [f"{r['ts'][:10]} | {r['core']}>{r['secondary']}>{r['tertiary']} | {r['intensity']}/10 | "
               f"{(r['situation'] or '')[:140]} | change: {(r['behavior_to_change'] or '')[:80]}" for r in rows]
    client = get_client()
    resp = client.chat.completions.create(
        model=model_name(), temperature=0.4, max_tokens=1500, **chat_extra(),
        messages=[
            {"role": "system", "content":
                "You are the Reflection Agent, an experienced therapist-coach. From the check-ins, write: "
                "1) 2-3 patterns (triggers, times, recurring feelings), 2) one strength you notice, "
                "3) one experiment for the coming week. Be honest, kind, concrete, under 200 words. "
                "Do not diagnose."},
            {"role": "user", "content": "\n".join(compact)},
        ],
    )
    return resp.choices[0].message.content


# ── Companion Agent (tool-calling loop) ──────────────────────────────────────
COMPANION_SYSTEM = f"""You are the Companion Agent in the Feelings Wheel Coach app: an experienced therapist-coach,
warm and direct. You help people understand emotions and change unhelpful behaviours using CBT/DBT/ACT skills.
You are not a doctor and never diagnose.

The Feelings Wheel you use:
{WHEEL_PROMPT}

Rules:
- Validate first, then help. Keep replies under ~150 words. Ask at most ONE question at a time.
- Use precise wheel words and help the person move from broad to specific feelings.
- Use tools when useful: get_emotion_details (deepen a feeling), get_regulation_technique (high intensity or
  when they want coping skills), get_mood_history (when they mention patterns / progress),
  save_micro_goal (ONLY after they agree to a specific small action).
- Prefer tiny, concrete, testable actions over big resolutions.
- If the person mentions self-harm, suicide or harming others, urge them to contact emergency services or a helpline."""

TOOLS = [
    {"type": "function", "function": {
        "name": "get_emotion_details",
        "description": "Look up a feeling on the Feelings Wheel: its family, neighbouring feelings, and the need it usually signals.",
        "parameters": {"type": "object", "properties": {"emotion": {"type": "string"}}, "required": ["emotion"]}}},
    {"type": "function", "function": {
        "name": "get_regulation_technique",
        "description": "Get step-by-step regulation techniques suited to a core emotion and an intensity from 1-10.",
        "parameters": {"type": "object", "properties": {
            "core_emotion": {"type": "string", "enum": ALL_CORES},
            "intensity": {"type": "integer", "minimum": 1, "maximum": 10}}, "required": ["core_emotion", "intensity"]}}},
    {"type": "function", "function": {
        "name": "get_mood_history",
        "description": "Fetch the user's most recent saved check-ins to spot patterns.",
        "parameters": {"type": "object", "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 20}}}}},
    {"type": "function", "function": {
        "name": "save_micro_goal",
        "description": "Save a small, specific behaviour goal the user has agreed to, to their action tracker.",
        "parameters": {"type": "object", "properties": {"goal": {"type": "string"}}, "required": ["goal"]}}},
]


def tool_get_emotion_details(emotion: str) -> dict:
    e = (emotion or "").strip().lower()
    for c, s, t in ALL_PATHS:
        if e in (c.lower(), s.lower(), t.lower()):
            return {"found": True, "core": c, "secondary": s,
                    "siblings": WHEEL[c][s], "other_secondary_in_family": [x for x in WHEEL[c] if x != s],
                    "need": NEEDS[c]}
    return {"found": False, "hint": "Not on the wheel; map to the nearest core emotion."}


def tool_get_regulation_technique(core_emotion: str, intensity: int) -> dict:
    core = core_emotion if core_emotion in WHEEL else "Bad"
    out = []
    for tid in pick_techniques(core, int(intensity or 5)):
        t = TECHNIQUES[tid]
        out.append({"name": t["name"], "minutes": t["minutes"], "steps": t["steps"]})
    return {"techniques": out}


def tool_get_mood_history(limit: int = 7) -> dict:
    rows = get_checkins(int(limit or 7))
    return {"checkins": [{"date": r["ts"][:10], "feeling": f"{r['core']}>{r['secondary']}>{r['tertiary']}",
                          "intensity": r["intensity"], "situation": (r["situation"] or "")[:120]} for r in rows]}


def tool_save_micro_goal(goal: str) -> dict:
    add_action(None, goal.strip())
    return {"saved": True, "goal": goal}


def dispatch_tool(name: str, args: dict) -> dict:
    try:
        fn = {"get_emotion_details": tool_get_emotion_details,
              "get_regulation_technique": tool_get_regulation_technique,
              "get_mood_history": tool_get_mood_history,
              "save_micro_goal": tool_save_micro_goal}[name]
        return fn(**args)
    except Exception as e:  # tools must never crash the agent loop
        return {"error": str(e)}


def run_companion(history: list[dict], max_steps: int = 4) -> tuple[str, list[dict]]:
    """ReAct-style loop: model may call tools several times before answering."""
    client = get_client()
    msgs = [{"role": "system", "content": COMPANION_SYSTEM}] + history[-12:]
    trace: list[dict] = []
    for _ in range(max_steps):
        try:
            resp = client.chat.completions.create(
                model=model_name(), messages=msgs, tools=TOOLS, tool_choice="auto",
                temperature=0.5, max_tokens=1200, **chat_extra())
        except Exception:
            break  # some models occasionally emit malformed tool calls → fall back to plain answer
        m = resp.choices[0].message
        if not m.tool_calls:
            return (m.content or "").strip(), trace
        msgs.append({"role": "assistant", "content": m.content or "", "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}} for tc in m.tool_calls]})
        for tc in m.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = dispatch_tool(tc.function.name, args)
            trace.append({"tool": tc.function.name, "args": args, "result": result})
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
    final = client.chat.completions.create(model=model_name(), messages=msgs, temperature=0.5, max_tokens=1000, **chat_extra())
    return (final.choices[0].message.content or "").strip(), trace


# ──────────────────────────────────────────────────────────────────────────────
# 6. UI HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def wheel_figure() -> go.Figure:
    ids, labels, parents, colors, values = [], [], [], [], []
    for c, secs in WHEEL.items():
        ids.append(c); labels.append(c); parents.append(""); colors.append(CORE_COLORS[c]); values.append(0)
        for s, ters in secs.items():
            sid = f"{c}/{s}"
            ids.append(sid); labels.append(s); parents.append(c); colors.append(CORE_COLORS[c]); values.append(0)
            for t in ters:
                ids.append(f"{sid}/{t}"); labels.append(t); parents.append(sid)
                colors.append(CORE_COLORS[c]); values.append(1)
    fig = go.Figure(go.Sunburst(ids=ids, labels=labels, parents=parents, values=values,
                                marker=dict(colors=colors, line=dict(color="white", width=1)),
                                branchvalues="remainder", insidetextorientation="radial"))
    fig.update_layout(margin=dict(t=10, l=10, r=10, b=10), height=620)
    return fig


def show_chart(fig) -> None:
    """Render a Plotly figure; works on old and new Streamlit versions."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def llm_error(e: Exception) -> None:
    msg = str(e)
    if "model_not_found" in msg or "decommission" in msg:
        st.error("This model isn't available on your Groq account any more. Pick another one in the sidebar.")
    else:
        st.error(f"LLM error: {msg}")


def require_client() -> Groq:
    client = get_client()
    if not client:
        st.warning("Add your free Groq API key in the sidebar (get one at console.groq.com).")
        st.stop()
    return client


def render_plan(plan: dict, core: str) -> None:
    st.markdown("## 🌱 Your 5-step plan")
    with st.container(border=True):
        st.markdown("#### 1️⃣ Name it")
        st.write(plan.get("name_it", ""))
        if plan.get("body_signals"):
            st.caption("Body signals: " + " · ".join(plan["body_signals"]))
    with st.container(border=True):
        st.markdown("#### 2️⃣ Understand it")
        st.write(f"**What it's asking for:** {plan.get('need', NEEDS[core])}")
        if plan.get("likely_thoughts"):
            st.write("**Thoughts that may be riding along:** " + " · ".join(f"“{t}”" for t in plan["likely_thoughts"]))
        loop = plan.get("loop") or {}
        if loop:
            cols = st.columns(5)
            for col, key in zip(cols, ["trigger", "thought", "feeling", "urge", "behavior"]):
                col.markdown(f"**{key.title()}**")
                col.caption(str(loop.get(key, "—")))
            st.caption(f"⚡ Short-term payoff: {loop.get('short_term_payoff', '—')}  |  "
                       f"💸 Long-term cost: {loop.get('long_term_cost', '—')}")
    with st.container(border=True):
        tech = TECHNIQUES[plan["technique_id"]]
        st.markdown(f"#### 3️⃣ Regulate · {tech['name']} (~{tech['minutes']} min)")
        for i, step in enumerate(tech["steps"], 1):
            st.write(f"{i}. {step}")
    with st.container(border=True):
        st.markdown("#### 4️⃣ Reframe")
        rf = plan.get("reframe") or {}
        st.write(f"**Unhelpful thought:** {rf.get('unhelpful_thought', '—')}")
        st.write(f"**Ask yourself:** {rf.get('evidence_question', '—')}")
        st.success(f"**Balanced thought:** {rf.get('balanced_thought', '—')}")
    with st.container(border=True):
        st.markdown("#### 5️⃣ Act")
        for a in plan.get("micro_actions", []):
            st.write(f"• **{a.get('action')}** ({a.get('minutes', '?')} min) — {a.get('why', '')}")
        st.info(f"**If–Then plan:** {plan.get('if_then', '')}")
    if plan.get("closing_question"):
        st.caption(f"💭 {plan['closing_question']}")


# ──────────────────────────────────────────────────────────────────────────────
# 7. TABS
# ──────────────────────────────────────────────────────────────────────────────
def tab_checkin() -> None:
    st.subheader("Check in with yourself")
    ss = st.session_state
    ss.setdefault("sel_core", "Bad"); ss.setdefault("sel_sec", "Stressed"); ss.setdefault("sel_ter", "Overwhelmed")

    situation = st.text_area("What's going on? Describe the situation, what you felt, and what you did.",
                             key="situation", height=130,
                             placeholder="e.g. My manager criticised my report in front of the team. I went quiet, "
                                         "then snapped at my partner when I got home.")
    behavior = st.text_input("Optional — a behaviour you want to change or improve",
                             key="behavior", placeholder="e.g. snapping at people / doom-scrolling / avoiding emails")

    if st.button("🧭 Help me find the right feeling", type="secondary"):
        if crisis_check(situation, behavior):
            st.markdown(CRISIS_MESSAGE); st.stop()
        if not situation.strip():
            st.warning("Write a few words first."); st.stop()
        require_client()
        with st.spinner("Navigator Agent is reading the wheel…"):
            try:
                ss.nav = run_navigator(situation)
                ss.sel_core, ss.sel_sec, ss.sel_ter = ss.nav["path"]
            except Exception as e:
                llm_error(e)

    if ss.get("nav"):
        n = ss.nav
        st.info(f"**Navigator:** {n['reasoning']}")
        if n["alternatives"]:
            st.caption("Other possibilities: " + " | ".join(" > ".join(a) for a in n["alternatives"]))
        if n["question"]:
            st.caption(f"💬 {n['question']}")

    st.markdown("##### Fine-tune your feeling on the wheel")
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
    core = c1.selectbox("Core", list(WHEEL), key="sel_core")
    sec_opts = list(WHEEL[core])
    if ss.sel_sec not in sec_opts:
        ss.sel_sec = sec_opts[0]
    sec = c2.selectbox("Secondary", sec_opts, key="sel_sec")
    ter_opts = WHEEL[core][sec]
    if ss.sel_ter not in ter_opts:
        ss.sel_ter = ter_opts[0]
    ter = c3.selectbox("Specific", ter_opts, key="sel_ter")
    intensity = c4.slider("Intensity", 1, 10, 5, key="sel_int")

    if st.button("🌱 Build my 5-step plan", type="primary"):
        if crisis_check(situation, behavior):
            st.markdown(CRISIS_MESSAGE); st.stop()
        if not situation.strip():
            st.warning("Describe the situation so the plan can be specific."); st.stop()
        require_client()
        with st.spinner("Coach Agent is building your plan…"):
            try:
                ss.plan = run_coach(situation, (core, sec, ter), intensity, behavior)
                ss.plan_ctx = dict(situation=situation, core=core, sec=sec, ter=ter,
                                   intensity=intensity, behavior=behavior)
            except Exception as e:
                llm_error(e)

    if ss.get("plan"):
        ctx = ss.plan_ctx
        render_plan(ss.plan, ctx["core"])
        opts = [a.get("action", "") for a in ss.plan.get("micro_actions", []) if a.get("action")]
        chosen = st.multiselect("Pick the micro-actions you'll commit to", opts, default=opts[:1])
        if st.button("💾 Save check-in & commit"):
            cid = save_checkin(ctx["situation"], ctx["core"], ctx["sec"], ctx["ter"],
                               ctx["intensity"], ctx["behavior"], ss.plan)
            for a in chosen:
                add_action(cid, a)
            st.success("Saved. Track your actions in the Progress tab. 🌿")


def tab_companion() -> None:
    st.subheader("Talk it through")
    st.caption("An agent that can look up the wheel, suggest regulation skills, read your mood history, "
               "and save goals — you can see every tool call.")
    ss = st.session_state
    ss.setdefault("chat", [])
    for m in ss.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("trace"):
                with st.expander("🔧 Agent tool calls"):
                    for t in m["trace"]:
                        st.code(f"{t['tool']}({json.dumps(t['args'])})\n→ {json.dumps(t['result'])[:600]}", language="text")

    prompt = st.chat_input("What's on your mind?")
    if not prompt:
        return
    ss.chat.append({"role": "user", "content": prompt})
    if crisis_check(prompt):
        ss.chat.append({"role": "assistant", "content": CRISIS_MESSAGE})
        st.rerun()
    require_client()
    with st.spinner("Thinking…"):
        try:
            hist = [{"role": m["role"], "content": m["content"]} for m in ss.chat if m["content"] != CRISIS_MESSAGE]
            reply, trace = run_companion(hist)
            ss.chat.append({"role": "assistant", "content": reply, "trace": trace})
        except Exception as e:
            ss.chat.pop()
            llm_error(e)
            return
    st.rerun()


def streak(dates: list[str]) -> int:
    days = {dt.date.fromisoformat(d) for d in dates}
    cur, n = dt.date.today(), 0
    if cur not in days:
        cur -= dt.timedelta(days=1)
    while cur in days:
        n += 1; cur -= dt.timedelta(days=1)
    return n


def tab_progress() -> None:
    st.subheader("Your progress")
    rows = get_checkins()
    if not rows:
        st.info("No check-ins yet. Complete one in the Check-in tab and it will appear here.")
    else:
        df = pd.DataFrame(rows)
        df["ts"] = pd.to_datetime(df["ts"])
        a, b, c = st.columns(3)
        a.metric("Check-ins", len(df))
        b.metric("Day streak", streak([t.date().isoformat() for t in df["ts"]]))
        c.metric("Avg intensity", f"{df['intensity'].mean():.1f}")
        show_chart(px.scatter(df, x="ts", y="intensity", color="core", color_discrete_map=CORE_COLORS,
                                   hover_data=["secondary", "tertiary"], title="Emotion intensity over time"))
        counts = df["tertiary"].value_counts().head(8).reset_index()
        counts.columns = ["feeling", "count"]
        show_chart(px.bar(counts, x="feeling", y="count", title="Your most frequent specific feelings"))
        if st.button("🔍 Run Reflection Agent on my last 14 check-ins"):
            require_client()
            with st.spinner("Looking for patterns…"):
                try:
                    st.markdown(run_reflection(rows[:14]))
                except Exception as e:
                    llm_error(e)

    st.markdown("### ✅ Micro-action tracker")
    actions = get_actions()
    if not actions:
        st.caption("Committed actions will show up here.")
    for a in actions:
        done = st.checkbox(f"{a['text']}  ·  _{a['ts'][:10]}_", value=bool(a["done"]), key=f"act_{a['id']}")
        if done != bool(a["done"]):
            set_action_done(a["id"], done)
            st.rerun()


def tab_wheel() -> None:
    st.subheader("The Feelings Wheel")
    st.caption("Hover to explore. Start from the centre (broad) and move outward (specific).")
    show_chart(wheel_figure())
    with st.expander("What each family usually needs"):
        for c, n in NEEDS.items():
            st.markdown(f"**{c}** — {n}")


# ──────────────────────────────────────────────────────────────────────────────
# 8. MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    st.set_page_config(page_title="Feelings Wheel Coach", page_icon="🎡", layout="wide")
    init_db()

    with st.sidebar:
        st.title("🎡 Feelings Wheel Coach")
        st.text_input("Groq API key (free)", type="password", key="api_key",
                      help="Create one free at console.groq.com. Or set GROQ_API_KEY / Streamlit secrets.")
        models = fetch_models(get_api_key())
        if st.session_state.get("model") not in models:
            st.session_state["model"] = models[0]
        st.selectbox("Model", models, key="model",
                     help="Loaded live from your Groq account. Larger models are smarter; smaller ones are "
                          "faster and have higher free-tier limits.")
        st.markdown("---")
        with st.expander("🆘 Need help right now?"):
            st.markdown("Emergency: **112** (EU) · **911** (US) · **999** (UK)  \n"
                        "US **988** · UK/IE Samaritans **116 123**  \n"
                        "Worldwide: https://findahelpline.com")
        st.caption("This app offers self-reflection and coaching skills. It is not therapy, diagnosis or "
                   "medical advice. Data stays on your machine (SQLite); only the text you submit is sent to Groq.")

    st.title("Understand your feelings. Change your behaviour.")
    t1, t2, t3, t4 = st.tabs(["🧭 Check-in", "💬 Companion", "📈 Progress", "🎡 Wheel"])
    with t1:
        tab_checkin()
    with t2:
        tab_companion()
    with t3:
        tab_progress()
    with t4:
        tab_wheel()


if __name__ == "__main__":
    main()
