# 🎡 Feelings Wheel Coach — an agentic app for emotional awareness & behaviour change

A Streamlit app that turns the **Feelings Wheel** (7 core emotions → secondary → specific feelings) into a
multi-agent coaching workflow. It helps you name what you feel, understand the pattern behind a behaviour,
regulate in the moment, and commit to small changes you can track.

**100% free stack:** Python · Streamlit · [Groq](https://console.groq.com) free tier (Llama models) · SQLite · Plotly.

> ⚠️ This is a self-reflection and skills-coaching tool. It is **not** therapy, diagnosis, or medical advice.
> If you are in crisis, contact local emergency services or a helpline (https://findahelpline.com).

---

## ✨ What it does

| Tab | What happens |
|---|---|
| 🧭 **Check-in** | Describe a situation → **Navigator Agent** maps it to a wheel path (e.g. *Angry › Humiliated › Disrespected*). Fine-tune it with the wheel selectors, set intensity, optionally name a behaviour to change → **Coach Agent** builds a **5-step plan**. |
| 💬 **Companion** | A **tool-calling chat agent** that can look up wheel emotions, pick regulation techniques, read your mood history and save micro-goals. Every tool call is visible. |
| 📈 **Progress** | Intensity over time, most frequent feelings, day streak, **Reflection Agent** pattern analysis, and a micro-action tracker. |
| 🎡 **Wheel** | Interactive sunburst of the full wheel, plus what each emotion family usually needs. |

### The 5 steps to change
1. **Name it** – precise emotion word + validation (affect labelling).
2. **Understand it** – the need behind the feeling and the loop: trigger → thought → feeling → urge → behaviour → payoff/cost.
3. **Regulate** – a vetted technique from a local library (physiological sigh, box breathing, 5-4-3-2-1, self-compassion break, time-out & return, behavioural activation, thought record, …). Steps come from the library, not from the LLM, so they stay accurate.
4. **Reframe** – unhelpful thought → evidence question → balanced thought.
5. **Act** – three ≤10-minute micro-actions and an *If–Then* implementation intention. Commit and tick them off in Progress.

---

## 🧠 Architecture

```
                 ┌────────────────────────────┐
 user text ───►  │ Safety Agent (local regex) │──► crisis? → show helplines, STOP
                 └─────────────┬──────────────┘
                               ▼
        ┌──────────────┐   ┌──────────────┐   ┌────────────────────┐
        │ Navigator    │──►│ Coach        │──►│ SQLite (check-ins, │
        │ (wheel map)  │   │ (5-step plan)│   │ actions)           │
        └──────────────┘   └──────────────┘   └─────────┬──────────┘
                                                        │
        ┌───────────────────────────────┐   ┌───────────▼──────────┐
        │ Companion (ReAct tool loop)   │◄─►│ Tools: wheel lookup, │
        │ up to 4 tool rounds / reply   │   │ techniques, history, │
        └───────────────────────────────┘   │ save_micro_goal      │
                                            └──────────────────────┘
        Reflection Agent ── reads history ──► weekly patterns + experiment
```

Design choices worth knowing:
- **Safety first, no LLM dependency.** Crisis language is screened locally *before* any model call, in every tab.
- **Validated outputs.** Navigator output is snapped onto a valid wheel path; technique IDs are validated against the local library; tools never raise into the agent loop.
- **Graceful fallback.** If the model emits a malformed tool call, the Companion falls back to a plain answer.
- **Privacy.** History lives in a local SQLite file. Only the text you submit is sent to Groq.

---

## 🚀 Quick start

```bash
# 1. (optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. install
pip install -r requirements.txt

# 3. get a FREE Groq API key: https://console.groq.com/keys
export GROQ_API_KEY="gsk_..."    # Windows PowerShell: $env:GROQ_API_KEY="gsk_..."

# 4. run
streamlit run app.py
```

You can also paste the key into the sidebar, or put it in `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "gsk_..."
```

### Configuration

| Setting | How | Default |
|---|---|---|
| API key | sidebar · `GROQ_API_KEY` env var · Streamlit secrets | – |
| Model | sidebar — the list is loaded live from your Groq account | first available of `gpt-oss-120b`, `llama-3.3-70b-versatile`, … |
| Database file | `FEELINGS_DB` env var | `feelings_coach.db` in the working directory |

The model dropdown is fetched live from Groq, so retired IDs disappear automatically. `FALLBACK_MODELS` in `app.py` is only used if that request fails. Reasoning models (`gpt-oss`) are run with low reasoning effort for speed.

---

## 🛠 Customising

- **Add a technique:** add an entry to `TECHNIQUES` (name, minutes, `body` flag, matching `cores`, steps). It is picked up automatically by the Coach and the Companion.
- **Change the wheel:** edit `WHEEL`; the selectors, sunburst, prompts and validation all derive from it.
- **Add an agent tool:** write a function, add its JSON schema to `TOOLS`, register it in `dispatch_tool`.
- **Local language / region:** adjust `CRISIS_RE` and `CRISIS_MESSAGE` with local keywords and helplines.

---

## 🧯 Troubleshooting

| Problem | Fix |
|---|---|
| "Add your free Groq API key" | Enter the key in the sidebar or set `GROQ_API_KEY`. |
| `429` / rate limit | Free tier limits apply; wait a minute or pick a smaller model such as `openai/gpt-oss-20b`. |
| `model_not_found` / decommissioned | Choose another model in the sidebar (the list refreshes every 30 minutes; restart the app to refresh sooner). |
| Empty or odd Companion replies | Switch to a larger model; tool calling is more reliable there. |
| Want to reset your data | Stop the app and delete `feelings_coach.db`. |

---

## 🔒 Safety & ethics notes

- Not a substitute for a licensed professional; the app says so and nudges toward human support.
- Crisis screening is keyword-based and deliberately conservative — it can miss indirect expressions, so do not rely on it as a safety system.
- Treat saved check-ins as sensitive personal data: keep the SQLite file private and don't commit it to git (add `*.db` to `.gitignore`).

## 📄 License

MIT — use, modify and share freely.
