# 🤖 RuleBot v1.0

### A Deterministic AI Chatbot — Zero Hallucination. Zero Ambiguity. Pure Logic.

> **DecodeLabs Industrial Training** · AI Track · Batch 2026 · Project 1

---

## 🧠 The Concept

Every LLM in production today — ChatGPT, Gemini, Claude — sits behind a **deterministic control layer** that filters, redacts, and routes queries before they ever touch a neural network. NVIDIA NeMo, Llama Guard, and every AI safety filter is a hardened, industrial-grade version of exactly what this project builds.

RuleBot is that control layer in its purest form: a **white-box AI** where every single decision has a traceable path. No weights. No gradients. No black boxes.

```
Input → Logic → Output
```

That's it. And that's exactly the point.

---

## ⚡ Quick Start

```bash
python chatbot.py
```

> **Requirements:** Python 3.9+ · Standard library only — zero dependencies.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────┐
│                 MAIN LOOP (while True)                │
│                                                       │
│  ┌─────────┐    ┌──────────┐    ┌─────────────────┐  │
│  │  INPUT   │───▶│ PROCESS  │───▶│     OUTPUT      │  │
│  │         │    │          │    │                  │  │
│  │ Capture  │    │ Sanitize │    │ Dict Lookup O(1) │  │
│  │ raw str  │    │ Normalize│    │ + Fallback       │  │
│  └─────────┘    │ Match    │    │ + Follow-up      │  │
│                 └──────────┘    │ + Hybrid stub     │  │
│                      │          └─────────────────┘  │
│              [exit?] ──── break ──▶ terminate         │
└──────────────────────────────────────────────────────┘
```

The IPO (Input → Process → Output) pipeline. This exact skeleton is architecturally identical to every AI system that exists — from chatbots to recommendation engines to computer vision. Project 1 is where that pattern is burned into muscle memory.

---

## 🎯 Why Dictionary Over IF-ELIF

This isn't academic. It's an engineering decision with real consequences at scale:

| Approach | Lookup | Maintainability | At 500 intents |
|----------|--------|----------------|----------------|
| IF-ELIF chain | O(n) linear scan | Cascading failures | **Degrades linearly** |
| Dictionary `.get()` | **O(1) constant** | Flat, atomic, extensible | **Holds constant** |

RuleBot uses `.get()` with a default fallback — one line handles both the lookup and the error case in a single atomic operation.

---

## 💬 What RuleBot Understands

| Category | Triggers | Count |
|----------|----------|-------|
| 🤝 Greetings | `hello` · `hi` · `hey` · `sup` · `yo` | 5 |
| 👋 Farewells | `bye` · `goodbye` · `see you` | 3 |
| 🪪 Identity | `who are you` · `what are you` · `what is your name` | 3 |
| 💭 State | `how are you` · `are you alive` · `are you real` | 3 |
| 📋 Help | `help` · `what can you do` · `commands` | 3 |
| 🕐 Utility | `time` · `date` | 2 |
| 😂 Entertainment | `joke` · `fun fact` · `tell me something` | 3 |
| 💻 Programming | `python` · `algorithm` · `binary` · `recursion` · `oop` · `data structure` · `big o` | 7 |
| 🔄 Follow-up | `tell me more` · `more` · `continue` · `go on` · `elaborate` | 5 |

**30+ recognized inputs across 20+ distinct intents.**

---

## 🚀 Features Beyond the Spec

This isn't a minimum viable chatbot. It's built to portfolio standard:

### ✅ Core (P0 — Required)
- `while True` loop with clean `break` on exit
- Input sanitization: `.lower().strip()` — case and whitespace normalized
- Dictionary knowledge base with O(1) `.get()` lookup
- Default fallback for unrecognized input

### ✅ Extended (P1/P2)
- Multi-trigger keywords → shared responses (`hi`/`hello`/`hey` → same greeting)
- Session header with version and instructions
- 20+ distinct intent keys (4× the minimum)

### 🔥 Stretch Goals — All 4 Implemented
| Level | Feature | What It Does |
|-------|---------|-------------|
| **L1** | Vocabulary Depth | 20+ intents with a full programming/CS domain |
| **L2** | Personality Layer | Consistent witty engineer voice — not a random FAQ page |
| **L3** | Nested Conditions | `last_topic` tracker enables contextual follow-ups ("tell me more") |
| **L4** | Hybrid Architecture | Fallback triggers `[System: ...]` LLM routing stub — foreshadowing production AI |

---

## 🖥️ Sample Session

```
==================================================
  RuleBot v1.0  |  DecodeLabs AI Track
  Batch 2026     |  Type 'exit' to quit
==================================================

You: hello
RuleBot: Hey there! I'm RuleBot — deterministic intelligence at your service.

You: tell me more
RuleBot: Fun fact: I handle 5 greeting variants and I never get tired of any of them.

You: recursion
RuleBot: To understand recursion, you must first understand recursion. (Base case: you just did.)

You: big o
RuleBot: Big O measures worst-case growth. O(1) is instant. O(n) is linear. O(n²) means refactor immediately.

You: asdfghjkl
RuleBot: Unrecognized input. Type 'help' to see what I understand.
[System: In a hybrid architecture, this query would now be routed to an LLM.]

You: exit

RuleBot: Session terminated. Logic engine offline.
```

---

## 🔗 Where This Goes Next

This project is the **skeleton** that holds everything together:

```
Project 1: "hello" ──[exact key match]──▶ "Hi there!"
Project 2: [5.1, 3.5, 1.4, 0.2] ──[Euclidean distance]──▶ "Iris Setosa"
Project 3: ["Python", "ML"] ──[TF-IDF + Cosine]──▶ "ML Engineer (94%)"
```

The IPO pipeline stays identical. What changes is the input representation, the distance metric, and the output interpretation. Build this one clean — everything else sits on top of it.

---

<p align="center">
  <strong>Built with nothing but Python and pure logic.</strong><br>
  <em>DecodeLabs AI Track · Batch 2026</em>
</p>
