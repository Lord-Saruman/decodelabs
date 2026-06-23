# PRD: Rule-Based AI Chatbot
**DecodeLabs Industrial Training — AI Track | Project 1**
**Batch:** 2026 | **Status:** Active | **Priority:** P0 (Gate to unlock all subsequent projects)

---

## 1. Overview

### 1.1 Summary

Build a command-line Rule-Based AI Chatbot in Python that simulates intelligent conversation through deterministic logic — not probabilistic inference. This is the foundational artifact of the DecodeLabs AI training track. Completing it unlocks all future projects.

### 1.2 The Core Philosophy

The document frames AI through two paradigms:

| System | Type | Mechanism | Analogy |
|--------|------|-----------|---------|
| System 1 | Probabilistic | Weighted inputs → Sum → Threshold → Output | The Artist |
| System 2 | Deterministic | Input → Logic → Output. No mystery. | The Engineer |

You are building System 2. The insight from the brief: *"Before you can manage the chaos of a probability engine, you must master the precision of a logic engine."*

This isn't just a beginner project — it's the skeleton that holds any LLM guardrail system together. NVIDIA NeMo, Llama Guard, and every safety filter in production AI is a hardened, industrial version of exactly what you're building here.

---

## 2. Problem Statement

LLMs without deterministic control layers are hallucination engines. Modern AI applications require a **white box layer** that sits between user input and probabilistic output — filtering, redacting, and routing with zero ambiguity. This project is the minimal, ground-zero implementation of that control layer.

**Why rule-based matters in production:**

- **Traceability:** Every decision has a traceable path. Input → Logic → Output. Auditable by design.
- **Safety:** Zero hallucination risk. Hard-coded responses cannot drift, fabricate, or confabulate.
- **Compliance:** Finance and Healthcare systems legally require explainable, deterministic decision logic.

---

## 3. Goals

### 3.1 Primary Goals

- Build a chatbot that responds to predefined user intents using a dictionary-based lookup engine.
- Implement the full IPO (Input → Process → Output) pipeline as specified by the brief.
- Handle all edge cases: unknown inputs, case variations, extraneous whitespace, exit signals.

### 3.2 Non-Goals

- No ML, no embeddings, no API calls — those are Project 2+.
- No GUI or web interface — CLI only for this project.
- No persistent memory or session state between runs.

---

## 4. Architecture

The chatbot follows the IPO model as defined in the brief.

```
┌─────────────────────────────────────────────────────┐
│                   MAIN LOOP (while True)             │
│                                                       │
│  ┌─────────┐    ┌──────────┐    ┌─────────────────┐ │
│  │  INPUT  │───▶│ PROCESS  │───▶│     OUTPUT      │ │
│  │         │    │          │    │                  │ │
│  │ Capture │    │ Sanitize │    │ Dict Lookup O(1) │ │
│  │ raw str │    │ Normalize│    │ + Fallback       │ │
│  └─────────┘    │ Match    │    └─────────────────┘ │
│                 └──────────┘                         │
│                      │                               │
│              [exit?] ──── break ──▶ terminate        │
└─────────────────────────────────────────────────────┘
```

### 4.1 Why Dictionary over IF-ELIF Chain

The brief explicitly calls out the IF-ELIF ladder as an **anti-pattern**:

| Approach | Lookup Complexity | Maintainability | Status |
|----------|------------------|-----------------|--------|
| IF-ELIF chain | O(n) — linear scan | High technical debt, cascading failures | UNSTABLE |
| Dictionary `.get()` | O(1) — constant time | Flat, extensible, atomic | PRODUCTION-GRADE |

At 5 intents the difference is negligible. At 500 intents, the IF-ELIF chain degrades linearly while the dictionary holds constant. You are building for scale from day one.

---

## 5. Functional Requirements

### 5.1 Core Requirements (mandatory for badge)

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-01 | Continuous `while True` input loop | P0 |
| FR-02 | Input sanitization: `.lower().strip()` | P0 |
| FR-03 | Dictionary knowledge base with minimum 5 intents | P0 |
| FR-04 | O(1) lookup via `.get()` method | P0 |
| FR-05 | Default fallback response for unrecognized input | P0 |
| FR-06 | Clean exit on `'exit'` command (break the loop) | P0 |

### 5.2 Extended Requirements (portfolio quality)

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-07 | Multiple trigger keywords mapping to the same response | P1 |
| FR-08 | Greeting variants: `hi`, `hello`, `hey`, `sup` all handled | P1 |
| FR-09 | Printed session header and exit confirmation message | P1 |
| FR-10 | Minimum 10 distinct intents in knowledge base | P2 |
| FR-11 | Nested intent handling (e.g., follow-up on context) | P2 |

---

## 6. Technical Specification

### 6.1 Phase 1 — Input & Sanitization

```python
raw_input = input('You: ')
clean_input = raw_input.lower().strip()
```

All three of `"HELLO"`, `"Hello"`, `" hello "` must resolve to `"hello"` after sanitization. This is the normalization layer.

### 6.2 Phase 2 — Knowledge Base (Dictionary)

The knowledge base must be a Python dictionary with a minimum of 5 key-value pairs where:
- **Key** = normalized user intent string
- **Value** = bot response string

```python
knowledge_base = {
    'hello':        'Hey! I\'m BotName. How can I help you today?',
    'hi':           'Hey! I\'m BotName. How can I help you today?',
    'hey':          'Hey! I\'m BotName. How can I help you today?',
    'bye':          'Goodbye! Come back anytime.',
    'help':         'I can answer questions about X, Y, and Z. Try asking me!',
    'who are you':  'I\'m a rule-based AI built on pure logic. No black boxes here.',
    'how are you':  'Running at 100% deterministic efficiency.',
    'what can you do': 'I respond to greetings, answer questions, and tell you the time.',
    'time':         f'The current time is {get_current_time()}.',  # implement helper
    'joke':         'Why do programmers prefer dark mode? Because light attracts bugs.',
}
```

### 6.3 Phase 3 — Process: The `.get()` Lookup

```python
response = knowledge_base.get(clean_input, "I don't understand that yet. Try 'help'.")
```

This single line handles both the lookup and the fallback in one atomic O(1) operation. This is the pattern the brief calls "The Professional Approach."

### 6.4 Phase 4 — The Main Loop

```python
def main():
    print("=" * 40)
    print("  RuleBot v1.0 | DecodeLabs AI Track")
    print("  Type 'exit' to terminate session.")
    print("=" * 40)

    while True:
        raw_input_text = input("\nYou: ")
        clean_input_text = raw_input_text.lower().strip()

        if clean_input_text == 'exit':
            print("Bot: Session terminated. Goodbye.")
            break

        response = knowledge_base.get(clean_input_text, "I don't understand that yet. Try 'help'.")
        print(f"Bot: {response}")
```

### 6.5 Exit Strategy

The exit command must:
1. Match exactly on `'exit'` (post-sanitization).
2. Print a farewell message before terminating.
3. Use `break` to cleanly exit the `while True` loop — not `sys.exit()`.

---

## 7. Full Implementation Blueprint

```python
# chatbot.py
# Project 1: Rule-Based AI Chatbot
# DecodeLabs Industrial Training | Batch 2026

from datetime import datetime


def get_current_time() -> str:
    return datetime.now().strftime("%H:%M:%S")


KNOWLEDGE_BASE: dict[str, str] = {
    # Greetings
    'hello':            'Hey there! Ready to demonstrate deterministic intelligence.',
    'hi':               'Hey there! Ready to demonstrate deterministic intelligence.',
    'hey':              'Hey there! Ready to demonstrate deterministic intelligence.',
    'sup':              'Not much — just processing rules at O(1) speed.',

    # Identity
    'who are you':      'I\'m RuleBot — a white-box AI. Every response I give is 100% traceable.',
    'what are you':     'A rule-based chatbot. No weights, no gradients, no hallucinations.',

    # State
    'how are you':      'Operating at 100% deterministic efficiency. Zero hallucination risk.',
    'are you alive':    'Define alive. I process inputs and produce outputs. You decide.',

    # Capabilities
    'help':             'Try: hello, how are you, who are you, joke, time, or bye.',
    'what can you do':  'Greet you, answer questions, tell the time, crack a bad joke.',

    # Utility
    'time':             f'Current time: {get_current_time()}',
    'date':             f'Today is: {datetime.now().strftime("%A, %d %B %Y")}',

    # Entertainment
    'joke':             'Why do Python developers wear glasses? Because they can\'t C#.',

    # Exit variants
    'bye':              'Goodbye. Session logged.',
    'goodbye':          'Goodbye. Session logged.',
    'quit':             'Type "exit" to terminate the session properly.',
}

FALLBACK = "Unrecognized input. Type 'help' to see what I understand."


def sanitize(raw: str) -> str:
    """Normalize raw user input: lowercase and strip whitespace."""
    return raw.lower().strip()


def get_response(user_input: str) -> str:
    """O(1) dictionary lookup with fallback."""
    return KNOWLEDGE_BASE.get(user_input, FALLBACK)


def run():
    print("\n" + "=" * 44)
    print("  RuleBot v1.0  |  DecodeLabs AI Track")
    print("  Batch 2026    |  Type 'exit' to quit")
    print("=" * 44 + "\n")

    while True:
        raw = input("You: ")
        clean = sanitize(raw)

        if clean == 'exit':
            print("Bot: Session terminated. Logic engine offline.\n")
            break

        print(f"Bot: {get_response(clean)}\n")


if __name__ == '__main__':
    run()
```

---

## 8. File Structure

```
project_1/
├── chatbot.py          # Main application (single file is fine)
└── README.md           # Brief description + how to run
```

No dependencies. No `requirements.txt` needed. Pure Python standard library.

---

## 9. Acceptance Criteria

The project passes verification if all of the following hold:

| # | Test Case | Expected Behavior |
|---|-----------|-------------------|
| 1 | Input: `hello` | Greeting response returned |
| 2 | Input: `HELLO` | Same greeting response (case-insensitive) |
| 3 | Input: `  Hello  ` | Same greeting response (whitespace stripped) |
| 4 | Input: `xyz123nonsense` | Fallback response returned |
| 5 | Input: `exit` | Loop breaks, farewell message printed |
| 6 | Input: `help` | List of supported commands returned |
| 7 | Knowledge base size | ≥ 5 distinct intent keys |
| 8 | Lookup mechanism | Dictionary `.get()` — no IF-ELIF chain |
| 9 | Loop mechanism | `while True` with `break` on exit |
| 10 | Code runs cleanly | `python chatbot.py` with no errors |

---

## 10. The Conceptual Bridge (Why This Matters Beyond Project 1)

The brief explicitly draws a line from this project to what comes next:

```
Project 1: Discrete Mapping (Exact Match)
  KEY ──[hardcoded link]──▶ VALUE
  Structure: Rigid. Lookup: Exact.

Project 2: Continuous Mapping (Semantic Match)
  KEY ──[semantic embedding]──▶ [0.2, 0.9, 0.4] ──▶ MEANING
  Structure: Flexible. Lookup: Approximate.
```

What you build here — the key→value lookup pattern — is architecturally identical to a vector database at the conceptual level. In Project 2, the "key" stops being a string and becomes a high-dimensional vector. The lookup stops being `==` and becomes cosine similarity. But the IPO skeleton stays exactly the same.

Build this one clean. It's the foundation everything else sits on.

---

## 11. Stretch Goals (Portfolio Differentiation)

These are not required for the badge but will make your submission stand out:

**Level 1 — Vocabulary Depth**
- Expand the knowledge base to 20+ intents covering greetings, questions, jokes, time, date, and a custom domain (e.g., programming facts, Islamabad weather queries).

**Level 2 — Personality Layer**
- Give the bot a name and a consistent voice. All responses should feel like one character, not a random FAQ page.

**Level 3 — Nested Conditions**
- Add a simple state variable (`last_topic`) that allows follow-up questions. E.g., user says `"tell me more"` and the bot responds contextually based on the last topic.

**Level 4 — Hybrid Architecture Preview**
- Add a stub: if the dictionary lookup returns the fallback, print a secondary message: `"[System: In a hybrid architecture, this query would now be routed to an LLM.]"` — foreshadowing the exact architecture shown in the brief's Hybrid Architecture diagram.

---

## 12. Submission Checklist

- [ ] `chatbot.py` runs with `python chatbot.py`
- [ ] Minimum 5 intents in dictionary knowledge base
- [ ] Input sanitization (lowercase + strip) implemented
- [ ] `.get()` method used for lookup (no IF-ELIF ladder)
- [ ] `while True` loop with clean `break` on `'exit'`
- [ ] Default fallback response for unknown inputs
- [ ] `README.md` with project description and run instructions
- [ ] Submitted to DecodeLabs for quality verification
