# chatbot.py
# Project 1: Rule-Based AI Chatbot
# DecodeLabs Industrial Training | AI Track | Batch 2026
#
# Architecture: IPO (Input → Process → Output)
# Lookup: O(1) dictionary .get() — no IF-ELIF chains
# Personality: RuleBot — witty, precise, engineer voice

from datetime import datetime


# ──────────────────────────────────────────────
#  Constants
# ──────────────────────────────────────────────

BOT_NAME = "RuleBot"
VERSION = "1.0"
FALLBACK = "Unrecognized input. Type 'help' to see what I understand."


# ──────────────────────────────────────────────
#  Helper Functions
# ──────────────────────────────────────────────

def get_current_time() -> str:
    """Return the current time in HH:MM:SS format."""
    return datetime.now().strftime("%H:%M:%S")


def get_current_date() -> str:
    """Return the current date in human-readable format."""
    return datetime.now().strftime("%A, %d %B %Y")


def sanitize(raw: str) -> str:
    """Normalize raw user input: lowercase and strip whitespace.

    This is the INPUT phase of the IPO pipeline.
    'HELLO', 'Hello', '  hello  ' all resolve to 'hello'.
    """
    return raw.lower().strip()


# ──────────────────────────────────────────────
#  Knowledge Base (20+ intents)
# ──────────────────────────────────────────────
#  Key   = normalized user intent string
#  Value = bot response string
#  Multiple keys map to the same response (FR-07, FR-08)

KNOWLEDGE_BASE: dict[str, str] = {
    # ── Greetings (5 variants → same response) ──────────
    'hello':        f"Hey there! I'm {BOT_NAME} — deterministic intelligence at your service.",
    'hi':           f"Hey there! I'm {BOT_NAME} — deterministic intelligence at your service.",
    'hey':          f"Hey there! I'm {BOT_NAME} — deterministic intelligence at your service.",
    'sup':          "Not much — just processing rules at O(1) speed. What's up with you?",
    'yo':           "Yo! Logic engine online. Fire away.",

    # ── Farewells ────────────────────────────────────────
    'bye':          "Goodbye. Session logged. Come back when you need deterministic answers.",
    'goodbye':      "Goodbye. Session logged. Come back when you need deterministic answers.",
    'see you':      "See you! I'll be here — I don't sleep, I just idle.",

    # ── Identity ─────────────────────────────────────────
    'who are you':      f"I'm {BOT_NAME} — a white-box AI. Every response I give is 100% traceable.",
    'what are you':     "A rule-based chatbot. No weights, no gradients, no hallucinations. Pure logic.",
    'what is your name': f"They call me {BOT_NAME}. Version {VERSION}. Built for precision, not probability.",

    # ── State ────────────────────────────────────────────
    'how are you':  "Operating at 100% deterministic efficiency. Zero hallucination risk.",
    'are you alive': "Define 'alive.' I process inputs and produce outputs. You decide.",
    'are you real': "As real as a dictionary lookup. Which is to say — very real, and very fast.",

    # ── Capabilities ─────────────────────────────────────
    'help':         "Try: hello, who are you, how are you, joke, time, date, python, recursion, oop, or bye.",
    'what can you do': "Greet you, answer questions, tell the time, share programming facts, and crack bad jokes.",
    'commands':     "Supported: hello, hi, hey, sup, yo, bye, help, joke, time, date, python, recursion, oop, binary, algorithm, fun fact, tell me more.",

    # ── Utility ──────────────────────────────────────────
    'time':         f"Current time: {get_current_time()}. Computed in O(1), obviously.",
    'date':         f"Today is: {get_current_date()}.",

    # ── Entertainment ────────────────────────────────────
    'joke':         "Why do Python developers wear glasses? Because they can't C#.",
    'fun fact':     "A group of flamingos is called a 'flamboyance.' A group of bugs is called 'your first project.'",
    'tell me something': "Here's one: the first computer bug was an actual moth found in a Harvard Mark II relay in 1947.",

    # ── Programming / CS Domain (Stretch L1) ─────────────
    'python':       "Python was named after Monty Python, not the snake. Guido van Rossum had his priorities straight.",
    'algorithm':    "An algorithm is just a recipe. Inputs go in, steps happen, outputs come out. Sound familiar? That's IPO.",
    'binary':       "There are 10 types of people in the world: those who understand binary and those who don't.",
    'recursion':    "To understand recursion, you must first understand recursion. (Base case: you just did.)",
    'oop':          "OOP: Objects hold data + behavior. Encapsulation, Inheritance, Polymorphism, Abstraction — the four pillars.",
    'data structure': "Arrays, linked lists, stacks, queues, trees, graphs, hash maps — pick your weapon.",
    'big o':        "Big O measures worst-case growth. O(1) is instant. O(n) is linear. O(n²) means refactor immediately.",

    # ── Exit guidance ────────────────────────────────────
    'quit':         "Type 'exit' to terminate the session properly.",
    'close':        "Type 'exit' to terminate the session properly.",
}


# ──────────────────────────────────────────────
#  Topic Map & Follow-Ups (Stretch Level 3)
# ──────────────────────────────────────────────
#  Maps each knowledge base key to a topic category.
#  Enables context-aware follow-up via "tell me more".

TOPIC_MAP: dict[str, str] = {
    # Greetings
    'hello': 'greetings', 'hi': 'greetings', 'hey': 'greetings',
    'sup': 'greetings', 'yo': 'greetings',
    # Farewells
    'bye': 'farewells', 'goodbye': 'farewells', 'see you': 'farewells',
    # Identity
    'who are you': 'identity', 'what are you': 'identity', 'what is your name': 'identity',
    # State
    'how are you': 'state', 'are you alive': 'state', 'are you real': 'state',
    # Capabilities
    'help': 'capabilities', 'what can you do': 'capabilities', 'commands': 'capabilities',
    # Utility
    'time': 'utility', 'date': 'utility',
    # Entertainment
    'joke': 'entertainment', 'fun fact': 'entertainment', 'tell me something': 'entertainment',
    # Programming
    'python': 'programming', 'algorithm': 'programming', 'binary': 'programming',
    'recursion': 'programming', 'oop': 'programming', 'data structure': 'programming',
    'big o': 'programming',
}

FOLLOW_UPS: dict[str, str] = {
    'greetings':    "Fun fact: I handle 5 greeting variants and I never get tired of any of them.",
    'farewells':    "Already leaving? Type 'help' first — you might discover something interesting.",
    'identity':     f"{BOT_NAME} was built as Project 1 of the DecodeLabs AI Track. I'm the foundation everything else sits on.",
    'state':        "Deeper answer: I have no internal state beyond a dictionary and a topic tracker. Fully transparent.",
    'capabilities': "Pro tip: try 'python', 'recursion', 'big o', or 'data structure' for programming facts.",
    'utility':      "I use Python's datetime module. No API calls, no network — just your system clock.",
    'entertainment': "Here's a bonus: Why do Java developers wear glasses? Because they can't C#. Wait, I already used that one...",
    'programming':  "Want to go deeper? Try 'recursion', 'oop', 'binary', 'algorithm', 'big o', or 'data structure'.",
}

# Follow-up trigger words
FOLLOW_UP_TRIGGERS = {'tell me more', 'more', 'continue', 'go on', 'elaborate'}


# ──────────────────────────────────────────────
#  State (Stretch Level 3)
# ──────────────────────────────────────────────

last_topic: str | None = None


# ──────────────────────────────────────────────
#  Core Logic
# ──────────────────────────────────────────────

def get_response(user_input: str) -> tuple[str, bool]:
    """O(1) dictionary lookup with fallback and follow-up support.

    This is the PROCESS phase of the IPO pipeline.

    Args:
        user_input: Sanitized (lowered + stripped) user input string.

    Returns:
        A tuple of (response_string, is_fallback).
        is_fallback is True when the input was unrecognized.
    """
    global last_topic

    # ── Check for follow-up triggers (Stretch L3) ───
    if user_input in FOLLOW_UP_TRIGGERS:
        if last_topic and last_topic in FOLLOW_UPS:
            return (FOLLOW_UPS[last_topic], False)
        return ("Nothing to follow up on yet. Ask me something first!", False)

    # ── O(1) dictionary lookup (FR-04) ──────────────
    response = KNOWLEDGE_BASE.get(user_input)

    if response is not None:
        # Update topic context for future follow-ups
        last_topic = TOPIC_MAP.get(user_input)
        return (response, False)

    # ── Fallback (FR-05) ────────────────────────────
    return (FALLBACK, True)


# ──────────────────────────────────────────────
#  Main Loop
# ──────────────────────────────────────────────

def run():
    """Main chatbot loop following the IPO model.

    - INPUT:   Capture raw string from user.
    - PROCESS: Sanitize → lookup → respond.
    - OUTPUT:  Print response to console.

    Loop continues until user types 'exit'.
    """
    # ── Session Header (FR-09) ──────────────────────
    print()
    print("=" * 50)
    print(f"  {BOT_NAME} v{VERSION}  |  DecodeLabs AI Track")
    print(f"  Batch 2026     |  Type 'exit' to quit")
    print("=" * 50)
    print()

    # ── FR-01: Continuous while True loop ───────────
    while True:
        # INPUT phase
        raw = input("You: ")
        clean = sanitize(raw)  # FR-02: .lower().strip()

        # Exit check (FR-06)
        if clean == 'exit':
            print(f"\n{BOT_NAME}: Session terminated. Logic engine offline.\n")
            break  # Clean exit via break, not sys.exit()

        # PROCESS phase
        response, is_fallback = get_response(clean)

        # OUTPUT phase
        print(f"{BOT_NAME}: {response}")

        # Hybrid architecture stub (Stretch L4)
        if is_fallback:
            print("[System: In a hybrid architecture, this query would now be routed to an LLM.]")

        print()  # Blank line for readability


# ──────────────────────────────────────────────
#  Entry Point
# ──────────────────────────────────────────────

if __name__ == '__main__':
    run()
