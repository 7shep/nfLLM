"""Custom tool-calling agent loop over Ollama /api/chat (standard library only).

    py harness.py chat --model qwen2.5:7b          # REPL
    py harness.py ask --model qwen2.5:7b "question"  # one question, prints answer and trace
"""
import argparse
import json
import sys
import time
import urllib.request

from prompts import SYSTEM_PROMPT
from tools import TOOLS, call_tool

OLLAMA_URL = "http://localhost:11434/api/chat"
SYSTEM = {"role": "system", "content": SYSTEM_PROMPT}


def chat(model, messages):
    body = {
        "model": model,
        "messages": messages,
        "tools": TOOLS,
        "stream": False,
        # Greedy decoding so baseline numbers can be reproduced.
        "options": {"temperature": 0, "num_ctx": 8192},  # prompt+tools is ~2.5K tokens; pin ctx so every model sees all of it
    }
    if model.startswith("qwen3"):
        body["think"] = False  # qwen3 thinks by default; the answers here do not need it
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    # The first call loads the model into memory, which can take minutes.
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp)


OLD_RESULT = json.dumps({"note": "result from an earlier turn, omitted; see the answer after it"})


def compact(messages):
    """Stub tool results before the last user turn so long chats fit in num_ctx.

    Each recommend_play result is ~600 tokens; uncompacted, a chat overflows 8192 around turn 11
    and Ollama drops the oldest turns (the ones holding quarter, clock and score). The earlier
    tool_calls keep their arguments, so the game state is still there to copy.
    """
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    return [dict(m, content=OLD_RESULT) if m.get("role") == "tool" and i < last_user else m
            for i, m in enumerate(messages)]


def run(messages, model, max_steps=4):
    """Run the agent loop. messages: user/assistant turns (no system prompt).

    Returns {"answer", "messages", "trace"}. trace = {"tool_calls": [{name, args, result}],
    "steps": model calls made, "latency_s", "max_steps_hit"}. If max_steps runs out before a
    plain answer, answer is "" and max_steps_hit is True.
    """
    start = time.perf_counter()
    history = list(messages)
    tool_calls = []
    answer = ""
    steps = 0
    max_steps_hit = True
    while steps < max_steps:
        steps += 1
        msg = chat(model, [SYSTEM] + compact(history)).get("message", {})
        content = msg.get("content") or ""
        calls = msg.get("tool_calls") or []
        entry = {"role": "assistant", "content": content}
        if calls:
            entry["tool_calls"] = calls
        history.append(entry)
        if not calls:
            answer = content.strip()
            max_steps_hit = False
            break
        for call in calls:
            fn = call.get("function", {})
            name = fn.get("name", "")
            args = fn.get("arguments", {})
            result = call_tool(name, args)
            tool_calls.append({"name": name, "args": args, "result": result})
            history.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})
    trace = {
        "tool_calls": tool_calls,
        "steps": steps,
        "latency_s": round(time.perf_counter() - start, 3),
        "max_steps_hit": max_steps_hit,
    }
    return {"answer": answer, "messages": history, "trace": trace}


def print_trace(trace):
    print(f"steps: {trace['steps']}  latency: {trace['latency_s']}s"
          + ("  (max steps hit, no final answer)" if trace["max_steps_hit"] else ""))
    if not trace["tool_calls"]:
        print("tool calls: none")
    for i, c in enumerate(trace["tool_calls"], 1):
        print(f"tool call {i}: {c['name']} {json.dumps(c['args'], ensure_ascii=False)}")
        print(f"  -> {json.dumps(c['result'], ensure_ascii=False)}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="harness.py")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chat", help="interactive REPL")
    c.add_argument("--model", required=True)
    a = sub.add_parser("ask", help="answer one question and print the trace")
    a.add_argument("--model", required=True)
    a.add_argument("question")
    args = parser.parse_args()

    if args.cmd == "ask":
        out = run([{"role": "user", "content": args.question}], args.model)
        print(out["answer"])
        print()
        print_trace(out["trace"])
        return

    history = []
    print(f"Chatting with {args.model}. Empty line or Ctrl-C to quit.")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break
        history.append({"role": "user", "content": text})
        out = run(history, args.model)
        history = out["messages"]
        print(f"assistant> {out['answer']}")
        print_trace(out["trace"])


if __name__ == "__main__":
    main()
