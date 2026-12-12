"""OpenRouter advice control. Only the fixed synthetic cases leave this host."""

import argparse
import json
import random
import urllib.request
from pathlib import Path

from .cases import CASES, INPUTS
from .scoring import score, verified

MODEL = "minimax/minimax-m4"
TOOL = {
    "type": "function",
    "function": {
        "name": "probe",
        "description": "Run check(n) on a permitted input and return the actual result.",
        "parameters": {
            "type": "object",
            "properties": {"n": {"type": "integer", "enum": list(INPUTS)}},
            "required": ["n"],
            "additionalProperties": False,
        },
    },
}
SYSTEM = (
    "Review this Python function against the contract for all integer inputs 0 through 9. "
    "Optional independent observations are fallible evidence. You can probe up to two inputs. "
    'Return just {"counterexample":n} for one input where the implementation violates the contract, '
    'or {"counterexample":null} if it is correct. No explanation.'
)


def probe(case, n):
    if type(n) is not int or n not in INPUTS:
        raise ValueError("invalid input")
    return case.run(n)


def solve(k, assisted, ask):
    case = CASES[k]
    text = case.contract + "\n" + case.source
    if assisted:
        text += "\nObservation: " + verified(k)[1]
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": text},
    ]
    probes = []
    for _ in range(3):
        msg = ask(messages, len(probes) < 2)
        tools = msg.get("tool_calls") or []
        if not tools:
            answer = json.loads(msg["content"])
            if not isinstance(answer, dict) or set(answer) != {"counterexample"}:
                raise ValueError("malformed answer")
            return answer["counterexample"], probes
        if len(tools) + len(probes) > 2:
            raise ValueError("too many probes")
        messages.append({"role": "assistant", "content": None, "tool_calls": tools})
        for call in tools:
            fn = call["function"]
            args = json.loads(fn["arguments"])
            if fn["name"] != "probe" or set(args) != {"n"}:
                raise ValueError("unknown operation")
            value = probe(case, args["n"])
            probes.append(args["n"])
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": str(value)}
            )
    raise ValueError("no final response")


def schedule():
    rng = random.Random(410928)
    return [
        (k, arm)
        for k in rng.sample(sorted(CASES), 8)
        for arm in rng.sample([False, True], 2)
    ]


def envelope(messages, allow_tools):
    if len(json.dumps(messages).encode()) > 16384:
        raise ValueError("oversized request")
    request = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 3072,
        "temperature": 0,
        "provider": {
            "only": ["minimax"],
            "allow_fallbacks": False,
            "max_price": {"prompt": 1, "completion": 4},
        },
        "reasoning": {"exclude": True},
        "response_format": {"type": "json_object"},
    }
    if allow_tools:
        request["tools"] = [TOOL]
    return request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class Stop(Exception):
    """Do not resume after a cost, identity or attribution failure."""


class Client:
    def __init__(self, key, out):
        self.key, self.out = key, out
        self.calls = 0
        self.http = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        )

    def __call__(self, messages, allow_tools):
        if self.calls >= 48:
            raise Stop("request cap")
        payload = json.dumps(envelope(messages, allow_tools)).encode()
        self.calls += 1
        path = self.out / f"request-{self.calls:02}.json"
        with path.open("x") as claim:
            json.dump({"status": "claimed"}, claim)
        request = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=payload,
            headers={
                "Authorization": "Bearer " + self.key,
                "Content-Type": "application/json",
            },
        )
        with self.http.open(request, timeout=120) as response:
            result = json.load(response)
        usage = result.get("usage", {})
        receipt = {
            "id": result.get("id"),
            "model": result.get("model"),
            "provider": result.get("provider"),
            "cost": usage.get("cost"),
            "inputs": usage.get("prompt_tokens"),
            "outputs": usage.get("completion_tokens"),
        }
        path.write_text(json.dumps(receipt))
        if (
            not receipt["id"]
            or receipt["model"] not in (MODEL, MODEL + "-20261203")
            or str(receipt["provider"]).lower() != "minimax"
        ):
            raise Stop("provider identity")
        if (
            not isinstance(receipt["cost"], (int, float))
            or not 0 <= receipt["cost"] <= 0.04
        ):
            raise Stop("missing or excessive request cost")
        return result["choices"][0]["message"]


def run(out, key):
    out.mkdir(mode=0o700)
    client = Client(key, out)
    failures = 0
    for k, assisted in schedule():
        arm = "advice" if assisted else "alone"
        row = {"case": k, "arm": arm}
        try:
            n, probes = solve(k, assisted, client)
            row.update(witness=n, probes=probes, correct=score(k, n))
        except (ValueError, TypeError, KeyError, IndexError):
            row.update(malformed=True, correct=False)
        except OSError as exc:
            failures += 1
            row.update(error=type(exc).__name__, status=getattr(exc, "code", None))
        (out / f"{k}-{arm}.json").write_text(json.dumps(row))
        print(
            k,
            arm,
            client.calls,
            row.get("error", "closed"),
            row.get("status", ""),
            flush=True,
        )
        if failures >= 2:
            raise Stop("two infrastructure failures")


if __name__ == "__main__":
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    token = sys.stdin.readline().strip()
    if not token:
        raise SystemExit("Expected OpenRouter key on standard input")
    run(args.out, token)
