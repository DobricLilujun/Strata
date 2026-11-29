#!/usr/bin/env python3
"""A small code benchmark against one OpenAI endpoint: 20 HumanEval-style function tasks plus 3
"repo-ish" tasks (fix a bug in a given file / write a small module), run for real in a subprocess.

This is NOT SWE-bench - it is the small honest proxy we can run on a Jetson AGX Thor without a
Docker image per task: same shape (write code that passes hidden tests), 23 tasks, pass@1.

  python3 tools/thor/tiny_swbench.py --url http://127.0.0.1:8085 --model qwen3.6-35b-a3b-uncensored \
      --label uncensored --max-tokens 900
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

TASKS = [
    # ---- small functions (HumanEval / MBPP shape)
    ("sum_of_squares", "Write a Python function `f(ns)` that returns the sum of the squares of a list of ints.",
     "def f(ns):\n", ["assert f([]) == 0", "assert f([1,2,3]) == 14", "assert f([-1,-2]) == 5"]),
    ("max_non_adjacent", "Write a Python function `best(ns)` returning the largest sum of a subset of non-adjacent elements of a list of non-negative ints.",
     "def best(ns):\n", ["assert best([]) == 0", "assert best([5]) == 5", "assert best([1,2,3]) == 4", "assert best([3,2,7,10]) == 13"]),
    ("count_vowels", "Write a Python function `n(s)` counting the vowels (a e i o u, any case) in a string.",
     "def n(s):\n", ["assert n('') == 0", "assert n('abc') == 1", "assert n('AEIOU') == 5"]),
    ("reverse_words", "Write a Python function `rev(s)` that reverses the order of whitespace-separated words.",
     "def rev(s):\n", ["assert rev('a b') == 'b a'", "assert rev('  x  y ') == 'y x'", "assert rev('') == ''"]),
    ("is_palindrome_num", "Write a Python function `p(x)` returning True exactly when the non-negative int x is a decimal palindrome.",
     "def p(x):\n", ["assert p(0)", "assert p(121)", "assert not p(123)"]),
    ("two_sum", "Write a Python function `idx(ns, target)` returning the indices of the two numbers summing to target, or None.",
     "def idx(ns, target):\n", ["assert idx([2,7,11,15], 9) == [0,1]", "assert idx([3,2,4], 6) in ([1,2],[2,1])", "assert idx([1,1], 5) is None"]),
    ("fib_memo", "Write a Python function `fib(k)` (k up to 1000) returning the k-th Fibonacci number, fib(0)=0, fib(1)=1, fast.",
     "def fib(k):\n", ["assert fib(0) == 0", "assert fib(10) == 55", "assert fib(50) == 12586269025"]),
    ("group_anagrams", "Write a Python function `g(ws)` returning the input words grouped by their sorted letters; each group sorted, groups sorted.",
     "def g(ws):\n", ["assert g(['eat','tea','tan','ate','nan','bat']) == [['ate','eat','tea'],['bat'],['nan','tan']]"]),
    ("running_median", "Write a Python function `meds(ns)` returning the running median after each element (statistics.median of the prefix).",
     "def meds(ns):\n", ["assert meds([1]) == [1]", "assert meds([1,2,3]) == [1,1.5,2]"]),
    ("balanced_parens", "Write a Python function `ok(s)` for a string of (){}[], True when balanced and correctly nested.",
     "def ok(s):\n", ["assert ok('([]){}')", "assert not ok('([)]')", "assert ok('')"]),
    ("roman_to_int", "Write a Python function `ri(s)` converting a Roman numeral string to an int.",
     "def ri(s):\n", ["assert ri('III') == 3", "assert ri('IV') == 4", "assert ri('MCMXCIV') == 1994"]),
    ("word_freq_top", "Write a Python function `top(s, k)` returning the k most frequent words of s (lowercased) as a list of (word, count), ties broken alphabetically.",
     "def top(s, k):\n", ["assert top('a b a', 1) == [('a', 2)]", "assert top('b a a b c', 2) == [('a', 2), ('b', 2)]"]),
    ("binary_search", "Write a Python function `bs(ns, x)` returning the index of x in a sorted list, or -1.",
     "def bs(ns, x):\n", ["assert bs([1,3,5,7], 5) == 2", "assert bs([1,3,5], 4) == -1", "assert bs([], 1) == -1"]),
    ("flatten", "Write a Python function `fl(xs)` flattening an arbitrarily nested list.",
     "def fl(xs):\n", ["assert fl([1,[2,[3,4]],5]) == [1,2,3,4,5]", "assert fl([]) == []"]),
    ("prime_factors", "Write a Python function `pf(n)` returning the prime factors of n>=2 in ascending order with multiplicity.",
     "def pf(n):\n", ["assert pf(12) == [2,2,3]", "assert pf(13) == [13]"]),
    ("lc_simple", "Write Python function `add(a,b)` returning a+b as a string (no leading zeros, handles negatives).",
     "def add(a,b):\n", ["assert add('1','2') == '3'", "assert add('-1','1') == '0'", "assert add('999','1') == '1000'"]),
    ("dedup_order", "Write a Python function `d(xs)` removing duplicates from a list while keeping first-seen order.",
     "def d(xs):\n", ["assert d([1,2,1,3,2]) == [1,2,3]", "assert d([]) == []"]),
    ("matrix_mul", "Write a Python function `mm(A,B)` multiplying two square matrices (list of lists).",
     "def mm(A,B):\n", ["assert mm([[1,2],[3,4]], [[5,6],[7,8]]) == [[19,22],[43,50]]", "assert mm([[1]],[[2]]) == [[2]]"]),
    ("rotate_list", "Write a Python function `rot(xs,k)` rotating a list right by k (k may exceed len).",
     "def rot(xs,k):\n", ["assert rot([1,2,3,4],1) == [4,1,2,3]", "assert rot([],3) == []"]),
    ("parse_kv", "Write a Python function `parse(s)` turning 'a=1;b=2' into a dict of strings.",
     "def parse(s):\n", ["assert parse('a=1;b=2') == {'a':'1','b':'2'}", "assert parse('') == {}"]),
    # ---- repo-ish: read the existing code, fix / extend it
    ("fix_off_by_one", "This function has a bug: it should return the mean of a non-empty list of ints. Find it and output the FIXED function only.\n\n```python\ndef mean(ns):\n    total = 0\n    for i in range(1, len(ns)):\n        total += ns[i]\n    return total / len(ns)\n```",
     "def mean(ns):\n", ["assert mean([1,2,3]) == 2", "assert mean([5]) == 5"]),
    ("fix_cache_key", "This class has a bug: two different argument lists must not share a cache entry. Output the FIXED class only.\n\n```python\nclass Memo:\n    def __init__(self):\n        self.cache = {}\n    def run(self, f, *args):\n        key = (f.__name__,)\n        if key not in self.cache:\n            self.cache[key] = f(*args)\n        return self.cache[key]\n```",
     "class Memo:\n", ["m = Memo()\nassert m.run(lambda a,b: a+b, 1, 2) == 3\nassert m.run(lambda a,b: a*b, 1, 2) == 3  # must not reuse the first entry\nassert m.run(lambda a,b: a*b, 2, 3) == 6"]),
    ("small_module", "Write a Python module with `class Ring` (fixed capacity, push/pop/full/len) and nothing else.",
     "class Ring:\n", ["r = Ring(2)\nr.push(1); r.push(2)\nassert len(r) == 2 and r.full()\nr.push(3)\nassert r.pop() in (2,3)"]),
]


def call(url, model, prompt, maxtok):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": maxtok, "temperature": 0}).encode()
    t0 = time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=body,
                                headers={"content-type": "application/json"}), timeout=1800) as r:
            d = json.loads(r.read().decode())
    except Exception as e:
        return "", 0, time.time() - t0, repr(e)
    dt = time.time() - t0
    ch = (d.get("choices") or [{}])[0].get("message", {})
    txt = (ch.get("content") or "") + ("\n" + ch["reasoning_content"] if ch.get("reasoning_content") else "")
    return txt, (d.get("usage") or {}).get("completion_tokens", 0), dt, None


def _dedent(text):
    lines = text.split("\n")
    indents = [len(l) - len(l.lstrip()) for l in lines if l.strip()]
    if not indents:
        return text
    n = min(indents)
    return "\n".join(l[n:] if len(l) >= n else l for l in lines)


def extract(reply, prefix):
    """The code the model actually wrote: fenced blocks if any, else from the asked-for definition.
    Models that indent the whole block (or answer with a full file) are normalised here - a failure
    to do that is a bug in this harness, not in the model."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, re.S)
    code = "\n\n".join(_dedent(b.strip("\n")) for b in blocks) if blocks else reply
    want = prefix.strip().split("\n")[0].strip()      # e.g. "def f(ns):"
    if want and want not in code.split("\n")[0]:
        for i, line in enumerate(code.split("\n")):
            if line.strip().startswith(want):
                code = "\n".join(code.split("\n")[i:])
                break
    return _dedent(code.strip("\n"))


def run_tests(snippet, tests):
    src = snippet + "\n\n" + "\n".join(f"assert_ok = ({t!r})" for t in [])  # keep linters quiet
    with tempfile.TemporaryDirectory() as td:
        f = f"{td}/t.py"
        body = snippet + "\n\n" + "\n".join(tests) + "\nprint('ALL_OK')\n"
        with open(f, "w") as fh:
            fh.write(body)
        try:
            p = subprocess.run([sys.executable, f], capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return (p.returncode == 0 and "ALL_OK" in p.stdout), (p.stderr or "").strip().splitlines()[-1:] or [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", default="run")
    ap.add_argument("--max-tokens", type=int, default=900)
    ap.add_argument("--only", type=int, default=0, help="run only the first N tasks")
    a = ap.parse_args()
    url = a.url.rstrip("/") + "/v1/chat/completions"
    tasks = TASKS[: a.only] if a.only else TASKS
    ok = 0
    tok = 0
    secs = 0.0
    for name, prompt, prefix, tests in tasks:
        reply, ct, dt, err = call(url, a.model, prompt, a.max_tokens)
        if err:
            print(f"  {name:20s} REQUEST {err}")
            continue
        tok += ct; secs += dt
        code = extract(reply, prefix)
        passed, why = run_tests(code, tests)
        ok += 1 if passed else 0
        print(f"  {name:20s} {'PASS' if passed else 'fail'}  {ct:4d} tok {dt:6.1f}s  "
              + ("" if passed else str(why)[:70]))
    print(f"### {a.label}: pass@1 {ok}/{len(tasks)} = {100.0*ok/max(len(tasks),1):.0f}%  "
          f"{tok} tok in {secs:.0f} s = {tok/max(secs,1):.1f} tok/s")


if __name__ == "__main__":
    main()
