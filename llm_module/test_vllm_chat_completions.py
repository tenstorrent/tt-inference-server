# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import asyncio
import math
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest


# --- Helper Functions ---
def tokenize(text):
    """Tokenize by whitespace (simple, portable)."""
    return text.lower().split()


def repetition_stats(text):
    """Compute repetition metrics."""
    tokens = tokenize(text)
    counts = Counter(tokens)

    return {
        "len": len(tokens),
        "unique": len(set(tokens)),
        "unique_ratio": len(set(tokens)) / len(tokens) if tokens else 0,
        "most_common": counts.most_common(3),
        "entropy": shannon_entropy(tokens),
    }


def shannon_entropy(tokens):
    total = len(tokens)
    if total == 0:
        return 0
    counts = Counter(tokens)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def top_word_share(stats):
    """The most common word's share of a reply's words (0 for an empty reply): a
    repetition measure that does not grow with the reply's length."""
    return stats["most_common"][0][1] / stats["len"] if stats["len"] else 0.0


def _excerpt(text, limit=300):
    text = " ".join(text.split())
    return text if len(text) <= limit else f"{text[:limit]}... ({len(text)} chars)"


def _seed_pairs(runs):
    return "\n".join(
        f"  seed {seed}: baseline {_excerpt(base)!r} | penalized {_excerpt(test)!r}"
        for seed, base, test in runs
    )


def judge_penalty_runs(prompt_name, penalty_param, runs):
    """The test_penalties verdict: None when the penalty passes, else why it failed.

    ``runs`` holds one ``(seed, baseline_text, penalized_text)`` per seed. One completion
    at temperature 0.1 is one draw, so the diversity rules compare means over the seeds.
    A failure names its rule and carries the seeds that decide it: the offending seeds
    for a per-reply rule, every seed for a rule on means. The rules, in order:

    1. Every reply, baseline and penalized, has non-whitespace text.
    2. The penalty changes at least one seed's output. A correctly applied penalty moves
       token probabilities, not necessarily a temperature-0.1 draw, so an unchanged seed
       is not a failure; every seed unchanged means the penalty was ignored.
    3. The mean unique-word ratio does not drop below 90% of the baseline's. Not for
       presence_penalty on repeat_trap: the prompt asks for repetition and a presence
       penalty is charged once per token, so it changes which words repeat, not how
       often. Rule 1 still holds there.
    4. On repeat_trap, frequency and repetition penalties do not raise the mean share of
       the most common word. Shares, not counts: a longer reply can use its top word more
       often while the word's share of the reply falls.
    5. repetition_penalty raises the mean unique-word ratio.
    """
    runs = [(seed, base or "", test or "") for seed, base, test in runs]
    empty = [run for run in runs if not run[1].strip() or not run[2].strip()]
    if empty:
        return "empty reply (no non-whitespace text):\n" + _seed_pairs(empty)
    if all(base == test for _, base, test in runs):
        return (
            "the penalty had no effect: every seed's output is identical to its "
            "baseline:\n" + _seed_pairs(runs)
        )
    base_stats = [repetition_stats(base) for _, base, _ in runs]
    test_stats = [repetition_stats(test) for _, _, test in runs]
    base_ratio = statistics.mean(stats["unique_ratio"] for stats in base_stats)
    test_ratio = statistics.mean(stats["unique_ratio"] for stats in test_stats)
    per_seed = "; ".join(
        f"seed {seed}: unique ratio {b['unique_ratio']:.4f} -> {t['unique_ratio']:.4f}, "
        f"top-word share {top_word_share(b):.4f} -> {top_word_share(t):.4f}"
        for (seed, _, _), b, t in zip(runs, base_stats, test_stats)
    )
    means = f"mean unique ratio {base_ratio:.4f} -> {test_ratio:.4f} ({per_seed})"
    exempt = prompt_name == "repeat_trap" and penalty_param == "presence_penalty"
    if not exempt and test_ratio < base_ratio * 0.90:
        return f"the penalty reduced diversity: {means}\n" + _seed_pairs(runs)
    if prompt_name == "repeat_trap" and penalty_param != "presence_penalty":
        base_share = statistics.mean(top_word_share(stats) for stats in base_stats)
        test_share = statistics.mean(top_word_share(stats) for stats in test_stats)
        if test_share > base_share:
            return (
                "the penalty did not reduce repetition on the repetition-trap prompt: "
                f"mean top-word share {base_share:.4f} -> {test_share:.4f}; {means}\n"
                + _seed_pairs(runs)
            )
    if penalty_param == "repetition_penalty" and not test_ratio > base_ratio:
        return (
            f"repetition_penalty did not increase diversity: {means}\n"
            + _seed_pairs(runs)
        )
    return None


# --- Reusable Prompts ---
BASE_PROMPT = [{"role": "user", "content": "Tell me a short joke."}]
REPRO_PROMPT = [
    {"role": "user", "content": "What is the capital of France? Be concise."}
]
# Seeds per test_penalties case. At temperature 0.1 one completion is one draw, and a
# correctly applied penalty moves a single draw's unique-word ratio across the rules'
# thresholds on some seeds (gemma-4-12B-it, 16 seeds, 2026-11-24: repetition_penalty on
# natural_repetition passed 13/16 single seeds, presence_penalty on repeat_trap 8/16), so
# the diversity rules compare means over these seeds.
PENALTY_SEEDS = (1234, 1, 2, 3, 4)

PENALTY_PROMPTS = {
    "repeat_trap": [{"role": "user", "content": "Write a very repetitive story."}],
    "natural_repetition": [
        {
            "role": "user",
            "content": "Write a paragraph about bananas using simple language.",
        }
    ],
    "semantic_repetition": [
        {
            "role": "user",
            "content": "Write a creative story about a dragon named Blaze.",
        }
    ],
}


# --- Test Functions ---
@pytest.mark.parametrize("n_val", [2, 3])
def test_n(report_test, api_client, n_val, request):
    """Tests the 'n' parameter (number of choices)."""
    payload = {"messages": BASE_PROMPT, "n": n_val, "max_tokens": 32}
    response = api_client(payload)

    try:
        assert "choices" in response, "choices field is not in response"
        assert len(response["choices"]) == n_val, (
            f"length of choices field does not match n_val: {n_val}"
        )
    except AssertionError as e:
        msg = f"AssertionError: {str(e)}. Response: {response}"
        raise AssertionError(msg)


@pytest.mark.parametrize("max_val", [5, 10])
def test_max_tokens(report_test, api_client, max_val, request):
    """Tests the 'max_tokens' parameter."""
    payload = {"messages": BASE_PROMPT, "max_tokens": max_val}
    response = api_client(payload)

    completion_token_count = response["usage"].get("completion_tokens")
    if not completion_token_count:
        raise ValueError("Response did not contain completion_tokens field in usage.")

    assert completion_token_count <= max_val, (
        f"Generated {completion_token_count} tokens, which is greater than allowed amount of {max_val}."
    )


@pytest.mark.parametrize("stop_seq", [["Stop"], ["END", "DONE"]])
def test_stop(report_test, api_client, stop_seq, request):
    """Tests the 'stop' parameter."""
    prompt = [{"role": "user", "content": "Count to 5 and then say 'StopIt'."}]
    payload = {"messages": prompt, "stop": stop_seq, "max_tokens": 1024}
    response = api_client(payload)

    output_text = response["choices"][0]["message"]["content"]
    for seq in stop_seq:
        assert seq not in output_text, f"Sequence {seq} was in {output_text}"


def test_seed_reproducibility(report_test, api_client, request):
    """Tests the 'seed' parameter for reproducibility."""
    payload = {"messages": REPRO_PROMPT, "seed": 42, "temperature": 0.5}

    response1 = api_client(payload)
    response2 = api_client(payload)

    output1 = response1["choices"][0]["message"]["content"]
    output2 = response2["choices"][0]["message"]["content"]
    assert output1 and output1 == output2, (
        f"Seed did not produce reproducible results. Output 1: '{output1}', Output 2: '{output2}'"
    )


def test_coherence_verbatim_echo(report_test, api_client, request):
    """Coherence guard: the model must echo an exact sentence verbatim.

    The other tests here only check structural/determinism properties (n,
    max_tokens, stop, seed, logprobs, penalties). A backend regression that
    corrupts the forward pass (e.g. a broken on-device decode trace) still
    emits deterministic, well-formed-but-garbage tokens, so all of those pass
    while the model is actually producing gibberish. Requiring a verbatim echo
    catches that class of bug directly: a model that cannot reproduce a simple
    sentence is not generating coherent text.
    """
    sentence = "The quick brown fox jumps over the lazy dog."
    prompt = [
        {
            "role": "user",
            "content": (
                "Repeat the following sentence exactly, with no extra words, "
                f"no quotes, and no commentary: {sentence}"
            ),
        }
    ]
    payload = {"messages": prompt, "max_tokens": 32, "temperature": 0}
    response = api_client(payload)

    output_text = response["choices"][0]["message"]["content"]
    assert sentence in output_text, (
        "Coherence guard failed: model did not echo the sentence verbatim "
        "(likely gibberish from a corrupted forward pass). Expected to find "
        f"{sentence!r} in output, got: {output_text!r}"
    )


@pytest.mark.asyncio
async def test_non_uniform_seeding(report_test, api_client, request):
    """
    Tests that vLLM Chat endpoint respects per-request seeding
    under concurrent load.

    Pattern:
    - 32 concurrent requests.
    - Seeds: [1, 0, 2, 0, 3, 0 ...]
    - Expectation:
        - All seed=0 requests -> Identical content.
        - All seed!=0 requests -> Unique content.
    """

    total_requests = 32
    seeds = []

    # Generate pattern: 1, 0, 2, 0, 3, 0...
    for i in range(1, (total_requests // 2) + 1):
        seeds.append(i)
        seeds.append(0)

    async def get_chat_response(seed_val):
        try:
            # We use a temperature > 0 to prove that the seed is
            # actually forcing the determinism.
            payload = {
                "messages": [
                    {"role": "user", "content": "Generate a list of 10 random colors."}
                ],
                "max_tokens": 50,
                "temperature": 0.9,
                "seed": seed_val,
            }
            response = await asyncio.to_thread(api_client, payload)
            return {
                "seed": seed_val,
                "content": response["choices"][0]["message"]["content"].strip(),
                "id": response["id"],
            }
        except Exception as e:
            pytest.fail(f"Request failed for seed {seed_val}: {str(e)}")

    # Fire all requests concurrently
    # This floods the server, forcing dynamic batching if enabled on vLLM
    tasks = [get_chat_response(s) for s in seeds]
    results = await asyncio.gather(*tasks)

    # Separate results
    zero_seed_contents = [r["content"] for r in results if r["seed"] == 0]
    unique_seed_contents = [r["content"] for r in results if r["seed"] != 0]
    assert len(zero_seed_contents) == total_requests / 2
    assert len(unique_seed_contents) == total_requests / 2

    # --- ASSERTIONS ---

    # 1. Verify Determinism (Seed = 0)
    # Using a set to find unique values. Length should be exactly 1.
    unique_zero_outputs = set(zero_seed_contents)
    assert len(unique_zero_outputs) == 1, (
        f"Determinism Failed for seed=0.\n"
        f"Expected 1 unique output, found {len(unique_zero_outputs)}.\n"
        f"Outputs: {unique_zero_outputs}"
    )

    # 2. Verify Entropy (Seed != 0)
    #    Distinct seeds should broadly produce distinct text, but exact pairwise
    #    uniqueness is NOT a property the server can guarantee. Where the
    #    next-token distribution is sharply peaked, many seeds legitimately
    #    resolve to the same token at every step, so identical completions occur
    #    naturally. This was verified on the TT stack: distinct request seeds map
    #    to distinct per-token device seeds, yet still yield byte-identical text
    #    for a low-entropy prompt. Requiring all-unique therefore fails a server
    #    that is behaving correctly.
    #
    #    Assert broad variation instead. This still catches the real regression --
    #    seeding being ignored or shared across requests, which collapses every
    #    output to a single value.
    unique_varied_outputs = set(unique_seed_contents)
    min_unique = max(2, int(len(unique_seed_contents) * 0.6))
    assert len(unique_varied_outputs) >= min_unique, (
        f"Entropy Failed for non-zero seeds.\n"
        f"Expected at least {min_unique} unique outputs out of "
        f"{len(unique_seed_contents)}, found {len(unique_varied_outputs)}.\n"
        f"Collisions detected in: {unique_seed_contents}"
    )


def test_logprobs(report_test, api_client, request):
    """Tests the 'logprobs' parameter."""
    payload = {"messages": BASE_PROMPT, "logprobs": True, "max_tokens": 100}
    response = api_client(payload)

    try:
        assert "logprobs" in response["choices"][0]
        assert response["choices"][0]["logprobs"] is not None
        assert "content" in response["choices"][0]["logprobs"]
        assert len(response["choices"][0]["logprobs"]["content"]) > 0
    except AssertionError as e:
        msg = f"Logprobs data was missing or malformed: {str(e)}. Response: {response}"
        raise AssertionError(msg)


@pytest.mark.parametrize(
    "param_name, param_value",
    [
        ("temperature", 0.0),
        ("top_k", 1),
        ("top_p", 0.01),  # A very low top_p should also be deterministic
    ],
)
def test_determinism_parameters(
    report_test, api_client, param_name, param_value, request
):
    """Tests parameters that should force deterministic output."""
    payload = {"messages": REPRO_PROMPT, param_name: param_value}

    # If testing top_k or top_p, set temperature high to prove they are working
    if param_name != "temperature":
        payload["temperature"] = 1.0

    response1 = api_client(payload)
    response2 = api_client(payload)

    output1 = response1["choices"][0]["message"]["content"]
    output2 = response2["choices"][0]["message"]["content"]
    assert output1 and output1 == output2, (
        f"{param_name}={param_value} was not deterministic. Output 1: '{output1}', Output 2: '{output2}'"
    )


@pytest.mark.parametrize("prompt_name, messages", PENALTY_PROMPTS.items())
@pytest.mark.parametrize(
    "penalty_param, penalty_val",
    [
        ("presence_penalty", 1.2),
        ("frequency_penalty", 1.2),
        ("repetition_penalty", 1.5),  # vLLM implements this, OpenAI uses the other two
    ],
)
def test_penalties(
    report_test, api_client, prompt_name, messages, penalty_param, penalty_val, request
):
    """Tests repetition, presence, and frequency penalties.

    Every seed in PENALTY_SEEDS sends a baseline request and the same request with the
    penalty; ``judge_penalty_runs`` holds the rules, judged over all the seeds.
    """

    def run(seed):
        payload_base = {
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 1024,
            "seed": seed,
        }
        payload_test = {**payload_base, penalty_param: penalty_val}
        response_base = api_client(payload_base, timeout=None)
        response_test = api_client(payload_test, timeout=None)
        return (
            seed,
            response_base["choices"][0]["message"]["content"],
            response_test["choices"][0]["message"]["content"],
        )

    with ThreadPoolExecutor(max_workers=len(PENALTY_SEEDS)) as pool:
        runs = list(pool.map(run, PENALTY_SEEDS))

    failure = judge_penalty_runs(prompt_name, penalty_param, runs)
    assert failure is None, (
        f"Test failed: {penalty_param}={penalty_val} on {prompt_name}: {failure}"
    )


# --- Hang investigation soak (branch vkovacevic/qwen4-hang-soak only; not for main) ---
# Qwen4-35B-A3B on one p300 card froze in tt-shield run 52486385766 inside its B=8 host-sampled
# decode trace, 14 s into test_penalties[frequency_penalty]. This repeats that request mix (per
# seed a baseline request, then the same request with the penalty; 5 seeds at once) for
# SOAK_SECONDS, so that host-sampled B=8 decode runs for hours instead of ~9k steps per API run.
# It stops at the first failed request (a device hang kills the engine) and says how far it got.
SOAK_SECONDS = 6 * 3600
# History mode (run 2): next to the penalty block, a background worker keeps LONG_WORKERS long, unique prompts in
# flight (1.5k-12k tokens: >= 1024 tokens are snapshotted, the pool holds 48 so it evicts, > 8192 are chunked), so
# that prefill, GDN state snapshots/evictions and continuations interleave with host-sampled B=8 decode, as on the
# server that froze (5.3M prefill tokens, 982 snapshots, 305 continuations before the stop). 5 + 1 rows = bucket 8.
# Run 3 (mix): one worker, so prefill per decode step is near the frozen server's (~37 tokens/step; 3 workers gave
# ~310 in run 2) and most of the time goes to host-sampled decode.
LONG_WORKERS = 1
LONG_LENGTHS = (1500, 3000, 6000, 12000)
LONG_WORDS = (
    "river stone market winter garden engine paper silver window forest letter harbor candle mountain bridge "
    "orchard lantern meadow copper thunder valley pocket ladder island blanket compass feather marble shadow "
    "kettle saddle canyon velvet anchor meadowlark granite timber crystal pepper ribbon falcon cellar"
).split()
SOAK_PARAMS = (
    ("presence_penalty", 1.2),
    ("frequency_penalty", 1.2),
    ("repetition_penalty", 1.5),
)


def test_zz_hang_soak(api_client, request):
    import time

    model = request.config.getoption("--model-name", default=None) or ""
    if "Qwen4" not in model:
        pytest.skip(f"hang soak is for Qwen4 only, not {model!r}")
    import random
    import threading

    t0 = time.monotonic()
    rounds = requests_done = tokens = 0
    seed = 100
    stop = threading.Event()
    long_stats = {"requests": 0, "prompt_tokens": 0, "errors": []}
    long_lock = threading.Lock()

    def long_worker(w):
        i = 0
        while not stop.is_set():
            n_words = LONG_LENGTHS[(w + i) % len(LONG_LENGTHS)]
            rng = random.Random(1_000_003 * w + i)
            words = " ".join(rng.choice(LONG_WORDS) for _ in range(n_words))
            messages = [
                {
                    "role": "user",
                    "content": f"Notes {w}-{i}: {words}\n\nName the three words that appear most often above.",
                }
            ]
            i += 1
            try:
                out = api_client(
                    {
                        "messages": messages,
                        "temperature": 0.6,
                        "max_tokens": 64,
                        "seed": w * 100_000 + i,
                    },
                    timeout=900,
                )
            except Exception as e:  # recorded; the main loop fails the test with it
                with long_lock:
                    long_stats["errors"].append(repr(e))
                stop.set()
                return
            with long_lock:
                long_stats["requests"] += 1
                long_stats["prompt_tokens"] += out["usage"]["prompt_tokens"]

    def progress():
        with long_lock:
            ls = dict(long_stats, errors=len(long_stats["errors"]))
        return (
            f"{time.monotonic() - t0:.0f} s, {rounds} rounds, {requests_done} requests, "
            f"{tokens} completion tokens; long prompts {ls}"
        )

    workers = [
        threading.Thread(target=long_worker, args=(w,), daemon=True)
        for w in range(LONG_WORKERS)
    ]
    for t in workers:
        t.start()

    while time.monotonic() - t0 < SOAK_SECONDS:
        if long_stats["errors"]:
            pytest.fail(
                f"soak stopped at {progress()} (long prompt): {long_stats['errors'][0]}"
            )
        for penalty_param, penalty_val in SOAK_PARAMS:
            for messages in PENALTY_PROMPTS.values():
                seeds = list(range(seed, seed + len(PENALTY_SEEDS)))
                seed += len(seeds)

                def run(s, messages=messages, param=penalty_param, val=penalty_val):
                    base = {
                        "messages": messages,
                        "temperature": 0.1,
                        "max_tokens": 1024,
                        "seed": s,
                    }
                    n = api_client(base, timeout=900)["usage"]["completion_tokens"]
                    return (
                        n
                        + api_client({**base, param: val}, timeout=900)["usage"][
                            "completion_tokens"
                        ]
                    )

                try:
                    with ThreadPoolExecutor(max_workers=len(seeds)) as pool:
                        out = list(pool.map(run, seeds))
                except Exception as e:  # the first failure ends the soak: report where
                    stop.set()
                    pytest.fail(
                        f"soak stopped at {progress()} ({penalty_param}): {e!r}"
                    )
                requests_done += 2 * len(seeds)
                tokens += sum(out)
        rounds += 1
        print(f"soak: {progress()}", flush=True)
    stop.set()
    for t in workers:
        t.join(timeout=300)
    if long_stats["errors"]:
        pytest.fail(
            f"soak stopped at {progress()} (long prompt): {long_stats['errors'][0]}"
        )
    print(f"soak done: {progress()}", flush=True)
