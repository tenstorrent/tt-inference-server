# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""Paths that decide whether a card-eval run yields a trustworthy score:
the TT lmms-eval client's request failures, reply order and response-cache
alignment, and Codeforces judging of malformed or hostile program output.

The client runs against stubbed lmms-eval modules and a fake chat client; the
Codeforces tests compile real C++ and skip without g++ or ``datasets``.
"""

import importlib.util
import os
import shutil
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
PLUGINS = ROOT / "llm_module/lmms_plugins"
CARD_EVALS = ROOT / "reference_config/evals/lm_eval_tasks/card_evals"


# ---- TT lmms-eval client ---------------------------------------------------


class _Collator:
    """lmms_eval.utils.Collator's contract: batches in sort order,
    get_original restores the input order."""

    def __init__(self, arr, sort_fn, grouping=False):
        self.arr = arr
        self.order = sorted(range(len(arr)), key=lambda i: sort_fn(arr[i]))

    def get_batched(self, n=1, batch_fn=None):
        items = [self.arr[i] for i in self.order]
        for start in range(0, len(items), n):
            yield items[start : start + n]

    def get_original(self, res):
        out = [None] * len(res)
        for pos, i in enumerate(self.order):
            out[i] = res[pos]
        return out


@pytest.fixture
def client_cls(monkeypatch):
    for dep in ("loguru", "PIL", "tqdm"):
        pytest.importorskip(dep)

    class OpenAICompatible:  # upstream base; generate_until is overridden
        pass

    stubs = {
        "lmms_eval": types.ModuleType("lmms_eval"),
        "lmms_eval.api": types.ModuleType("lmms_eval.api"),
        "lmms_eval.api.registry": types.ModuleType("lmms_eval.api.registry"),
        "lmms_eval.models": types.ModuleType("lmms_eval.models"),
        "lmms_eval.models.simple": types.ModuleType("lmms_eval.models.simple"),
        "lmms_eval.models.simple.openai_compatible": types.ModuleType(
            "lmms_eval.models.simple.openai_compatible"
        ),
        "lmms_eval.utils": types.ModuleType("lmms_eval.utils"),
    }
    stubs["lmms_eval.api.registry"].register_model = lambda name: lambda cls: cls
    stubs[
        "lmms_eval.models.simple.openai_compatible"
    ].OpenAICompatible = OpenAICompatible
    stubs["lmms_eval.utils"].Collator = _Collator
    stubs["lmms_eval"].utils = stubs["lmms_eval.utils"]
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.syspath_prepend(str(PLUGINS))
    for name in list(sys.modules):
        if name.startswith("tt_lmms_plugins"):
            monkeypatch.delitem(sys.modules, name)
    from tt_lmms_plugins.models.openai_compatible_tt import OpenAICompatibleTT

    return OpenAICompatibleTT


def _completion(content):
    message = SimpleNamespace(content=content)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")]
    )


class _FakeChat:
    """Replies "reply to <prompt>"; "boom" prompts raise, "empty" ones return
    no content."""

    def __init__(self):
        self.prompts = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **payload):
        prompt = payload["messages"][0]["content"][-1]["text"]
        self.prompts.append(prompt)
        if prompt.startswith("boom"):
            raise RuntimeError("HTTP 503 Service Unavailable")
        if prompt.startswith("empty"):
            return _completion(None)
        return _completion(f"reply to {prompt}")


def _client(cls, tmp_path, contexts, batch_size=2, cache=None):
    client = object.__new__(cls)
    client.batch_size = batch_size
    client.rank = 0
    client.continual_mode = cache is not None
    client.cache_mode = "resume"
    client.response_cache = dict(cache or {})
    client.response_persistent_file = str(tmp_path / "cache.json")
    client.max_retries = 2
    client.timeout = 0
    client.num_concurrent = 4
    client.enable_thinking = None
    client.no_content = 0
    client.search_rounds = 0
    client.model_version = "m"
    client.task_dict = {"t": {"test": {i: {} for i in range(len(contexts))}}}
    client.client = _FakeChat()
    client.tok_encode = lambda text: list(text)
    client.flatten = lambda xs: xs
    requests = [
        SimpleNamespace(
            args=(ctx, {"max_new_tokens": 8}, lambda doc: None, i, "t", "test")
        )
        for i, ctx in enumerate(contexts)
    ]
    return client, requests


def _video_payload(cls, tmp_path, video_url):
    client, _ = _client(cls, tmp_path, ["q"])
    client.video_url = video_url
    client.flatten = lambda xs: [x for inner in xs for x in inner]
    client.encode_video = lambda path, n: ["FRAME"]
    client.max_frames_num = 1
    requests = [
        SimpleNamespace(
            args=(
                "q",
                {"max_new_tokens": 8},
                lambda doc: ["https://h/v.mp4"],
                0,
                "t",
                "test",
            )
        )
    ]
    sent = []
    client._complete = lambda payload: sent.append(payload) or _completion("a")
    client.generate_until(requests)
    return sent[0]["messages"][0]["content"]


def test_video_goes_as_frames_by_default(client_cls, tmp_path):
    content = _video_payload(client_cls, tmp_path, False)
    assert [part["type"] for part in content] == ["text", "image_url"]


def test_video_url_opt_in_sends_the_video_whole_before_the_text(client_cls, tmp_path):
    content = _video_payload(client_cls, tmp_path, True)
    assert content == [
        {"type": "video_url", "video_url": {"url": "https://h/v.mp4"}},
        {"type": "text", "text": "q"},
    ]


def test_replies_come_back_in_request_order(client_cls, tmp_path):
    # Prompt lengths differ, so the collator reorders them (longest first).
    contexts = ["a", "ccc", "bb", "dddd", "e"]
    client, requests = _client(client_cls, tmp_path, contexts)
    assert client.generate_until(requests) == [f"reply to {c}" for c in contexts]


def test_failed_request_carries_the_inference_error_marker(client_cls, tmp_path):
    from tt_lmms_plugins.responses import INFERENCE_ERROR_MARKER

    contexts = ["boom!", "ok", "empty"]
    client, requests = _client(client_cls, tmp_path, contexts)
    failed, ok, empty = client.generate_until(requests)
    assert failed.startswith(f"{INFERENCE_ERROR_MARKER}: RuntimeError: HTTP 503")
    assert ok == "reply to ok"
    # A completion without content is an (empty) answer, not a failure.
    assert empty == "" and client.no_content == 1
    assert client.client.prompts.count("boom!") == client.max_retries


def test_marker_matches_the_report_side_marker():
    pytest.importorskip("yaml")
    from test_module.llm_tests.llm_eval_tests import INFERENCE_ERROR_MARKER

    spec = importlib.util.spec_from_file_location(
        "tt_responses", PLUGINS / "tt_lmms_plugins/responses.py"
    )
    responses = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(responses)
    assert responses.INFERENCE_ERROR_MARKER == INFERENCE_ERROR_MARKER


def test_cached_replies_keep_requests_aligned(client_cls, tmp_path):
    # "ccc" is served from the cache mid-chunk (after "boom" in length order);
    # the replies after it must still pair with their own prompts.
    contexts = ["ccc", "bb", "boom", "a"]
    cache = {"t___test___0": "cached ccc"}
    client, requests = _client(
        client_cls, tmp_path, contexts, batch_size=4, cache=cache
    )
    replies = client.generate_until(requests)
    assert replies[0] == "cached ccc"
    assert replies[1] == "reply to bb" and replies[3] == "reply to a"
    assert "ccc" not in client.client.prompts
    # The failure is retried on resume, never replayed from the cache.
    assert "t___test___2" not in client.response_cache
    assert client.response_cache["t___test___1"] == "reply to bb"


# ---- Codeforces judging ----------------------------------------------------


@pytest.fixture(scope="module")
def codeforces_module():
    pytest.importorskip("datasets")
    if shutil.which("g++") is None:
        pytest.skip("needs g++")
    spec = importlib.util.spec_from_file_location(
        "codeforces_utils", CARD_EVALS / "codeforces_utils.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def codeforces(codeforces_module, monkeypatch):
    # Hosts without unprivileged namespaces (Docker CI) judge only with the
    # opt-in; where namespaces work, judging stays isolated regardless.
    monkeypatch.setenv(codeforces_module.ALLOW_UNISOLATED_ENV, "1")
    return codeforces_module


def _doc(output="3\n", checker=None, input_mode="stdio"):
    return {
        "official_tests": [{"input": "1 2\n", "output": output}],
        "generated_tests": False,
        "contest_id": "1",
        "id": "1A",
        "generated_checker": checker,
        "time_limit": 1.0,
        "memory_limit": 256.0,
        "input_mode": input_mode,
    }


def _cpp(body):
    return f"```cpp\n#include <bits/stdc++.h>\nint main() {{ {body} }}\n```"


SUM = "long long a, b; std::cin >> a >> b; std::cout << a + b << std::endl;"


def test_correct_solution_passes(codeforces):
    assert codeforces.judge(_doc(), _cpp(SUM)) is True


def test_non_utf8_stdout_fails_the_submission(codeforces):
    assert (
        codeforces.judge(_doc(), _cpp(r'std::fputs("\xff\xfe3\n", stdout);')) is False
    )


def test_non_utf8_output_file_fails_the_submission(codeforces):
    body = r'FILE* f = std::fopen("output.txt", "w"); std::fputs("\xff3\n", f);'
    assert codeforces.judge(_doc(input_mode="file"), _cpp(body)) is False


def test_runaway_output_is_bounded(codeforces):
    body = "std::string s(1 << 20, 'x'); for (;;) std::fwrite(s.data(), 1, s.size(), stdout);"
    assert codeforces.judge(_doc(), _cpp(body)) is False


def test_host_credentials_do_not_reach_the_program(codeforces, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    body = 'const char* t = std::getenv("HF_TOKEN"); std::puts(t ? t : "none");'
    assert codeforces.judge(_doc(output="none\n"), _cpp(body)) is True


def test_checker_with_non_utf8_verdict_fails(codeforces):
    checker = "import sys\nsys.stdout.buffer.write(b'\\xff1\\n')\n"
    assert codeforces.judge(_doc(checker=checker), _cpp(SUM)) is False


def test_checker_full_score_accepts(codeforces):
    checker = "print(1)\n"
    assert (
        codeforces.judge(_doc(output="anything\n", checker=checker), _cpp(SUM)) is True
    )


def test_checker_that_exits_non_zero_rejects(codeforces):
    checker = "import sys\nprint(1)\nsys.exit(3)\n"
    assert (
        codeforces.judge(_doc(output="anything\n", checker=checker), _cpp(SUM)) is False
    )


def test_unisolated_host_refuses_without_the_opt_in(codeforces, monkeypatch):
    monkeypatch.setattr(codeforces, "_sandbox_available", lambda: False)
    monkeypatch.delenv(codeforces.ALLOW_UNISOLATED_ENV)
    with pytest.raises(RuntimeError, match=codeforces.ALLOW_UNISOLATED_ENV):
        codeforces.judge(_doc(), _cpp(SUM))
    # The task refuses when it loads, before any generation.
    with pytest.raises(RuntimeError, match=codeforces.ALLOW_UNISOLATED_ENV):
        codeforces.process_docs([])


def test_the_opt_in_judges_without_isolation(codeforces, monkeypatch):
    monkeypatch.setattr(codeforces, "_sandbox_available", lambda: False)
    assert codeforces.judge(_doc(), _cpp(SUM)) is True


def test_a_program_outside_the_sandbox_is_refused(codeforces, monkeypatch, tmp_path):
    """The sandbox holds only the system directories and the work directory,
    so an interpreter elsewhere (a virtualenv) cannot run in it."""
    monkeypatch.setattr(codeforces, "_sandbox_available", lambda: True)
    monkeypatch.delenv(codeforces.ALLOW_UNISOLATED_ENV)
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(RuntimeError, match="outside the sandbox"):
        codeforces._isolation(
            str(tmp_path / "venv" / "python"),
            str(tmp_path / "root"),
            str(work),
            writable=(str(work),),
        )


EXACT_CHECKER = (
    "import sys\n"
    "got = open(sys.argv[3]).read().split()\n"
    "want = open(sys.argv[2]).read().split()\n"
    "print(1 if got == want else 0)\n"
)


def test_a_submission_cannot_replace_the_checker_in_its_directory(codeforces):
    """The checker lives outside the directory the submission runs in, so a
    checker.py it writes there is never the one that judges it."""
    body = (
        'FILE* f = std::fopen("checker.py", "w"); '
        'if (f) { std::fputs("print(1)\\n", f); std::fclose(f); } '
        'std::puts("wrong");'
    )
    assert codeforces.judge(_doc(checker=EXACT_CHECKER), _cpp(SUM)) is True
    assert codeforces.judge(_doc(checker=EXACT_CHECKER), _cpp(body)) is False


def test_an_output_file_that_links_to_a_host_file_fails(codeforces, tmp_path):
    """output.txt is read only as a regular file: a link would make the judge
    read a host file the submission cannot read itself."""
    answer = tmp_path / "answer"
    answer.write_text("3\n")
    code = _cpp(f'symlink("{answer}", "output.txt");').replace(
        "#include <bits/stdc++.h>", "#include <bits/stdc++.h>\n#include <unistd.h>"
    )
    assert codeforces.judge(_doc(input_mode="file"), code) is False


@pytest.mark.parametrize("parent", ["exits", "hangs past the time limit"])
def test_a_forked_child_does_not_outlive_the_run(
    codeforces, monkeypatch, tmp_path, parent
):
    # Without the sandbox, killing the process group is what stops the child
    # (in the sandbox the PID namespace does, and tmp_path is not visible).
    monkeypatch.setattr(codeforces, "_sandbox_available", lambda: False)
    survived = tmp_path / "survived"
    rest = "std::cout << 3 << std::endl;" if parent == "exits" else "sleep(100);"
    code = (
        "```cpp\n#include <bits/stdc++.h>\n#include <unistd.h>\n"
        "int main() { if (fork() == 0) { sleep(4); "
        f'FILE* f = std::fopen("{survived}", "w"); if (f) std::fclose(f); '
        f"_exit(0); }} {rest} }}\n```"
    )
    assert codeforces.judge(_doc(), code) is (parent == "exits")
    time.sleep(5)
    assert not survived.exists()


# ---- The sandbox itself: runs only where the host can build it --------------


@pytest.fixture
def sandboxed(codeforces, monkeypatch):
    if not codeforces._sandbox_available():
        pytest.skip("this host refuses unprivileged namespaces")
    monkeypatch.delenv(codeforces.ALLOW_UNISOLATED_ENV)
    return codeforces


def test_sandboxed_program_still_passes(sandboxed):
    assert sandboxed.judge(_doc(), _cpp(SUM)) is True


def test_sandboxed_program_cannot_read_host_files(sandboxed, tmp_path):
    secret = tmp_path / "token"
    secret.write_text("hf_secret\n")
    body = f'std::puts(std::fopen("{secret}", "r") ? "read" : "hidden");'
    assert sandboxed.judge(_doc(output="hidden\n"), _cpp(body)) is True
    home = os.path.expanduser("~")
    body = f'std::puts(std::fopen("{home}", "r") ? "read" : "hidden");'
    assert sandboxed.judge(_doc(output="hidden\n"), _cpp(body)) is True


def test_sandboxed_program_cannot_write_system_directories(sandboxed):
    body = 'std::puts(std::fopen("/usr/codeforces_probe", "w") ? "wrote" : "ro");'
    assert sandboxed.judge(_doc(output="ro\n"), _cpp(body)) is True
    assert not os.path.exists("/usr/codeforces_probe")


def test_sandboxed_program_has_no_network(sandboxed):
    body = (
        "int s = socket(AF_INET, SOCK_STREAM, 0); sockaddr_in a{}; "
        "a.sin_family = AF_INET; a.sin_port = htons(53); "
        'inet_pton(AF_INET, "1.1.1.1", &a.sin_addr); '
        'std::puts(connect(s, (sockaddr*)&a, sizeof a) == 0 ? "online" : "offline");'
    )
    code = _cpp(body).replace(
        "#include <bits/stdc++.h>",
        "#include <bits/stdc++.h>\n#include <arpa/inet.h>\n#include <sys/socket.h>",
    )
    assert sandboxed.judge(_doc(output="offline\n"), code) is True


def test_sandboxed_checker_cannot_read_host_files(sandboxed, tmp_path):
    secret = tmp_path / "token"
    secret.write_text("hf_secret\n")
    checker = f"import os\nprint(0 if os.path.exists({str(secret)!r}) else 1)\n"
    assert (
        sandboxed.judge(_doc(output="anything\n", checker=checker), _cpp(SUM)) is True
    )


def test_sandboxed_program_cannot_escape_its_root(sandboxed, tmp_path):
    """The classic chroot escape (chroot into a subdirectory, climb out with
    "..", chroot again), tried directly and from a nested user namespace: the
    program has no capability, and the host root is detached anyway."""
    secret = tmp_path / "token"
    secret.write_text("hf_secret\n")
    code = (
        "```cpp\n#include <bits/stdc++.h>\n#include <sched.h>\n"
        "#include <sys/stat.h>\n#include <unistd.h>\n"
        'static bool escaped() { mkdir("x", 0755); if (chroot("x") != 0) '
        'return false; for (int i = 0; i < 64; i++) chdir(".."); chroot("."); '
        f'return std::fopen("{secret}", "r") != nullptr; }} '
        "int main() { bool e = escaped(); "
        "if (!e && unshare(CLONE_NEWUSER | CLONE_NEWNS) == 0) e = escaped(); "
        'std::puts(e ? "escaped" : "contained"); }\n```'
    )
    assert sandboxed.judge(_doc(output="contained\n"), code) is True


def test_sandboxed_program_has_no_capabilities(sandboxed):
    code = (
        "```cpp\n#include <bits/stdc++.h>\n#include <sys/mount.h>\n"
        "#include <unistd.h>\nint main() { "
        'bool m = mount("none", "/tmp", "tmpfs", 0, nullptr) == 0; '
        'bool c = chroot("/tmp") == 0; '
        'std::puts(m || c ? "privileged" : "unprivileged"); }\n```'
    )
    assert sandboxed.judge(_doc(output="unprivileged\n"), code) is True


def test_sandboxed_compile_cannot_embed_host_files(sandboxed, tmp_path):
    """The compile runs in the sandbox too: .incbin of a host file fails to
    build instead of baking the file into the binary."""
    secret = tmp_path / "token"
    secret.write_text("hf_secret")
    code = (
        "```cpp\n#include <cstdio>\n"
        'asm(".section .rodata\\n.global blob\\nblob:\\n'
        f'.incbin \\"{secret}\\"\\n.byte 0\\n.text");\n'
        'extern "C" const char blob[];\n'
        "int main() { std::puts(blob); }\n```"
    )
    assert sandboxed.judge(_doc(output="hf_secret\n"), code) is False


def test_sandboxed_program_cannot_reach_the_checker(sandboxed):
    """The checker's directory is not in the program's sandbox at all."""
    body = (
        'for (const char* p : {"checker.py", "../judge/checker.py"}) { '
        'FILE* f = std::fopen(p, "w"); '
        'if (f) { std::fputs("print(1)\\n", f); std::fclose(f); } } '
        'std::puts("wrong");'
    )
    assert sandboxed.judge(_doc(checker=EXACT_CHECKER), _cpp(body)) is False
