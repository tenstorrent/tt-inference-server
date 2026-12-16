# Qwen4 video eval tasks (script evals)

Two Qwen4-35B-A3B release eval tasks that run a client script against the release's own server:

| task | entry | set | rule (graded by tt-inference-server from `result.json`) |
|---|---|---|---|
| `videomme_short_card` | `videomme.sh` | Video-MME short, 234 questions / 78 videos (lmms-lab/Video-MME @ ead1408f, chunks 01-05), model-card sampling | PASS if correct >= floor(n * 0.855 * (1 - 0.05)) (190/234) and errors = empty = truncated = server 5xx = 0. Reference 0.855: TT measured (RC2.1 gate, 234 q, card sampling) |
| `vgi_public` | `vgi.sh` | VGI-Bench public, 439 questions / 315 downscaled videos (dataset v1.0.1, harness Seldon-Foundation/VGIBench c7b4dc35) | same rule with ref 0.433 (provisional: mean of 3 TT full-439 runs on the RC2.1 row), tolerance 0.10 (171/439); report-only in RC2.2 |

Env contract, exit codes and caching: `common.sh`. Each entry writes `OUT_DIR/result.json`
(`task n correct accuracy errors empty truncated http_5xx started_at finished_at report_md details`) and a markdown
report (`videomme_report.md` / `vgi_report.md`). `LIMIT=N` runs N questions for smoke tests (Video-MME: the first N of its seeded shuffle; VGI: N evenly spaced over the family-grouped file).

Provenance: ported from the agentic-models Qwen4 release CI (`ci/video/`, commit bb347492; clients by workstreams
V2 (video evals) and R (CI hooks)). Changes from there: no re-serve (the release server is used as it is), the env
contract above, `LIMIT` (`vgi_stream_run.py --limit`), `video_report.py` writes `result.json` with n = questions asked
and leaves the verdict to tt-inference-server; the clients, sha256 lists, references and rules are unchanged.
