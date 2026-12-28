# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Opt-in extension of #5811. Put its scripts/staging directory on PYTHONPATH."""

import json
import os
import signal
import subprocess
import sys

from fixtures import GEN, check, expect, request_local, wait_for
from run import Live, options


class Recovery(Live):
    def config(self, dc, endpoints, admin):
        path = super().config(dc, endpoints, admin)
        replay = {
            "enabled": True,
            "initial_backoff": "1s",
            "admin_listen": f"127.0.0.1:{self.pb}",
            "idempotent_paths": [GEN],
        }
        with path.open("a") as out:
            out.write("\ndlq_replay: " + json.dumps(replay) + "\n")
        return path

    def command(self, *args):
        return [self.bin, "dlq", "-c", str(self.ca), *args]

    def query(self, *args):
        return json.loads(subprocess.check_output(self.command(*args), timeout=12))

    def exercise(self, automatic):
        tag = "automatic" if automatic else "manual"
        rid, _ = self.submit(tag, path=GEN, sequence=[503, 503, 202], want=503)

        def recorded():
            chain = self.query("inspect", "--id", rid)
            return isinstance(chain, list) and "failure" in chain[0]

        wait_for(lambda: (self.work / "journal" / rid).exists(), "journal created")
        wait_for(recorded, "DLQ acknowledged", 12)
        if not automatic:
            args = ["replay", "--id", rid]
            check(self.query(*args, "--dry-run")["decision"] == "eligible", "dry run")
            check(len(self.calls(tag)) == 2, "dry run dispatched")
            decision = self.query(*args)["decision"]
            check("published" in decision, "publish")
            duplicate = self.query(*args)["decision"]
            check(duplicate == {"duplicate": decision["published"]}, "duplicate")

        def recovered():
            result = self.query("inspect", "--id", rid)[-1]
            return result.get("job_id") == "A-" + tag

        wait_for(recovered, "job ID recovered", 20)
        expect(request_local(self.nodes[0].server_port, "/v1/jobs/A-" + tag), 200)
        check(len(self.calls(tag)) == 3, "unexpected dispatch count")
        self.dump("replay", {"scenario": tag, "id": rid, "status": "PASS"})


def main():
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    run = Recovery(options(["dlq", *sys.argv[1:]]))
    try:
        run.setup()
        if run.a.run:
            run.exercise(False)
            with (run.work / "worker.log").open("ab") as log:
                worker = subprocess.Popen(run.command("worker"), stderr=log, stdout=log)
                try:
                    run.exercise(True)
                    check(worker.poll() is None, "worker stopped")
                    (run.work / "worker.metrics").write_text(run.metrics(run.pb))
                finally:
                    worker.terminate()
                    try:
                        worker.wait(timeout=12)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.wait()
    finally:
        run.finish()


if __name__ == "__main__":
    main()
