#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    dump_dynamic_noc_counters.py

Description:
    Read-only. For every Tensix core of every device, reads the NOC status counters of both NOCs and the
    dynamic-NOC software counters of both data-movement RISCs (dm0 = BRISC, dm1 = NCRISC; MEM_NOC_COUNTER_BASE
    in L1) and prints hw, dm0, dm1 and hw - (dm0 + dm1) per counter. In dynamic NOC mode a barrier waits for
    hw == dm0 + dm1, so on a core stuck in a barrier the sign of the difference says whether an ack is missing
    (hw < sum) or extra (hw > sum). check_noc_status skips cores in dynamic NOC mode; this fills that gap.
    Branch-only diagnostic for the Qwen4 P300 hang investigation (run after the standard tt-triage).

Owner:
    vkovacevic
"""

import os
import re
import sys

_TT_METAL_HOME = os.getenv("TT_METAL_HOME", "/home/container_app_user/tt-metal")
_TRIAGE_DIR = os.path.join(_TT_METAL_HOME, "tools", "triage")
if _TRIAGE_DIR not in sys.path:
    sys.path.insert(0, _TRIAGE_DIR)

from run_checks import run as get_run_checks  # noqa: E402
from triage import ScriptConfig, run_script  # noqa: E402
from ttexalens.context import Context, NocId  # noqa: E402
from ttexalens.tt_exalens_lib import read_register, read_word_from_device  # noqa: E402

script_config = ScriptConfig(
    depends=["run_checks"],
)

# NocBarrierType order and layout from noc_nonblocking_api.h (tt-metal 57d4ca8d9):
# struct NocBarrierCounter { noc[2] { risc[2] { barrier[5] (uint32) } } } at MEM_NOC_COUNTER_BASE (80 bytes).
COUNTERS = (
    ("READS_NUM_ISSUED", "NIU_MST_RD_RESP_RECEIVED"),
    ("NONPOSTED_WRITES_NUM_ISSUED", "NIU_MST_NONPOSTED_WR_REQ_SENT"),
    ("NONPOSTED_WRITES_ACKED", "NIU_MST_WR_ACK_RECEIVED"),
    ("NONPOSTED_ATOMICS_ACKED", "NIU_MST_ATOMIC_RESP_RECEIVED"),
    ("POSTED_WRITES_NUM_ISSUED", "NIU_MST_POSTED_WR_REQ_SENT"),
)
NUM_TYPES = len(COUNTERS)
NUM_RISCS = 2
FALLBACK_BASE = 0x8830  # MEM_NOC_COUNTER_BASE on Blackhole at tt-metal 57d4ca8d9 (gcc -E of dev_mem_map.h)


def mem_noc_counter_base() -> tuple[int, str]:
    """Evaluate MEM_NOC_COUNTER_BASE from the image's Blackhole dev_mem_map.h; fall back to the known value."""
    path = os.path.join(
        _TT_METAL_HOME,
        "tt_metal",
        "hw",
        "inc",
        "internal",
        "tt-1xx",
        "blackhole",
        "dev_mem_map.h",
    )
    try:
        defines: dict[str, str] = {}
        with open(path) as f:
            for line in f:
                m = re.match(r"\s*#define\s+(MEM_[A-Z0-9_]+)\s+(.+)", line)
                if m:
                    defines[m.group(1)] = re.sub(
                        r"//.*|/\*.*?\*/", "", m.group(2)
                    ).strip()

        def resolve(name: str, depth: int = 0) -> int:
            if depth > 50:
                raise ValueError("macro recursion")
            expr = re.sub(
                r"\b(MEM_[A-Z0-9_]+)\b",
                lambda mm: f"({resolve(mm.group(1), depth + 1)})",
                defines[name],
            )
            if not re.fullmatch(r"[0-9xXa-fA-F\s()+\-*/&|~<>u]*", expr):
                raise ValueError(f"unexpected token in {name}: {expr}")
            return int(eval(expr.replace("u", "")))  # arithmetic only, checked above

        return resolve("MEM_NOC_COUNTER_BASE"), path
    except Exception as e:  # keep going with the value checked for this image
        return FALLBACK_BASE, f"fallback ({e})"


def read_core(location, base: int) -> list[str]:
    try:  # noc0 "x-y" plus logical (x,y), as tt-triage prints them
        name = f"{location.to_str('noc0')} logical {location.to('logical')[0]}"
    except Exception:
        name = str(location)
    dev = getattr(location.device, "id", "?")
    lines = []
    for noc in (NocId.NOC0, NocId.NOC1):
        cells = []
        flag = ""
        for t, (cname, reg) in enumerate(COUNTERS):
            hw = read_register(location=location, register=reg, noc_id=noc)
            sw = [
                read_word_from_device(
                    location,
                    base
                    + noc.value * NUM_RISCS * NUM_TYPES * 4
                    + r * NUM_TYPES * 4
                    + t * 4,
                )
                for r in range(NUM_RISCS)
            ]
            diff = (hw - sw[0] - sw[1] + 2**31) % 2**32 - 2**31
            if diff != 0:
                flag = " MISMATCH"
            cells.append(f"{cname}: hw={hw} dm0={sw[0]} dm1={sw[1]} hw-sum={diff:+d}")
        lines.append(f"dev {dev} core {name} {noc.name}{flag} | " + " | ".join(cells))
    return lines


def run(args, context: Context):
    base, source = mem_noc_counter_base()
    print(
        f"dump_dynamic_noc_counters: MEM_NOC_COUNTER_BASE=0x{base:x} ({source})",
        flush=True,
    )
    run_checks = get_run_checks(args, context)
    out: list[str] = []

    def check(location):
        try:
            out.extend(read_core(location, base))
        except Exception as e:
            if type(e).__name__ == "TimeoutDeviceRegisterError":
                raise
            out.append(f"core {location}: read failed: {e}")

    run_checks.run_per_block_check(check, block_filter="tensix")
    mismatches = [line for line in out if " MISMATCH " in line]
    print(
        f"dump_dynamic_noc_counters: {len(out)} rows, {len(mismatches)} with a mismatch",
        flush=True,
    )
    for line in mismatches:
        print(line, flush=True)
    print("dump_dynamic_noc_counters: all rows", flush=True)
    for line in out:
        print(line, flush=True)


if __name__ == "__main__":
    run_script()
