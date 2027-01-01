# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""metadata.served_model_dir_builder for Neutrino-2: ``python -m utils.neutrino2_served_dir OUT``.

vLLM's transformers does not know the model type, so OUT gets the small config.json of the tt-metal port
($TT_METAL_HOME/models/demos/inkling2_mini/vllm) and links to the tokenizer files in $MODEL_SNAPSHOT.
"""

import os
import sys
from pathlib import Path

FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)


def main():
    out, src = Path(sys.argv[1]), Path(os.environ["MODEL_SNAPSHOT"]).resolve()
    config = (
        Path(os.environ["TT_METAL_HOME"])
        / "models/demos/inkling2_mini/vllm/config.json"
    )
    missing = [n for n in FILES if not (src / n).is_file()]
    if missing:
        raise SystemExit(f"{src} has no {missing}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(config.read_text())
    for n in FILES:
        (out / n).unlink(missing_ok=True)
        (out / n).symlink_to(src / n)


if __name__ == "__main__":
    main()
