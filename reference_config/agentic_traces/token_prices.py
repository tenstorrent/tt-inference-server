# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""List prices used to put a dollar value on an agentic trace replay.

Keyed by the HF repo the replay records as ``model_id``. Prices are USD per 1M
tokens: uncached input, cached input (prefix-cache hit) and output. A model
without an entry gets no cost section.
"""

from typing import Dict, NamedTuple, Optional


class TokenPrices(NamedTuple):
    input_per_mtok: float
    cached_input_per_mtok: float
    output_per_mtok: float
    source: str


TOKEN_PRICES: Dict[str, TokenPrices] = {
    # OpenRouter median list prices for 35B-A3B-class models (coordinator, R20).
    "Qwen/Qwen4-35B-A3B": TokenPrices(0.06, 0.003, 0.36, "OpenRouter medians (R20)"),
}


def token_prices_for(model_id: Optional[str]) -> Optional[TokenPrices]:
    return TOKEN_PRICES.get(model_id or "")
