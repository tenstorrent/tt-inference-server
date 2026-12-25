# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# Build context: this directory (request-portal/).
#
#   docker build -t tt-request-portal .                                  # the portal: pick the mode at run time
#   docker build --target sender    -t tt-request-portal-sender .        # the same binary, `sender` by default
#   docker build --target processor -t tt-request-portal-processor .     # the same binary, `processor` by default
#   docker build --target mock-inference -t tt-request-portal-mock .     # a stand-in inference server (demos, benchmarks)
#
#   docker run --rm -p 8090:8090 -e REQUEST_PORTAL_KAFKA_BROKERS=redpanda:9092 \
#     tt-request-portal sender
#   docker run --rm -e REQUEST_PORTAL_KAFKA_BROKERS=redpanda:9092 \
#     -e MEDIA_SERVER_URL=http://tt-media-server:8000 tt-request-portal processor
#
# `docker compose up` (docker-compose.yml) runs the whole thing against Redpanda.
#
# Do not publish the admin ports (9902 sender, 9903 processor): they are
# unauthenticated.

FROM rust:1.96.1-bookworm AS build
WORKDIR /src
# librdkafka is built from source (it needs cmake) and linked statically with
# OpenSSL, zlib and zstd, so the runtime image needs nothing but libc.
RUN apt-get update \
 && apt-get install -y --no-install-recommends cmake \
 && rm -rf /var/lib/apt/lists/*
# rust-toolchain.toml is deliberately not copied: the image already pins 1.96.1,
# and the file would make rustup fetch rustfmt/clippy for nothing.
COPY Cargo.toml Cargo.lock ./
# Dependencies first, against stub sources, so that changing the code does not
# rebuild librdkafka (minutes) every time.
RUN mkdir -p src examples \
 && echo 'fn main() {}' > src/main.rs \
 && touch src/lib.rs \
 && echo 'fn main() {}' > examples/mock_inference.rs \
 && cargo build --release --locked --bin request-portal --example mock_inference
COPY src ./src
COPY examples ./examples
# The stub build is newer than the copied files; make cargo see them as changed.
RUN touch src/main.rs src/lib.rs examples/mock_inference.rs \
 && cargo build --release --locked --bin request-portal --example mock_inference \
 && strip target/release/request-portal target/release/examples/mock_inference

# ---------------------------------------------------------------------------
# The portal. `sender` and `processor` are the same image with a default mode.
FROM debian:bookworm-slim AS base
# ca-certificates: Kafka over TLS to a broker with a publicly signed certificate
# (librdkafka reads the system store). https inference servers use compiled-in
# roots and do not need it. Not --system: with an explicit uid above 999 useradd
# warns about it.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin portal
COPY --from=build /src/target/release/request-portal /usr/local/bin/request-portal
COPY config /etc/request-portal
USER 10001
ENV REQUEST_PORTAL_CONFIG=/etc/request-portal/request-portal.yml
ENTRYPOINT ["request-portal"]

FROM base AS sender
EXPOSE 8090 9902
CMD ["sender"]

FROM base AS processor
EXPOSE 9903
CMD ["processor"]

# ---------------------------------------------------------------------------
# A stand-in inference server: any POST answers after --delay-ms with a JSON
# body of --response-bytes. For `docker compose up` and for benchmarks.
FROM debian:bookworm-slim AS mock-inference
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin mock
COPY --from=build /src/target/release/examples/mock_inference /usr/local/bin/mock-inference
USER 10001
EXPOSE 18000
ENTRYPOINT ["mock-inference"]
CMD ["--listen", "0.0.0.0:18000", "--delay-ms", "200", "--response-bytes", "2048"]

# ---------------------------------------------------------------------------
# Last, so that a plain `docker build .` produces the portal image.
FROM base AS runtime
CMD ["--help"]
