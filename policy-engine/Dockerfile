# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# Build context: this directory (policy-engine/).
#   docker build -t tt-policy-engine .
#   docker run --rm --network dynamo-net -p 8081:8080 \
#     -e MEDIA_SERVER_URL=http://tt-media-server:8000 \
#     -e DYNAMO_FRONTEND_URL=http://dynamo-frontend:8000 \
#     tt-policy-engine
# (dynamo-net is the network dynamo_frontend/deploy.sh creates, and that script
# publishes the Dynamo frontend on host port 8080, hence 8081 here.)
#
# Do not publish the admin port (9901): it is unauthenticated.
# NOTE: `docker build` itself has not been run (there is no Docker on the
# development host). The build and run steps were replayed in the
# rust:1.96.1-bookworm and debian:bookworm-slim root filesystems.

FROM rust:1.96.1-bookworm AS build
WORKDIR /src
# rust-toolchain.toml is deliberately not copied: the image already pins 1.96.1,
# and the file would make rustup fetch rustfmt/clippy for nothing.
COPY Cargo.toml Cargo.lock ./
# Cargo parses the whole manifest, so the declared bench must exist even though
# only the binary is built. Examples are auto-discovered, so they are not needed.
COPY src ./src
COPY benches ./benches
RUN cargo build --release --locked --bin policy-engine \
 && strip target/release/policy-engine

FROM debian:bookworm-slim
# TLS roots are compiled in (webpki-roots), so no ca-certificates are needed.
# Not --system: with an explicit uid above 999 useradd warns about it.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin policy
COPY --from=build /src/target/release/policy-engine /usr/local/bin/policy-engine
COPY config /etc/policy-engine
USER 10001
ENV POLICY_ENGINE_CONFIG=/etc/policy-engine/policy-engine.yml \
    POLICY_ENGINE_LISTEN=0.0.0.0:8080 \
    POLICY_ENGINE_ADMIN_LISTEN=0.0.0.0:9901
EXPOSE 8080 9901
ENTRYPOINT ["policy-engine"]
CMD ["run"]
