# Builds the core library and runs the C++ and Python tests.
FROM ghcr.io/astral-sh/uv:0.14 AS uv

FROM ubuntu:24.04
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates cmake g++ ninja-build libopencv-dev nlohmann-json3-dev catch2 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN cmake -S . -B build -G Ninja && cmake --build build
RUN ctest --test-dir build --output-on-failure -j 4
RUN uv sync --locked -p 3.12 && uv run ruff check . && uv run ruff format --check . && uv run pytest -q
