# Builds the core library and runs its tests.
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates cmake g++ ninja-build libopencv-core-dev libopencv-imgproc-dev \
      libopencv-imgcodecs-dev nlohmann-json3-dev catch2 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN cmake -S . -B build -G Ninja && cmake --build build
RUN ctest --test-dir build --output-on-failure -j 4
