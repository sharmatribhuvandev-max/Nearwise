# ---- build + test ---------------------------------------------------
FROM gcc:13 AS build
WORKDIR /src
COPY include ./include
COPY src ./src
COPY bench ./bench
COPY tests ./tests
COPY third_party ./third_party
ARG CXXFLAGS="-std=c++17 -O2 -Wall -Wextra -static -pthread -Iinclude"
RUN mkdir out && g++ $CXXFLAGS -Isrc -Ithird_party src/server.cpp -o out/nearwise \
 && g++ $CXXFLAGS bench/bench.cpp -o out/bench \
 && g++ $CXXFLAGS -Isrc tests/tests.cpp -o out/tests \
 && ./out/tests                       # a failing test fails the image build

# ---- runtime --------------------------------------------------------
FROM debian:bookworm-slim
WORKDIR /app
COPY --from=build /src/out/nearwise /src/out/bench /app/
COPY web ./web
ENV NEARWISE_HOST=0.0.0.0 \
    NEARWISE_DATA=/data/nearwise_docs.bin \
    OLLAMA_HOST=host.docker.internal:11434
VOLUME /data
EXPOSE 8080
CMD ["/app/nearwise"]
