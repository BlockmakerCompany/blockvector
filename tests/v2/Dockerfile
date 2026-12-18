# BlockVector v2.0.0 — test harness image
# Runs the v2 test suite inside Docker, as mandated by tests/v2/run_v2_tests.sh.
FROM alpine:3.20

RUN apk add --no-cache nasm binutils strace python3 py3-yaml bash make gcc \
    musl-dev compiler-rt util-linux gnupg

WORKDIR /repo
# Alpine's gcc ships no libasan/libubsan; guard pages are the primary oracle,
# so the container build uses the same target without sanitizer runtimes.
ENV FUZZ_CFLAGS="-O1 -g -fno-omit-frame-pointer"
COPY . .

RUN make build-v2

CMD ["bash", "tests/v2/run_v2_tests.sh"]
