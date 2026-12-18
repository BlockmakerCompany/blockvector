# ============================================================================
# BlockVector v2.0.0 — production image: FROM scratch, ONE static ELF.
#
# Stage 1 is a pure NASM + GNU ld builder (-nostdlib --gc-sections -s
# toolchain chain, zero Go, zero libc); Stage 2 ships exclusively
# /app/blockvector (the image size is informational: no test or tooling code
# is ever copied in).
#
#   docker build -t blockmaker/blockvector:2.0.0 .
# ============================================================================
# --- Stage 1: bare-metal assembler + linker ---------------------------------
FROM alpine:3.20 AS builder

RUN apk add --no-cache nasm binutils make

WORKDIR /src
COPY Makefile ./
COPY src/ ./src/
RUN make build-v2

# --- Stage 2: scratch — exclusively the single static binary -----------------
FROM scratch

COPY --from=builder /src/bin/blockvector /app/blockvector

EXPOSE 8080
ENTRYPOINT ["/app/blockvector"]
