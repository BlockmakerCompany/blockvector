/**
 * BlockVector v2.0.0 - Story 6.2 guard-paged HTTP/JSON FSM fuzz target.
 *
 * Links the real Assembly parsers (no mocks) and feeds every input through
 * them twice inside mmap'd buffers that are flush against a PROT_NONE page:
 * once at the start (underflow trap) and once at the end (overflow trap).
 * Any single-byte out-of-bounds access faults immediately. The same entry
 * point is usable as an LLVMFuzzerTestOneInput target; the standalone main
 * below drives deterministic mutations over tests/v2/fuzz/corpus.
 *
 * Build & run (foreground, no daemon):
 *   make fuzz-smoke FUZZ_ITERS=100000
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define PAGE 4096UL
#define MAX_INPUT 65536UL
#define MAX_CORPUS 64

/* Assembly entry points under test (real objects, no mocks). */
extern uint64_t find_header_end(const uint8_t *buf, uint64_t len);
extern int64_t parse_content_length(const uint8_t *buf, uint64_t hdr_end);
extern uint32_t http_validate_request(const uint8_t *buf, uint64_t hdr_end);
extern uint32_t path_classify(const uint8_t *req, uint64_t len);
extern uint32_t trace_validate(const uint8_t *value);
extern uint64_t parse_and_quantize_search(const uint8_t *body, uint64_t len);
extern uint64_t parse_upsert_vector(const uint8_t *body, uint64_t len);

/* Global owned by the boot translation unit; the FSM scratch buffers are
 * defined (and sized) by their own Assembly objects. */
uint64_t cfg_dimensions = 32;

static uint8_t *guarded_copy(const uint8_t *src, size_t n, uint8_t **out,
                             int at_end) {
    size_t span = n + 2 * PAGE;
    size_t need = (span + PAGE - 1) & ~(PAGE - 1);
    uint8_t *base = mmap(NULL, need, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) {
        perror("mmap");
        exit(2);
    }
    if (mprotect(base, PAGE, PROT_NONE) ||
        mprotect(base + need - PAGE, PAGE, PROT_NONE)) {
        perror("mprotect");
        exit(2);
    }
    uint8_t *data = at_end ? base + need - PAGE - n : base + PAGE;
    if (n)
        memcpy(data, src, n);
    *out = data;
    return base;
}

static void drive(const uint8_t *p, size_t n) {
    uint8_t *buf;
    uint8_t *base = guarded_copy(p, n, &buf, 1);
    if (n) {
        uint64_t hdr = find_header_end(buf, n);
        if (hdr != UINT64_MAX && hdr <= n)
            (void)parse_content_length(buf, hdr);
        (void)http_validate_request(buf, n);
        (void)path_classify(buf, n);
    }
    if (n >= 55)
        (void)trace_validate(buf);
    (void)parse_and_quantize_search(buf, n);
    (void)parse_upsert_vector(buf, n);
    munmap(base, (n + 2 * PAGE + PAGE - 1) & ~(PAGE - 1));

    base = guarded_copy(p, n, &buf, 0);
    if (n) {
        uint64_t hdr = find_header_end(buf, n);
        if (hdr != UINT64_MAX && hdr <= n)
            (void)parse_content_length(buf, hdr);
        (void)http_validate_request(buf, n);
        (void)path_classify(buf, n);
    }
    if (n >= 55)
        (void)trace_validate(buf);
    (void)parse_and_quantize_search(buf, n);
    (void)parse_upsert_vector(buf, n);
    munmap(base, (n + 2 * PAGE + PAGE - 1) & ~(PAGE - 1));
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 2 || size > MAX_INPUT)
        return 0;
    drive(data, size);
    return 0;
}

#ifndef FUZZ_STANDALONE
/* libFuzzer/AFL++ provide main(). */
#else
static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint32_t rnd(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 16);
}

int main(int argc, char **argv) {
    uint8_t corpus[MAX_CORPUS][MAX_INPUT];
    size_t corpus_len[MAX_CORPUS];
    int ncorpus = 0;
    uint64_t runs = 100000;
    for (int i = 1; i < argc; i++) {
        if (!strncmp(argv[i], "-runs=", 6)) {
            runs = strtoull(argv[i] + 6, NULL, 10);
        } else if (ncorpus < MAX_CORPUS) {
            FILE *f = fopen(argv[i], "rb");
            if (!f) { perror(argv[i]); return 2; }
            corpus_len[ncorpus] = fread(corpus[ncorpus], 1, MAX_INPUT, f);
            fclose(f);
            ncorpus++;
        }
    }
    if (!ncorpus) {
        fprintf(stderr, "usage: %s [-runs=N] corpus-file...\n", argv[0]);
        return 2;
    }
    uint8_t mut[MAX_INPUT];
    for (uint64_t it = 0; it < runs; it++) {
        int c = (int)(rnd() % (uint32_t)ncorpus);
        size_t len = corpus_len[c];
        memcpy(mut, corpus[c], len);
        int ops = 1 + (int)(rnd() % 8);
        for (int o = 0; o < ops && len; o++) {
            size_t pos = rnd() % len;
            switch (rnd() % 5) {
            case 0: mut[pos] ^= (uint8_t)(1u << (rnd() % 8)); break;
            case 1: mut[pos] = (uint8_t)rnd(); break;
            case 2:
                if (len < MAX_INPUT) {
                    memmove(mut + pos + 1, mut + pos, len - pos);
                    mut[pos] = (uint8_t)rnd();
                    len++;
                }
                break;
            case 3:
                memmove(mut + pos, mut + pos + 1, len - pos - 1);
                len--;
                break;
            default: {
                size_t other = rnd() % len;
                uint8_t t = mut[pos]; mut[pos] = mut[other]; mut[other] = t;
            }
            }
        }
        LLVMFuzzerTestOneInput(mut, len);
    }
    printf("FUZZ PASS: %llu guard-paged iterations, 0 crashes\n",
           (unsigned long long)runs);
    return 0;
}
#endif
