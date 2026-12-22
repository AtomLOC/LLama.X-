/* Minimal stand-ins for the ggml runtime symbols that ggml-quants.c references
 * but the dequantize_row_* calls in ggml_oracle.c never reach. Linked with
 * ggml_oracle.c and ggml-quants.o; see tools/fetch_ggml_reference.sh. */
#include "ggml.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

void ggml_abort(const char *file, int line, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "ggml_abort %s:%d: ", file, line);
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    abort();
}

size_t ggml_row_size(enum ggml_type type, int64_t ne) { (void)type; return (size_t)ne * 4; }
const char *ggml_type_name(enum ggml_type type) { (void)type; return "stub"; }
size_t ggml_type_size(enum ggml_type type) { (void)type; return 0; }
