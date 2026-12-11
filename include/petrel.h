/* petrel c abi.
 *
 * every function that can fail returns PETREL_OK (0) or an error code, and
 * leaves a message for petrel_last_error() on the calling thread.
 *
 * data is row-major float32: n rows of dim floats. ids are assigned in insertion
 * order starting at 0. search writes nq * k scores and ids; missing results get
 * id -1. scores are squared l2 for PETREL_L2 and similarity for ip / cosine,
 * so "best first" means ascending for l2 and descending otherwise.
 *
 * threading: searches on the same index can run concurrently from many
 * threads. add, train and free need exclusive access. each call also
 * parallelizes internally; see petrel_set_num_threads.
 */
#ifndef PETREL_H
#define PETREL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct petrel_index petrel_index;

enum {
    PETREL_OK = 0,
    PETREL_ERR_ARG = 1,
    PETREL_ERR_NOT_TRAINED = 2,
    PETREL_ERR_IO = 3,
    PETREL_ERR_FORMAT = 4,
    PETREL_ERR_PANIC = 5
};

enum { PETREL_L2 = 0, PETREL_IP = 1, PETREL_COSINE = 2 };

enum { PETREL_FLAT = 1, PETREL_HNSW = 2, PETREL_IVFPQ = 3 };

typedef struct {
    uint32_t ef;     /* hnsw: candidate list size, clamped up to k */
    uint32_t nprobe; /* ivf-pq: cells to scan */
    uint32_t rerank; /* ivf-pq: exact re-score of k * rerank candidates, 0 = off */
} petrel_search_params;

int petrel_flat_new(uint32_t dim, int metric, petrel_index **out);
int petrel_hnsw_new(uint32_t dim, int metric, uint32_t m, uint32_t ef_construction, uint64_t seed,
                    petrel_index **out);
/* dim must be divisible by m. keep_vectors != 0 stores raw vectors for rerank. */
int petrel_ivfpq_new(uint32_t dim, int metric, uint32_t nlist, uint32_t m, int keep_vectors, uint64_t seed,
                     petrel_index **out);
void petrel_free(petrel_index *ix); /* null is fine */

/* only ivf-pq needs it; others accept and ignore it. */
int petrel_train(petrel_index *ix, const float *x, uint64_t n);
int petrel_add(petrel_index *ix, const float *x, uint64_t n);
/* params may be null for defaults (ef 64, nprobe 16, rerank 0). */
int petrel_search(const petrel_index *ix, const float *q, uint64_t nq, uint32_t k,
                  const petrel_search_params *params, float *dist_out, int64_t *ids_out);

int petrel_save(const petrel_index *ix, const char *path); /* utf-8 path */
int petrel_load(const char *path, petrel_index **out);

uint64_t petrel_len(const petrel_index *ix);
uint32_t petrel_dim(const petrel_index *ix);
int petrel_metric(const petrel_index *ix);
int petrel_kind(const petrel_index *ix);
int petrel_is_trained(const petrel_index *ix);
uint64_t petrel_memory_bytes(const petrel_index *ix);

void petrel_set_num_threads(uint32_t n); /* 0 = all cores, the default */
uint32_t petrel_num_threads(void);

/* valid until the next failing call on the same thread. */
const char *petrel_last_error(void);
const char *petrel_version(void);
const char *petrel_simd(void); /* "avx2+fma" or "scalar" */

#ifdef __cplusplus
}
#endif

#endif
