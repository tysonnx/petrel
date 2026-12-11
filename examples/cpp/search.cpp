// using petrel from c++ through the c abi. builds against include/petrel.h and
// the shared library from `cargo build --release`; see the readme for commands.
//
// builds an hnsw index over random vectors, checks it against exact search,
// saves it, loads it back and makes sure the loaded copy answers the same way.
// iid gaussian data has no structure for the graph to exploit, so recall here
// is much lower than on real embeddings (see the readme for sift1m numbers).

#include "petrel.h"

#include <chrono>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(int rc) {
    if (rc != PETREL_OK) throw std::runtime_error(std::string("petrel: ") + petrel_last_error());
}

struct Free {
    void operator()(petrel_index* p) const { petrel_free(p); }
};
using Index = std::unique_ptr<petrel_index, Free>;

Index make(int (*ctor)(petrel_index**)) {
    petrel_index* raw = nullptr;
    check(ctor(&raw));
    return Index(raw);
}

double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main() {
    const uint32_t dim = 64, k = 10;
    const uint64_t n = 50000, nq = 500;

    std::mt19937 gen(42);
    std::normal_distribution<float> dist;
    std::vector<float> data(n * dim), queries(nq * dim);
    for (auto& v : data) v = dist(gen);
    for (auto& v : queries) v = dist(gen);

    try {
        std::printf("petrel %s, kernels: %s, threads: %u\n", petrel_version(), petrel_simd(), petrel_num_threads());

        Index hnsw = make([](petrel_index** out) { return petrel_hnsw_new(dim, PETREL_L2, 16, 200, 1, out); });
        Index flat = make([](petrel_index** out) { return petrel_flat_new(dim, PETREL_L2, out); });

        auto t = std::chrono::steady_clock::now();
        check(petrel_add(hnsw.get(), data.data(), n));
        std::printf("hnsw build: %llu vectors in %.2fs\n", (unsigned long long)petrel_len(hnsw.get()), seconds_since(t));
        check(petrel_add(flat.get(), data.data(), n));

        std::vector<float> d_exact(nq * k), d_ann(nq * k);
        std::vector<int64_t> i_exact(nq * k), i_ann(nq * k);
        check(petrel_search(flat.get(), queries.data(), nq, k, nullptr, d_exact.data(), i_exact.data()));

        for (uint32_t ef : {16u, 64u, 256u}) {
            petrel_search_params p = {ef, 0, 0};
            t = std::chrono::steady_clock::now();
            check(petrel_search(hnsw.get(), queries.data(), nq, k, &p, d_ann.data(), i_ann.data()));
            double secs = seconds_since(t);
            size_t hit = 0;
            for (uint64_t q = 0; q < nq; ++q)
                for (uint32_t a = 0; a < k; ++a)
                    for (uint32_t b = 0; b < k; ++b)
                        if (i_ann[q * k + a] == i_exact[q * k + b]) ++hit;
            std::printf("ef=%-3u recall@10 %.3f  %.0f qps\n", ef, double(hit) / double(nq * k), nq / secs);
        }

        check(petrel_save(hnsw.get(), "example.petrel"));
        petrel_index* raw = nullptr;
        check(petrel_load("example.petrel", &raw));
        Index loaded(raw);
        std::remove("example.petrel");

        petrel_search_params p = {64, 0, 0};
        std::vector<float> d2(nq * k);
        std::vector<int64_t> i2(nq * k);
        check(petrel_search(hnsw.get(), queries.data(), nq, k, &p, d_ann.data(), i_ann.data()));
        check(petrel_search(loaded.get(), queries.data(), nq, k, &p, d2.data(), i2.data()));
        if (i2 != i_ann) throw std::runtime_error("loaded index disagrees with the original");
        std::printf("save/load roundtrip ok\n");

        // errors come back as codes plus a message, never as a crash.
        petrel_index* bad = nullptr;
        int rc = petrel_ivfpq_new(dim, PETREL_L2, 16, 7, 0, 0, &bad);
        std::printf("expected error %d: %s\n", rc, petrel_last_error());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
