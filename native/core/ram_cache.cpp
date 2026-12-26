// Entry points for testing ram_cache.h. Engines use the header.
#include "ram_cache.h"

#include <cstdint>
#include <vector>

struct torsion_ram_cache {
    torsion::RamCache cache;
    std::vector<uint32_t> uses;  // by expert
};

extern "C" {

// A cache for experts 0 to n_experts - 1, with n_places empty places that hold bytes[p] each.
torsion_ram_cache* torsion_ram_cache_create(int32_t n_experts, const uint64_t* bytes, int32_t n_places) {
    auto* c = new torsion_ram_cache;
    c->cache.place_of.assign(static_cast<size_t>(n_experts), -1);
    c->cache.places.resize(static_cast<size_t>(n_places));
    c->uses.assign(static_cast<size_t>(n_experts), 0);
    for (int32_t p = 0; p < n_places; ++p) {
        c->cache.places[p].bytes = bytes[p];
        c->cache.places[p].at = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(p) + 1);  // never read through
    }
    return c;
}

void torsion_ram_cache_destroy(torsion_ram_cache* c) { delete c; }

void torsion_ram_cache_fill(torsion_ram_cache* c, int32_t p, int32_t expert, uint64_t tick) {
    c->cache.fill(p, static_cast<size_t>(expert), tick);
}

void torsion_ram_cache_empty(torsion_ram_cache* c, int32_t p) { c->cache.empty(p); }

void torsion_ram_cache_begin_part(torsion_ram_cache* c, int32_t p) { c->cache.begin_part(p); }

void torsion_ram_cache_refuse_part(torsion_ram_cache* c, int32_t p) { c->cache.refuse_part(p); }

int32_t torsion_ram_cache_end_part(torsion_ram_cache* c, int32_t p, int32_t ok) {
    return c->cache.end_part(p, ok ? TORSION_OK : TORSION_ERR_IO);
}

void torsion_ram_cache_drop_reads(torsion_ram_cache* c) { c->cache.drop_reads(); }

void torsion_ram_cache_set_uses(torsion_ram_cache* c, int32_t expert, uint32_t n) { c->uses[expert] = n; }

void torsion_ram_cache_set_copying(torsion_ram_cache* c, int32_t p, int32_t copying) {
    c->cache.places[p].copying = copying != 0;
}

void torsion_ram_cache_set_wanted_by(torsion_ram_cache* c, int32_t p, uint64_t layer) {
    c->cache.places[p].wanted_by = layer;
}

int32_t torsion_ram_cache_can_read_ahead(const torsion_ram_cache* c) { return c->cache.can_read_ahead(); }

// The place where the expert is found, -1 = none.
int32_t torsion_ram_cache_find(const torsion_ram_cache* c, int32_t expert) {
    const uint8_t* at = c->cache.find(static_cast<size_t>(expert));
    return at ? static_cast<int32_t>(reinterpret_cast<uintptr_t>(at) - 1) : -1;
}

int32_t torsion_ram_cache_reading(const torsion_ram_cache* c, int32_t expert) {
    return c->cache.reading(static_cast<size_t>(expert));
}

int32_t torsion_ram_cache_coldest_place(const torsion_ram_cache* c, uint64_t bytes, uint64_t protect, uint64_t layer) {
    return c->cache.coldest_place(bytes, protect, layer, c->uses);
}

}  // extern "C"
