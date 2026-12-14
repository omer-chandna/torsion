// Internal: thread-local error message behind torsion_last_error().
#ifndef TORSION_CORE_ERROR_H
#define TORSION_CORE_ERROR_H

#include <exception>
#include <new>

#include "torsion/engine.h"

// Records a printf-style message for this thread and returns `status`.
torsion_status torsion_fail(torsion_status status, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

// Runs `fn` (returning torsion_status), mapping C++ exceptions to status codes.
template <class F>
torsion_status torsion_guard(F &&fn) {
    try {
        return fn();
    } catch (const std::bad_alloc &) {
        return torsion_fail(TORSION_ERR_OOM, "out of host memory");
    } catch (const std::exception &e) {
        return torsion_fail(TORSION_ERR_INVALID, "%s", e.what());
    } catch (...) {
        return torsion_fail(TORSION_ERR_INVALID, "unknown native error");
    }
}

#endif
