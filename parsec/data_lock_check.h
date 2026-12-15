#ifndef PARSEC_DATA_LOCK_CHECK_H_HAS_BEEN_INCLUDED
#define PARSEC_DATA_LOCK_CHECK_H_HAS_BEEN_INCLUDED

/* included by data_internal.h with PARSEC_DEBUG_DATA_LOCKS */

#include <stdio.h>
#include <stdlib.h>

/**
 * DEBUG: lock and unlock a parsec_data_t, checking that it is still alive. A live data has a
 * reference; once freed, its reference count stays 0 until the storage is reused, and in a
 * free-list its lock overlaps the link to the next free object (parsec_list_item_t::list_next),
 * so locking it corrupts the free-list. Aborts with the call site instead.
 */
static inline void parsec_data_check_alive(parsec_data_t *data, const char *what, const char *file, int line)
{
    const int32_t refs = data->super.obj_reference_count;
    if( refs <= 0 ) {
        fprintf(stderr, "PaRSEC: %s of freed data %p (references %d, owner %d, nb_elts %zu) at %s:%d\n",
                what, (void*)data, (int)refs, (int)data->owner_device, (size_t)data->nb_elts, file, line);
        fflush(stderr);
        abort();
    }
}
static inline void parsec_data_lock_checked(parsec_data_t *data, const char *file, int line)
{
    parsec_data_check_alive(data, "lock", file, line);
    parsec_atomic_lock(&data->lock);
}
static inline int parsec_data_trylock_checked(parsec_data_t *data, const char *file, int line)
{
    parsec_data_check_alive(data, "trylock", file, line);
    return parsec_atomic_trylock(&data->lock);
}
static inline void parsec_data_unlock_checked(parsec_data_t *data, const char *file, int line)
{
    parsec_data_check_alive(data, "unlock", file, line);
    parsec_atomic_unlock(&data->lock);
}
#define PARSEC_DATA_LOCK(DATA)    parsec_data_lock_checked((DATA), __FILE__, __LINE__)
#define PARSEC_DATA_TRYLOCK(DATA) parsec_data_trylock_checked((DATA), __FILE__, __LINE__)
#define PARSEC_DATA_UNLOCK(DATA)  parsec_data_unlock_checked((DATA), __FILE__, __LINE__)

#endif  /* PARSEC_DATA_LOCK_CHECK_H_HAS_BEEN_INCLUDED */
