/*
 * Copyright (c) 2012-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#ifndef _ZONE_MALLOC_H_
#define _ZONE_MALLOC_H_

#include "parsec/parsec_config.h"
#include "parsec/sys/atomic.h"

#include "parsec/class/parsec_rbtree.h"
#include "parsec/class/lifo.h"

#include <stdlib.h>
#include <assert.h>

BEGIN_C_DECLS

#define SEGMENT_EMPTY      1
#define SEGMENT_FULL       2
#define SEGMENT_UNDEFINED  3
#define SEGMENT_FREEING    4  /* released by zone_free(), not yet merged into the free segments */
#define SEGMENT_MERGED     5  /* free, merged while draining released segments, not yet in a chunk list */

typedef struct segment {
    parsec_list_item_t super;
    int32_t status; /* One of the SEGMENT_* states */
    int nb_units;   /* Number of units on this segment */
    int nb_prev;    /* Number of units on the segment before */
} segment_t;

typedef struct zone_malloc_s {
    char      *base;                 /* Base pointer              */
    segment_t *segments;             /* Array of segments */
    size_t     unit_size;            /* Basic Unit                */
    int        max_segment;          /* Maximum number of segment */
    int        next_tid;             /* Next TID to look at for a malloc */
    parsec_atomic_lock_t lock;
    parsec_rbtree_t rbtree;          /* RB tree tracking chunks of free segments */
    parsec_lifo_t rbtree_free_list;
    parsec_lifo_t pending_free;      /* Segments released without holding the lock */
    int64_t   units_in_use;          /* Units allocated and not yet merged back (under lock) */
    int64_t   units_peak;            /* Highest units_in_use since the last zone_peak_in_use() reset */
} zone_malloc_t;


/**
 * Define a memory allocator starting from base_ptr, with a length of
 * _max_segment * _unit_size bytes. The base_ptr can be any type of
 * memory, it is not directly used by the allocator.
 */
zone_malloc_t* zone_malloc_init(void* base_ptr, int _max_segment, size_t _unit_size);

/**
 * Release all resources related to the memory zone, including the zone itself.
 */
void* zone_malloc_fini(zone_malloc_t** gdata);

/**
 * Allocate a memory area of length size bytes. In worst case the search is linear
 * with the number of existing allocations.
 */
void *zone_malloc(zone_malloc_t *gdata, size_t size);

/**
 * Allocate `count` regions of sizes[0..count-1] bytes under a single lock
 * acquisition, instead of `count` separate zone_malloc() calls. Items are
 * allocated in order, and consecutive items are carved out of the same free
 * chunk as long as it holds them. When one free chunk covers the whole batch,
 * the (log-time) chunk search is paid once for the entire batch instead of
 * once per item. Items of size 0 get a NULL pointer. Returns the number of
 * leading items actually allocated (0..count); on a short return the caller
 * owns out_ptrs[0..return value - 1] and is responsible for releasing them
 * (e.g. via zone_free_batch) if it does not proceed with a partial batch.
 */
int zone_malloc_batch(zone_malloc_t *gdata, const size_t *sizes, int count, void **out_ptrs);

/**
 * Release a specific memory zone. When possible this memory zone is
 * merged with similar memory zones surrounding its position.
 * This function is lock-free: the zone is queued and only merged back into
 * the free segments by the next allocation (or zone_in_use()/zone_debug()),
 * so that concurrent releases do not contend with the allocating thread.
 */
void zone_free(zone_malloc_t *gdata, void *add);

/**
 * Release `count` pointers (previously obtained from zone_malloc() or
 * zone_malloc_batch()) with a single atomic operation instead of `count`
 * separate zone_free() calls. NULL pointers are skipped. Like zone_free(),
 * this function is lock-free.
 */
void zone_free_batch(zone_malloc_t *gdata, void **ptrs, int count);

/**
 * Computes how much memory is in use
 */
size_t zone_in_use(zone_malloc_t *gdata);

/**
 * The most memory in use at any time since the last call with reset != 0 (or since the
 * allocator was created). Memory released by zone_free() counts as in use until the next
 * allocation merges it back, as it cannot be allocated before. With reset != 0, starts a new
 * period at the memory in use now.
 */
size_t zone_peak_in_use(zone_malloc_t *gdata, int reset);

/**
 * Prints information on the amount of available blocks
 * Do not print anything if prefix is NULL
 */
size_t zone_debug(zone_malloc_t *gdata, int level, int output_id, const char *prefix);

END_C_DECLS

#endif /* _ZONE_MALLOC_H_ */
