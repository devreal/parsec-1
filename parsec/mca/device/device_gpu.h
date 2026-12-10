/*
 * Copyright (c) 2021-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2024-2026 NVIDIA Corporation.  All rights reserved.
 * Copyright (c) 2026      Stony Brook University. All rights reserved.
 */

#ifndef PARSEC_DEVICE_GPU_H
#define PARSEC_DEVICE_GPU_H

#include "parsec/parsec_internal.h"
#include "parsec/class/parsec_object.h"
#include "parsec/mca/device/device.h"

#include "parsec/class/list_item.h"
#include "parsec/class/list.h"
#include "parsec/class/lifo.h"
#include "parsec/class/parsec_heap.h"
#include "parsec/mempool.h"
#include "parsec/os-spec-timing.h"

BEGIN_C_DECLS

#define PARSEC_GPU_MAX_STREAMS        6
#define PARSEC_MAX_EVENTS_PER_STREAM  4
#define PARSEC_GPU_MAX_WORKSPACE      2

/**
 * Crutch: cap the max number of tasks that can be moved from one stage to the next.
 * We should instead allow the user to express the max batch size in the task-class.
 */
#define PARSEC_DEVICE_MAX_BATCH_SIZE 64

struct parsec_gpu_task_s;
typedef struct parsec_gpu_task_s parsec_gpu_task_t;

struct parsec_gpu_exec_stream_s;
typedef struct parsec_gpu_exec_stream_s parsec_gpu_exec_stream_t;

struct parsec_device_gpu_module_s;
typedef struct parsec_device_gpu_module_s parsec_device_gpu_module_t;

struct parsec_gpu_workspace_s;
typedef struct parsec_gpu_workspace_s parsec_gpu_workspace_t;

/**
 * Callback from the engine upon GPU event completion for each stage of a task.
 * The same prototype is used for calling the user provided submission function.
 */
typedef int (*parsec_complete_stage_function_t)(parsec_device_gpu_module_t  *gpu_device,
                                                parsec_gpu_task_t           **gpu_task,
                                                parsec_gpu_exec_stream_t     *gpu_stream);

/**
 *
 */
typedef int (*parsec_advance_task_function_t)(parsec_device_gpu_module_t  *gpu_device,
                                              parsec_gpu_task_t           *gpu_task,
                                              parsec_gpu_exec_stream_t    *gpu_stream);

/* Callback used by parsec_gpu_task_collect_batch() to decide whether a
 * pending task can be appended to the current batched task ring.
 *
 * Return values:
 *   < 0: stop iteration and return this error code to the caller.
 *     0: extract candidate from the stream pending queue and append it to
 *        batch_head.
 *   > 0: leave candidate in the stream pending queue and continue.
 */
typedef int (*parsec_gpu_task_batch_cb_t)(parsec_gpu_task_t *candidate,
                                          parsec_gpu_task_t *batch_head,
                                          void *callback_data);

/* Function type to transfer data to the GPU device.
 * Transfer transfer the <count> contiguous bytes from
 * task->data[i].data_in to task->data[i].data_out.
 *
 * @param[in] task parsec_task_t containing task->data[i].data_in, task->data[i].data_out.
 * @param[in] flow_mask indicating task flows for which to transfer.
 * @param[in] gpu_stream parsec_gpu_exec_stream_t used for the transfer.
 *
 */
typedef int (parsec_stage_in_function_t)(parsec_gpu_task_t        *gtask,
                                         uint32_t                  flow_mask,
                                         parsec_gpu_exec_stream_t *gpu_stream);


/* Function type to transfer data from the GPU device.
 * Transfer transfer the <count> contiguous bytes from
 * task->data[i].data_in to task->data[i].data_out.
 *
 * @param[in] task parsec_task_t containing task->data[i].data_in, task->data[i].data_out.
 * @param[in] flow_mask indicating task flows for which to transfer.
 * @param[in] gpu_stream parsec_gpu_exec_stream_t used for the transfer.
 *
 */
typedef int (parsec_stage_out_function_t)(parsec_gpu_task_t        *gtask,
                                          uint32_t                  flow_mask,
                                          parsec_gpu_exec_stream_t *gpu_stream);

/* Device task wrapper. The DSL allocates it, and the device engine releases it
 * with PARSEC_OBJ_RELEASE once done with it: a DSL that needs to control the
 * disposal of its wrappers creates them with a custom allocator
 * (passed to PARSEC_OBJ_NEW or PARSEC_OBJ_CONSTRUCT).
 */
/* parsec_gpu_task_t has nothing_queued, see below */
#define PARSEC_GPU_TASK_HAS_NOTHING_QUEUED 1
/* parsec_gpu_task_t has reschedule_hook, see below */
#define PARSEC_GPU_TASK_HAS_RESCHEDULE_HOOK 1

struct parsec_gpu_task_s {
    parsec_list_item_t                     list_item;
    int32_t                                priority; /**< device task priority, inherited from task if < 0 */
    uint64_t                               heap_seq; /**< FIFO tie-break stamp, set by parsec_heap_push(); see pending_heap */
    uint16_t                               task_type;
    uint32_t                               pushout;
    uint32_t                               staged_in; /**< mask of the flows whose stage-in already started during
                                                       *   an earlier, incomplete, push attempt of the task, so the
                                                       *   retries don't start the transfer of ownership again */
    uint32_t                               reader_held; /**< mask of the read flows whose stage-in counted the task as a
                                                         *   reader of the device copy; consumed by the pop. Flows added
                                                         *   after the push (e.g., a pushout requested when the task
                                                         *   sends its data) were not staged in and hold no reader. */
    int32_t                                last_status;
    uint8_t                                nothing_queued; /**< set by the submit function when it returns a
                                                           *   non-negative value without having queued any work on
                                                           *   the stream: the execution stage then completes without
                                                           *   recording an event (see parsec_device_skip_empty_events).
                                                           *   Cleared by the runtime after each submission. */
    uint8_t                                reschedule_hook; /**< set by the submit function when the task still has
                                                           *   work to do on the host once its device work completed:
                                                           *   the device then hands the task back to the scheduler
                                                           *   with status PARSEC_TASK_STATUS_HOOK instead of completing
                                                           *   it, so that its hook runs again on a worker thread (and
                                                           *   may submit it to the device again). */
    const void                            *batch_key; /**< identifies the batch group of the task: tasks with the
                                                       *   same non-NULL key move together through the device
                                                       *   stages and compete for a single batch. If NULL, tasks
                                                       *   are grouped by the hook of their selected incarnation.
                                                       *   Set by the DSL, see parsec_gpu_task_collect_batch(). */
    parsec_time_t                          batch_wait_start; /**< set when the submit function first returned
                                                              *   PARSEC_HOOK_RETURN_BATCH_WAIT, see
                                                              *   parsec_gpu_task_batch_wait_elapsed() */
    parsec_advance_task_function_t         submit;
    parsec_complete_stage_function_t       complete_stage;
    parsec_stage_in_function_t            *stage_in;
    parsec_stage_out_function_t           *stage_out;
#if defined(PARSEC_PROF_TRACE)
    int                                    prof_key_end;
    uint64_t                               prof_event_id;
    uint32_t                               prof_tp_id;
#endif
    union {
        struct {
            parsec_task_t                 *ec;
            uint64_t                       last_data_check_epoch;
            const parsec_flow_t           *flow[MAX_PARAM_COUNT];  /* There is no consistent way to access the flows from the task_class,
                                                                    * so the DSL need to provide these flows here.
                                                                    */
            size_t                         flow_nb_elts[MAX_PARAM_COUNT]; /* for each flow, size of the data to be allocated
                                                                           * on the GPU.
                                                                           */
            parsec_data_collection_t      *flow_dc[MAX_PARAM_COUNT];     /* for each flow, data collection from which the data
                                                                          * to be transferred logically belongs to.
                                                                          * This gives the user the chance to indicate on the JDF
                                                                          * a data collection to inspect during GPU transfer.
                                                                          * User may want info from the DC (e.g. mtype),
                                                                          * & otherwise remote copies don't have any info.
                                                                          */
            /* These are private and should not be used outside the device driver */
            parsec_data_copy_t            *sources[MAX_PARAM_COUNT];  /* If the driver decides to acquire the data from a different
                                                                       * source, it will temporary store the best candidate here.
                                                                       */
        };
        struct {
            parsec_data_copy_t            *copy;
        };
    };
};

PARSEC_DECLSPEC PARSEC_OBJ_CLASS_DECLARATION(parsec_gpu_task_t);

typedef enum parsec_device_transfer_direction_e {
    parsec_device_gpu_transfer_direction_h2d,
    parsec_device_gpu_transfer_direction_d2h,
    parsec_device_gpu_transfer_direction_d2d
} parsec_device_transfer_direction_t;

/**
 * @brief Set the device for the calling thread.
 *
 * @details typically maps to cudaSetDevice or equivalent
 *
 * @return PARSEC_SUCCESS or a PARSEC error
 */
typedef int (*parsec_device_set_device_fn_t)(struct parsec_device_gpu_module_s *gpu);

/**
 * @brief Schedules the asynchronous copy of @p bytes bytes from @p source onto @p dest
 *    on the GPU stream of @p gpu_stream. @p direction must reflect the memory space of
 *    @p source and @p dest.
 *
 * @details typically maps to cudaMemcpyAsync or equivalent
 *
 * @return PARSEC_SUCCESS or a PARSEC error
 */
typedef int (*parsec_device_memcpy_async_fn_t)(struct parsec_device_gpu_module_s *gpu, struct parsec_gpu_exec_stream_s *gpu_stream,
                                                   void *dest, void *source, size_t bytes, parsec_device_transfer_direction_t direction);

/**
 * @brief Schedules the asynchronous copy of @p nb_items entries onto the GPU stream
 *    of @p gpu_stream, as a single (ideally batched) operation. @p dsts, @p srcs,
 *    @p sizes, and @p directions are parallel arrays of length @p nb_items:
 *    entry i copies @p sizes[i] bytes from @p srcs[i] to @p dsts[i], transferring
 *    across the memory spaces described by @p directions[i].
 *
 *    The array shape deliberately mirrors native batched copy primitives (e.g.
 *    cudaMemcpyBatchAsync's dsts/srcs/sizes/count parameters) so that a backend
 *    with a native batched primitive can forward these arrays directly, without
 *    repacking them into some other layout first. @p directions is not needed by
 *    such primitives (the copy kind is inferred from the pointers), but is kept
 *    so that parsec_device_generic_memcpy_multi_async() -- the fallback used by
 *    backends without a native batched primitive -- can still issue the correct
 *    per-item memcpy_async() call.
 *
 * @details typically maps to a batched copy primitive (e.g. cudaMemcpyBatchAsync)
 *    if the backend has one, or falls back to issuing @p nb_items individual
 *    memcpy_async calls (see parsec_device_generic_memcpy_multi_async()).
 *
 * @return PARSEC_SUCCESS or a PARSEC error
 */
typedef int (*parsec_device_memcpy_multi_async_fn_t)(struct parsec_device_gpu_module_s *gpu, struct parsec_gpu_exec_stream_s *gpu_stream,
                                                      void **dsts, void **srcs, size_t *sizes,
                                                      parsec_device_transfer_direction_t *directions, int nb_items);

/**
 * @brief Record an event on the GPU @p gpu_stream of GPU @p gpu, with index @p idx.
 *
 * @details typically maps to cudaRecordEvent or equivalent. The GPU device must have allocated
 *    @p gpu_stream->super.max_events previously (@p 0 <= event_idx < gpu_stream->super.max_events).
 *
 * @return PARSEC_SUCCESS or a PARSEC error
 */
typedef int (*parsec_device_event_record_fn_t)(struct parsec_device_gpu_module_s *gpu, struct parsec_gpu_exec_stream_s *gpu_stream, int32_t event_idx);

/**
 * @brief Record an event on the GPU @p gpu_stream of GPU @p gpu, with index @p idx.
 *
 * @details typically maps to cudaRecordEvent or equivalent. The GPU device must have allocated
 *    @p gpu_stream->super.max_events previously (@p 0 <= event_idx < gpu_stream->super.max_events).
 *
 * @return 0 if the event recorded at @p event_idx in @p gpu_stream is not ready yet
 *         1 if the event recorded at @p event_idx in @p gpu_stream is ready/completed
 *         a negative value which is a PARSEC error otherwise
 */
typedef int (*parsec_device_event_query_fn_t)(struct parsec_device_gpu_module_s *gpu, struct parsec_gpu_exec_stream_s *gpu_stream, int32_t event_idx);

/**
 * @brief Computes how much memory is available on the GPU. Returns two values:
 *   @p free_mem is the amount of memory available for this process
 *   @p total_mem is the amount of memory on the device (including memory allocated by other processes)
 *
 * @details typically maps to cudaMemGetInfo or equivalent.
 *
 * @return PARSEC_SUCCESS if successful, a PARSEC error otherwise (in which case the parameters are undefined) */
typedef int (*parsec_device_memory_info_fn_t)(struct parsec_device_gpu_module_s *gpu, size_t *free_mem, size_t *total_mem);

/**
 * @brief Allocates @p bytes bytes on GPU @p gpu, and returns the address of the allocated memory in @p addr.
 *
 * @details typically maps to cudaMalloc or equivalent.
 *
 * @return PARSEC_SUCCESS if successful, a PARSEC error otherwise (in which case @p addr is undefined) */
typedef int (*parsec_device_memory_allocate_fn_t)(struct parsec_device_gpu_module_s *gpu, size_t bytes, void **addr);

/**
 * @brief Frees memory @p addr allocated by @fn parsec_device_memory_allocate_fn_t on the same GPU @p gpu.
 *
 * @details typically maps to cudaFree or equivalent.
 *
 * @return PARSEC_SUCCESS if successful, a PARSEC error otherwise */
typedef int (*parsec_device_memory_free_fn_t)(struct parsec_device_gpu_module_s *gpu, void *addr);

/**
 * @brief Find a function incarnation for the given function name
 *
 * @param gpu_device the target GPU
 * @param fname the function name to look for
 * @return address of the symbol that implements this function
 */
typedef void* (*parsec_device_find_incarnation_fn_t)(parsec_device_gpu_module_t* gpu_device, const char* fname);

struct parsec_device_gpu_module_s {
    parsec_device_module_t     super;

    /* This set of base functions is used by the GPU devices to implement their Device Management Functions */
    parsec_device_set_device_fn_t       set_device;
    parsec_device_memcpy_async_fn_t     memcpy_async;
    parsec_device_memcpy_multi_async_fn_t memcpy_multi_async;
    parsec_device_event_query_fn_t      event_query;
    parsec_device_event_record_fn_t     event_record;
    parsec_device_memory_info_fn_t      memory_info;
    parsec_device_memory_allocate_fn_t  memory_allocate;
    parsec_device_memory_free_fn_t      memory_free;
    parsec_device_find_incarnation_fn_t find_incarnation;

    uint8_t                    max_exec_streams;
    uint8_t                    num_exec_streams;
    int16_t                    peer_access_mask;  /**< A bit set to 1 represent the capability of
                                                   *   the device to access directly the memory of
                                                   *   the index of the set bit device.
                                                   */
    volatile int32_t           mutex;
    uint64_t                   data_avail_epoch;  /**< Identifies the epoch of the data status on the device. It
                                                   *   is increased every time a new data is made available, so
                                                   *   that we know which tasks can be evaluated for submission.
                                                   */
    uint64_t                   w2r_empty_epoch;     /**< data_avail_epoch when the last eviction scan found
                                                     *   nothing to evict or release (UINT64_MAX: none) */
    int64_t                    w2r_empty_discarded; /**< nb_discarded at that scan */
    int32_t                    w2r_skipped;         /**< scans skipped since, see parsec_gpu_create_w2r_task */
    parsec_list_t              gpu_mem_lru;   /* Read-only blocks, and fresh blocks */
    parsec_list_t              gpu_mem_owned_lru;  /* Dirty blocks */
    parsec_lifo_t              pending;       /**< lock-free LIFO: CPU threads push here */
    parsec_binheap_t           pending_heap;  /**< manager-private max-heap for priority ordering */
    parsec_lifo_t              gpu_mem_inbox; /**< lock-free LIFO: other manager threads push here */
    struct zone_malloc_s      *memory;
    parsec_mempool_t           data_copy_mempool;   /**< data copies allocated by the device for its memory:
                                                     *   a single thread mempool owned by the device (whichever
                                                     *   thread manages it), grown in chunks, see
                                                     *   PARSEC_DEVICE_DATA_COPY_ALLOCATOR */
    parsec_gpu_exec_stream_t **exec_stream;
    struct parsec_gpu_exec_ready_s *exec_ready; /**< kernels that completed the stage-in and wait for an
                                                 *   execution stream, grouped by batch group (see
                                                 *   device_gpu.c). Created on first use, accessed by
                                                 *   the thread managing the device only. */
    size_t                     mem_block_size;
    int64_t                    mem_nb_blocks;
#if defined(PARSEC_PROF_TRACE)
    int                        trackable_events;
#endif /* PARSEC_PROF_TRACE */
};

struct parsec_gpu_exec_stream_s {
    struct parsec_gpu_task_s        **tasks;
    char                             *name;
    int32_t                           max_events;  /* number of potential events, and tasks */
    int32_t                           max_batch;   /* max number of tasks submitted together */
    int32_t                           executed;    /* number of executed tasks */
    int32_t                           start;  /* circular buffer management start and end positions */
    int32_t                           end;
    parsec_list_t                    *fifo_pending; /* tasks pending on the stage-in and stage-out
                                                      * streams. Kernels waiting for an execution
                                                      * stream are kept device-wide, see exec_ready. */
    parsec_gpu_workspace_t           *workspace;
    parsec_info_object_array_t        infos; /**< Per-stream info objects are stored here */

#if defined(PARSEC_PROF_TRACE)
    parsec_profiling_stream_t        *profiling;
    int                               prof_event_track_enable;
#endif  /* defined(PROFILING) */
};

typedef struct parsec_gpu_workspace_s {
    void* workspace[PARSEC_GPU_MAX_WORKSPACE];
    int stack_head;
    int total_workspace;
} parsec_gpu_workspace_t;

/****************************************************
 ** GPU-DATA Specific Starts Here **
 ****************************************************/
PARSEC_DECLSPEC extern int parsec_gpu_output_stream;
PARSEC_DECLSPEC extern int parsec_gpu_verbosity;
PARSEC_DECLSPEC extern int32_t parsec_gpu_d2h_max_flows;
PARSEC_DECLSPEC extern int32_t parsec_gpu_d2h_max_discarded;
/* Max number of events (task rings) in flight on the device-to-host (pushout) stream,
 * and max number of tasks grouped into a single ring on that stream. Lowering them
 * limits how much pushout traffic can be queued ahead of transfers submitted on the
 * execution streams, which share the same copy engine. */
PARSEC_DECLSPEC extern int32_t parsec_gpu_d2h_max_events;
PARSEC_DECLSPEC extern int32_t parsec_gpu_d2h_max_batch;
/* Delay the submission of batchable tasks until an execution stream has no work
 * in flight, so they can be batched with the tasks arriving in the meantime. */
PARSEC_DECLSPEC extern int32_t parsec_gpu_exec_delay_batch;

/* Release the table of kernels waiting for an execution stream (see exec_ready).
 * Called by the device modules when the device is released. */
void parsec_device_exec_ready_fini(parsec_device_gpu_module_t *gpu_device);

/**
 * Debugging functions.
 */
void parsec_device_dump_exec_stream(parsec_gpu_exec_stream_t* exec_stream);
void parsec_device_dump_gpu_state(parsec_device_gpu_module_t* gpu_device);
/**
 * A compact summary of the state of @p gpu_device into @p buf (at most @p len bytes,
 * NUL-terminated): the manager mutex, counters, the pending queues, the kernels waiting
 * for an execution stream (and the parked batch heads), the tasks in flight on each
 * stream, and the length of the LRU lists. Reads the state without synchronization:
 * for debugging a device that does not make progress (e.g., from a watchdog).
 * Returns the number of bytes written.
 */
PARSEC_DECLSPEC size_t parsec_device_gpu_summary(parsec_device_gpu_module_t* gpu_device, char* buf, size_t len);

/**
 * Release a reader that was taken on a device copy outside of a task, e.g. by a
 * runtime that sends the copy to another process. A copy with readers may have
 * been dropped from its device's LRU lists by an eviction, which expects whoever
 * releases the last reader to hand the copy back (the task that read it, or the
 * D2D transfer that used it as a source). This releases the reader as the
 * completion of a D2D transfer does for its source: directly if nobody manages
 * the copy's device (handing the PaRSEC-owned copy back through the device's
 * inbox if it was the last reader and the copy is in no list), otherwise by a
 * command to the device's manager. Without that the copy is never evicted nor
 * released. Returns the number of readers left (if released directly).
 */
PARSEC_DECLSPEC int parsec_device_gpu_release_reader(parsec_data_copy_t* copy);

/****************************************************
 ** GPU-DATA Specific Starts Here **
 ****************************************************/

/**
 * Overload the default data_copy_t with a GPU specialized type
 */
typedef parsec_data_copy_t parsec_gpu_data_copy_t;

#include "parsec/data_distribution.h"

/* GPU workspace  ONLY works when PARSEC_ALLOC_GPU_PER_TILE is OFF */
int parsec_device_push_workspace(parsec_device_gpu_module_t* gpu_device, parsec_gpu_exec_stream_t* gpu_stream);
void* parsec_device_pop_workspace(parsec_device_gpu_module_t* gpu_device, parsec_gpu_exec_stream_t* gpu_stream, size_t size);
int parsec_device_free_workspace(parsec_device_gpu_module_t * gpu_device);

parsec_gpu_task_t* parsec_gpu_create_w2r_task(parsec_device_gpu_module_t *gpu_device, parsec_execution_stream_t *es);
int parsec_gpu_complete_w2r_task(parsec_device_gpu_module_t *gpu_device, parsec_gpu_task_t *w2r_task, parsec_execution_stream_t *es);

/**
 * Iterate over the tasks of batch_head's batch group waiting for an execution
 * stream, in arrival order, and append accepted tasks to batch_head. Kernels
 * that completed the stage-in are not bound to an execution stream: the device
 * keeps them per batch group until it hands a head to the submit function, and
 * the tasks collected execute on gpu_stream as part of batch_head's ring. If
 * gpu_stream is not an execution stream, its pending queue is scanned instead.
 * The callback receives each pending candidate, the task passed to
 * the submit function, and user data. The callback should return 0 to append
 * the candidate to batch_head's ring, a positive value to leave it pending, or
 * a negative error code to stop the iteration.
 * The callback must not modify the pending queues directly.
 * If batching is disabled, unsupported by the head task's selected device, or
 * not enabled on batch_head's selected incarnation, no iteration is performed
 * and batch_head remains a singleton. Pending tasks whose selected incarnation
 * does not support batching on that same selected device are skipped without
 * calling the callback.
 *
 * Tasks are appended to batch_head's ring: if batch_head already carries
 * followers (a head resumed after PARSEC_HOOK_RETURN_BATCH_WAIT, see below),
 * they are kept and the new tasks are added after them.
 *
 * Returns the number of additional tasks appended to batch_head's ring by this
 * call on success, or the negative callback error code. If an error is
 * returned, tasks already accepted remain attached to batch_head and the
 * remaining candidates stay in their pending queues.
 *
 * Waiting for more tasks:
 * The submit function of a batch head may return PARSEC_HOOK_RETURN_BATCH_WAIT
 * to ask the device to wait for more tasks before executing the batch. The
 * head is parked in its batch group together with the followers it already
 * collected, the thread managing the device moves on to ingest and stage in
 * new tasks, and the submit function is called again for the parked head on a
 * later visit of an execution stream (at most once per visit), with its ring
 * of followers intact, so that it can collect the new tasks. The submit
 * function:
 *   - must return PARSEC_HOOK_RETURN_BATCH_WAIT before queuing any work on
 *     gpu_stream;
 *   - can detect that it is called for a parked head with
 *     gpu_task->last_status == PARSEC_HOOK_RETURN_BATCH_WAIT, get the size of
 *     the batch collected so far with parsec_gpu_task_batch_size() (callbacks
 *     counting accepted tasks need to account for it), and the time waited
 *     with parsec_gpu_task_batch_wait_elapsed().
 * Each batch group holds at most one parked head. While a head is parked,
 * pending tasks of the same batch group are left for it to collect instead of
 * starting a competing batch.
 *
 * Batch groups:
 * The device moves the tasks of a batch group together through its stages
 * (pending queue, stage in, wait for an execution stream, stage out), so that
 * they reach the execution stage together, and lets a single head at a time
 * wait for the tasks of a group. By default, the tasks sharing the hook of their selected incarnation
 * form a group. A DSL can group tasks differently, e.g. tasks of different task
 * classes running compatible kernels, by setting gpu_task->batch_key to a
 * pointer shared by all tasks of the group (and only by them) before handing
 * the task to the device. Tasks with a batch_key are never grouped with tasks
 * without one. The group only drives how tasks move through the device: the
 * callback still decides which candidates join a batch.
 *
 * WARNING: the runtime never forces a parked head to execute. A submit
 * function that keeps returning PARSEC_HOOK_RETURN_BATCH_WAIT, while the tasks
 * it waits for never arrive (or depend on the parked tasks), prevents these
 * tasks from executing and keeps the thread managing the device busy forever.
 * Applications must bound the wait, e.g. with a minimum batch size and a
 * timeout. Also note that the execution of the head is traced from its first
 * submission attempt, so the trace includes the time spent waiting.
 */
int parsec_gpu_task_collect_batch(parsec_gpu_exec_stream_t *gpu_stream,
                                  parsec_gpu_task_t *batch_head,
                                  parsec_gpu_task_batch_cb_t callback,
                                  void *callback_data);

/**
 * Returns the number of tasks in the batch headed by @p batch_head, including
 * batch_head itself.
 */
static inline int
parsec_gpu_task_batch_size(parsec_gpu_task_t *batch_head)
{
    parsec_list_item_t *item = &batch_head->list_item;
    int nb = 1;

    for( item = (parsec_list_item_t*)item->list_next;
         item != &batch_head->list_item;
         item = (parsec_list_item_t*)item->list_next ) {
        nb++;
    }
    return nb;
}

/**
 * Returns the time (in TIMER_UNIT, see parsec/os-spec-timing.h) since the
 * submit function of @p batch_head first returned PARSEC_HOOK_RETURN_BATCH_WAIT,
 * or 0 if the head is not waiting.
 */
static inline uint64_t
parsec_gpu_task_batch_wait_elapsed(parsec_gpu_task_t *batch_head)
{
    if( PARSEC_HOOK_RETURN_BATCH_WAIT != batch_head->last_status )
        return 0;
    return diff_time(batch_head->batch_wait_start, take_time());
}

void parsec_device_enable_debug(void);

#if defined(PARSEC_DEBUG_VERBOSE)
char *parsec_device_describe_gpu_task( char *tmp, size_t len, parsec_gpu_task_t *gpu_task );
#endif

#define PARSEC_GPU_TASK_TYPE_KERNEL       0x0000
#define PARSEC_GPU_TASK_TYPE_D2HTRANSFER  0x1000
#define PARSEC_GPU_TASK_TYPE_PREFETCH     0x2000
#define PARSEC_GPU_TASK_TYPE_WARMUP       0x4000
#define PARSEC_GPU_TASK_TYPE_D2D_COMPLETE 0x8000

/* Subtracted from a device copy's readers by the device that owns it to claim the copy (evict,
 * repurpose or release it): a D2D source selection that then takes a reader sees a negative
 * count and backs off. */
#define PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL 1024

#if defined(PARSEC_PROF_TRACE)
#define PARSEC_PROFILE_GPU_TRACK_DATA_IN  0x0001
#define PARSEC_PROFILE_GPU_TRACK_DATA_OUT 0x0002
#define PARSEC_PROFILE_GPU_TRACK_OWN      0x0004
#define PARSEC_PROFILE_GPU_TRACK_EXEC     0x0008
#define PARSEC_PROFILE_GPU_TRACK_MEM_USE  0x0010
#define PARSEC_PROFILE_GPU_TRACK_PREFETCH 0x0020

extern int parsec_device_gpu_one_profiling_stream_per_gpu_stream;

void parsec_device_init_profiling(void);

typedef struct {
    uint64_t size;
    uint64_t data_key;
    uint64_t dc_id;
} parsec_device_gpu_memory_prof_info_t;
#define PARSEC_DEVICE_GPU_MEMORY_PROF_INFO_CONVERTER "size{int64_t};data_key{uint64_t};dc_id{uint64_t}"

#endif  /* defined(PROFILING) */

int parsec_device_memory_reserve( parsec_device_gpu_module_t* gpu_device,
                                      int           memory_percentage,
                                      int           number_blocks,
                                      size_t        eltsize );
int parsec_device_attach( parsec_device_module_t* device, parsec_context_t* context );
int parsec_device_detach( parsec_device_module_t* device, parsec_context_t* context );
int parsec_device_taskpool_register(parsec_device_module_t* device, parsec_taskpool_t* tp);
int parsec_device_taskpool_unregister(parsec_device_module_t* device, parsec_taskpool_t* tp);
int parsec_device_data_advise(parsec_device_module_t *dev, parsec_data_t *data, int advice);
int parsec_device_flush_lru( parsec_device_module_t *device );
int parsec_device_memory_release( parsec_device_gpu_module_t* gpu_device );


/**
 * Release a gpu copy and return its memory to the zone allocator of the device.
 */
/**
 * The allocator for the data copies describing device memory: the device's
 * data copy mempool has a single thread mempool, shared by all threads that
 * allocate or release copies of the device.
 */
#define PARSEC_DEVICE_DATA_COPY_ALLOCATOR(gpu_device) (&(gpu_device)->data_copy_mempool.thread_mempools[0].super)

void parsec_device_release_gpu_copy(parsec_device_gpu_module_t* gpu_device, parsec_data_copy_t *gpu_elem);

/**
 * This version is based on 4 streams: one for transfers from the memory to
 * the GPU, 2 for kernel executions and one for transfers from the GPU into
 * the main memory. The synchronization on each stream is based on GPU events,
 * such an event indicate that a specific epoch of the lifetime of a task has
 * been completed. Each type of stream (in, exec and out) has a pending FIFO,
 * where tasks ready to jump to the respective step are waiting.
 */
parsec_hook_return_t
parsec_device_kernel_scheduler( parsec_device_module_t *module,
                                parsec_execution_stream_t *es,
                                void *gpu_task );

/**
 * @brief Generic fallback for parsec_device_memcpy_multi_async_fn_t: issues @p nb_items
 *    individual gpu->memcpy_async() calls. Stops at the first failure instead of
 *    submitting the remaining items: items already issued before the failure are
 *    genuinely queued on the stream (the caller must still account for them, e.g.
 *    by recording an event), so continuing past a failure would only grow that set
 *    without changing the overall (still-failing) outcome.
 *    Used by backends that do not (yet) provide a native batched copy primitive.
 *
 * @return PARSEC_SUCCESS or the PARSEC error encountered
 */
int
parsec_device_generic_memcpy_multi_async(parsec_device_gpu_module_t *gpu, parsec_gpu_exec_stream_t *gpu_stream,
                                         void **dsts, void **srcs, size_t *sizes,
                                         parsec_device_transfer_direction_t *directions, int nb_items);

/* Default stage_in function to transfer data to the GPU device.
 * Transfer transfer the <count> contiguous bytes from
 * task->data[i].data_in to task->data[i].data_out.
 *
 * @param[in] task parsec_task_t containing task->data[i].data_in, task->data[i].data_out.
 * @param[in] flow_mask indicating task flows for which to transfer.
 * @param[in] gpu_stream parsec_gpu_exec_stream_t used for the transfer.
 *
 */
int
parsec_default_gpu_stage_in(parsec_gpu_task_t        *gtask,
                            uint32_t                  flow_mask,
                            parsec_gpu_exec_stream_t *gpu_stream);

/* Default stage_out function to transfer data from the GPU device.
 * Transfer transfer the <count> contiguous bytes from
 * task->data[i].data_in to task->data[i].data_out.
 *
 * @param[in] task parsec_task_t containing task->data[i].data_in, task->data[i].data_out.
 * @param[in] flow_mask indicating task flows for which to transfer.
 * @param[in] gpu_stream parsec_gpu_exec_stream_t used for the transfer.
 *
 */
int
parsec_default_gpu_stage_out(parsec_gpu_task_t        *gtask,
                             uint32_t                  flow_mask,
                             parsec_gpu_exec_stream_t *gpu_stream);

END_C_DECLS

#endif //PARSEC_DEVICE_GPU_H
