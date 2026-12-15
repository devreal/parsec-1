/*
 * Copyright (c) 2021-2026 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2024-2026 NVIDIA Corporation.  All rights reserved.
 * Copyright (c) 2026      Stony Brook University. All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/mca/device/device.h"
#include "parsec/mca/device/device_gpu.h"
#include "parsec/utils/zone_malloc.h"
#include "parsec/constants.h"
#include "parsec/utils/debug.h"
#include "parsec/execution_stream.h"
#include "parsec/utils/argv.h"
#include "parsec/parsec_internal.h"
#include "parsec/scheduling.h"

#include <limits.h>
#include <threads.h>
#include <pthread.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif

#define PARSEC_DEVICE_CLEAR_EVERY 128
/* number of device data copies allocated at once when the device's data copy mempool is empty */
#define PARSEC_DEVICE_DATA_COPY_CHUNK 128

#if defined(PARSEC_PROF_TRACE)
static int parsec_gpu_movein_key_start;
static int parsec_gpu_movein_key_end;
static int parsec_gpu_moveout_key_start;
static int parsec_gpu_moveout_key_end;
static int parsec_gpu_own_GPU_key_start;
static int parsec_gpu_own_GPU_key_end;
static int parsec_gpu_allocate_memory_key;
static int parsec_gpu_free_memory_key;
static int parsec_gpu_use_memory_key_start;
static int parsec_gpu_use_memory_key_end;
static int parsec_gpu_prefetch_key_start;
static int parsec_gpu_prefetch_key_end;
static int parsec_gpu_profiling_initiated = 0;
#endif  /* defined(PROFILING) */
int parsec_gpu_output_stream = -1;
int parsec_gpu_verbosity;
int32_t parsec_gpu_exec_delay_batch = 1;

/* Number of eviction (w2r) tasks in flight, per device (indexed by the device index, which
 * fits in a uint8_t): evictions are throttled to one at a time per device. It must be per
 * device, not per thread: the manager of a device is whichever thread holds its mutex, so a
 * w2r task created by one manager may complete under another. With a thread-local counter the
 * creating thread kept a count of 1 forever and the completing thread went negative, so
 * neither ever started another eviction: under memory pressure the owned LRU was never
 * written back and the device stalled with a full pool. Only the manager (holding the device
 * mutex) touches it. */
static int active_w2r_tasks[256] = {0};
/* Debugging: how often a stage-in asked to be retried (PARSEC_HOOK_RETURN_AGAIN), per device and
 * reason: [0] a write flow whose copy here is under transfer, [1] a potential GPU source that is
 * not ready while the host copy is not ready either. Reported by parsec_device_gpu_summary(). */
static uint64_t stage_in_again[256][2] = {{0}};
/* Debugging: copies handed back to their device by parsec_device_gpu_release_reader(), per device */
static uint64_t readers_handed_back[256] = {0};

/*
 * Split device manager (experimental, PARSEC_GPU_DATA_THREAD=1).
 *
 * The manager of a device (the worker holding the device mutex) keeps the execution
 * streams: submit hooks, batch leaders, AGAIN/BATCH_WAIT, and the release and
 * scheduling of completed tasks, so the mutex protocol is unchanged. A helper thread
 * per device (the data thread) owns everything touching the device memory state: the
 * pending heap, the stage-in stream (reserve, prealloc, transfers), the stage-out
 * stream, the epilog, cleanout, eviction (w2r) and the memory inbox. Tasks move
 * between the two through the hand-off queues below. Only the data thread touches the
 * LRUs and data_avail_epoch while it is enabled.
 */
typedef struct parsec_gpu_hq_s {
    parsec_atomic_lock_t lock;
    volatile int n;
    int cap;
    parsec_gpu_task_t **buf;
} parsec_gpu_hq_t;

typedef struct parsec_gpu_dthread_s {
    parsec_device_gpu_module_t *gpu_device;
    pthread_t thread;
    volatile int32_t stop;
    /* data thread -> manager */
    parsec_gpu_hq_t staged;     /* stage-in completed: ready for the execution streams */
    parsec_gpu_hq_t finished;   /* stage-out and epilog completed: release and schedule */
    parsec_gpu_hq_t withdrawn;  /* withdrawn from the device during a data stage */
    parsec_gpu_hq_t resched;    /* cleaned out after NEXT: release and reschedule */
    /* manager -> data thread */
    parsec_gpu_hq_t executed;   /* execution completed: stage out */
    parsec_gpu_hq_t cleanout;   /* execution returned NEXT: clean out */
    /* consumer-side buffers, swapped with the queues (one consumer per queue) */
    parsec_gpu_hq_t m_staged, m_finished, m_withdrawn, m_resched, d_executed, d_cleanout;
    /* the w2r tasks are allocated from a task mempool owned by the data thread */
    parsec_mempool_t w2r_mempool;
    parsec_execution_stream_t *es;
} parsec_gpu_dthread_t;

static parsec_gpu_dthread_t *parsec_gpu_dthreads[256] = {NULL};
/* set in the data thread only */
static __thread parsec_gpu_dthread_t *parsec_gpu_dthread_self = NULL;
static void parsec_gpu_dthread_stop( parsec_device_gpu_module_t* gpu_device );

static int parsec_gpu_data_thread_enabled(void)
{
    static int v = -1;
    if( v < 0 ) {
        const char *e = getenv("PARSEC_GPU_DATA_THREAD");
        v = (NULL != e) ? (atoi(e) != 0) : 0;
    }
    return v;
}

static void parsec_gpu_hq_init(parsec_gpu_hq_t *q)
{
    parsec_atomic_lock_init(&q->lock);
    q->n = 0;
    q->cap = 0;
    q->buf = NULL;
}

static void parsec_gpu_hq_push(parsec_gpu_hq_t *q, parsec_gpu_task_t *t)
{
    parsec_atomic_lock(&q->lock);
    if( q->n == q->cap ) {
        q->cap = (0 == q->cap) ? 256 : 2 * q->cap;
        q->buf = (parsec_gpu_task_t**)realloc(q->buf, q->cap * sizeof(parsec_gpu_task_t*));
    }
    q->buf[q->n] = t;
    parsec_atomic_wmb();
    q->n = q->n + 1;
    parsec_atomic_unlock(&q->lock);
}

/* Move the content of @p q into the empty consumer buffer @p local, in FIFO order */
static bool parsec_gpu_hq_take(parsec_gpu_hq_t *q, parsec_gpu_hq_t *local)
{
    parsec_gpu_task_t **buf;
    int cap;

    assert(0 == local->n);
    if( 0 == q->n )
        return false;
    parsec_atomic_lock(&q->lock);
    buf = q->buf; q->buf = local->buf; local->buf = buf;
    cap = q->cap; q->cap = local->cap; local->cap = cap;
    local->n = q->n; q->n = 0;
    parsec_atomic_unlock(&q->lock);
    return local->n > 0;
}


/**
 * @brief Prepare a task for execution on the GPU. Basically, does some upstream initialization,
 * setup the profiling information and then calls directly into the task submission body. Upon
 * return from the body handle the state machine of the task, taking care of the special cases
 * such as AGAIN and ASYNC.
 * @returns An error if anything unexpected came out of the task submission body, otherwise
 */
static int
parsec_device_kernel_exec( parsec_device_gpu_module_t      *gpu_device,
                           parsec_gpu_task_t               *gpu_task,
                           parsec_gpu_exec_stream_t        *gpu_stream);

/* The return value of these functions is either a parsec_hook_return_t for <= 0 values,
 * or a positive number which represents that something has been scheduled on the gpu_stream.
 * Step functions used by parsec_device_progress_stream() with batching enabled receive a
 * ring of tasks instead, and store this value for each task of the ring in its last_status.
 */
typedef int(*parsec_gpu_step_function_t)(parsec_device_gpu_module_t  *gpu_device,
                                         parsec_gpu_task_t           *gpu_task,
                                         parsec_gpu_exec_stream_t    *gpu_stream);

static void parsec_device_task_t_constructor(parsec_gpu_task_t *gpu_task)
{
    /* everything but the list item starts out zeroed, the DSL fills in the rest */
    memset((char*)gpu_task + sizeof(parsec_list_item_t), 0,
           sizeof(parsec_gpu_task_t) - sizeof(parsec_list_item_t));
    gpu_task->priority = -1; // priority is inherited from the task
}
PARSEC_OBJ_CLASS_INSTANCE(parsec_gpu_task_t, parsec_list_item_t,
                          parsec_device_task_t_constructor, NULL);
/**
 * Set the status of @p task, whose device task @p gpu_task completed on the device, before
 * the task is handed back to the scheduler. Must be called before @p gpu_task is released.
 * A task that asked to run its hook again (reschedule_hook) goes back to the HOOK status:
 * its load is removed from the device, as __parsec_execute counts it again, and it is not
 * counted as executed yet.
 */
static inline void
parsec_device_set_completed_status( parsec_device_gpu_module_t *gpu_device,
                                    parsec_gpu_task_t          *gpu_task,
                                    parsec_task_t              *task )
{
    if( gpu_task->reschedule_hook ) {
        task->status = PARSEC_TASK_STATUS_HOOK;
        parsec_atomic_fetch_add_int64(&gpu_device->super.device_load, -task->load);
        assert(gpu_device->super.device_load >= 0);
    } else {
        task->status = PARSEC_TASK_STATUS_COMPLETE;
        gpu_device->super.executed_tasks++;
    }
}

static inline int
parsec_device_check_space_needed(parsec_device_gpu_module_t *gpu_device,
                                 parsec_gpu_task_t *gpu_task)
{
    int i;
    int space_needed = 0;
    parsec_task_t *this_task = gpu_task->ec;
    parsec_data_t *original;
    parsec_data_copy_t *data;
    const parsec_flow_t *flow;

    for( i = 0; i < this_task->task_class->nb_flows; i++ ) {
        /* Make sure data_in is not NULL */
        if( NULL == this_task->data[i].data_in ) continue;

        flow = gpu_task->flow[i];
        if(PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & flow->flow_flags)) continue;

        data = this_task->data[i].data_in;
        if (data == NULL) continue;

        original = data->original;
        if( NULL != PARSEC_DATA_GET_COPY(original, gpu_device->super.device_index) ) {
            continue;
        }
        space_needed++;
    }
    return space_needed;
}

#if defined(PARSEC_PROF_TRACE)
void parsec_device_init_profiling(void)
{
    if(parsec_gpu_profiling_initiated == 0) {
        parsec_profiling_add_dictionary_keyword("gpu", "fill:#66ff66",
                                                0, NULL,
                                                &parsec_gpu_own_GPU_key_start, &parsec_gpu_own_GPU_key_end);
        parsec_profiling_add_dictionary_keyword("movein", "fill:#33FF33",
                                                sizeof(parsec_profile_data_collection_info_t),
                                                PARSEC_PROFILE_DATA_COLLECTION_INFO_CONVERTOR,
                                                &parsec_gpu_movein_key_start, &parsec_gpu_movein_key_end);
        parsec_profiling_add_dictionary_keyword("moveout", "fill:#ffff66",
                                                sizeof(parsec_profile_data_collection_info_t),
                                                PARSEC_PROFILE_DATA_COLLECTION_INFO_CONVERTOR,
                                                &parsec_gpu_moveout_key_start, &parsec_gpu_moveout_key_end);
        parsec_profiling_add_dictionary_keyword("prefetch", "fill:#66ff66",
                                                sizeof(parsec_profile_data_collection_info_t),
                                                PARSEC_PROFILE_DATA_COLLECTION_INFO_CONVERTOR,
                                                &parsec_gpu_prefetch_key_start, &parsec_gpu_prefetch_key_end);
        parsec_profiling_add_dictionary_keyword("gpu_mem_alloc", "fill:#FF66FF",
#if (PARSEC_SIZEOF_SIZE_T == 4)
                                                sizeof(uint32_t), "size{uint32_t}",
#elif (PARSEC_SIZEOF_SIZE_T == 8)
                                                sizeof(uint64_t), "size{uint64_t}",
#else
#error "Unsupported case: sizeof(size_t) is neither 8 nor 4"
#endif // PARSEC_SIZEOF_SIZE_T
                                                &parsec_gpu_allocate_memory_key, &parsec_gpu_free_memory_key);
        parsec_profiling_add_dictionary_keyword("gpu_mem_use", "fill:#FF66FF",
                                                sizeof(parsec_device_gpu_memory_prof_info_t),
                                                PARSEC_DEVICE_GPU_MEMORY_PROF_INFO_CONVERTER,
                                                &parsec_gpu_use_memory_key_start, &parsec_gpu_use_memory_key_end);
        parsec_gpu_profiling_initiated = 1;
    }
}
#endif

void parsec_device_enable_debug(void)
{
    if(parsec_gpu_output_stream == -1) {
        parsec_gpu_output_stream = parsec_device_output;
        if( parsec_gpu_verbosity >= 0 ) {
            parsec_gpu_output_stream = parsec_output_open(NULL);
            parsec_output_set_verbosity(parsec_gpu_output_stream, parsec_gpu_verbosity);
        }
    }
}


void* parsec_device_pop_workspace(parsec_device_gpu_module_t* gpu_device,
                                  parsec_gpu_exec_stream_t* gpu_stream, size_t size)
{
    (void)gpu_device; (void)gpu_stream; (void)size;
    void *work = NULL;

#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
    if (gpu_stream->workspace == NULL) {
        gpu_stream->workspace = (parsec_gpu_workspace_t *)malloc(sizeof(parsec_gpu_workspace_t));
        gpu_stream->workspace->total_workspace = PARSEC_GPU_MAX_WORKSPACE;
        gpu_stream->workspace->stack_head = PARSEC_GPU_MAX_WORKSPACE - 1;

        for( int i = 0; i < PARSEC_GPU_MAX_WORKSPACE; i++ ) {
            gpu_stream->workspace->workspace[i] = zone_malloc( gpu_device->memory, size);
            PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                 "GPU[%d:%s] Succeeded Allocating workspace %d (device_ptr %p)",
                                 gpu_device->super.device_index, gpu_device->super.name,
                                 i, gpu_stream->workspace->workspace[i]);
#if defined(PARSEC_PROF_TRACE)
            if((gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_MEM_USE) &&
               (gpu_device->exec_stream[0]->prof_event_track_enable ||
                gpu_device->exec_stream[1]->prof_event_track_enable)) {
                parsec_profiling_trace_flags(gpu_stream->profiling,
                                             parsec_gpu_allocate_memory_key, (int64_t)
                                             gpu_stream->workspace->workspace[i], gpu_device->super.device_index,
                                             &size, PARSEC_PROFILING_EVENT_COUNTER|PARSEC_PROFILING_EVENT_HAS_INFO);
            }
#endif
        }
    }
    if (gpu_stream->workspace->stack_head < 0) {
        parsec_fatal("parsec_device_pop_workspace: user requested more than %d GPU workspaces which is the current hard-coded limit per GPU stream\n", PARSEC_GPU_MAX_WORKSPACE);
        return NULL;
    }
    work = gpu_stream->workspace->workspace[gpu_stream->workspace->stack_head];
    gpu_stream->workspace->stack_head --;
#endif /* !defined(PARSEC_GPU_ALLOC_PER_TILE) */
    return work;
}

int parsec_device_push_workspace(parsec_device_gpu_module_t* gpu_device, parsec_gpu_exec_stream_t* gpu_stream)
{
    (void)gpu_device; (void)gpu_stream;
#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
    gpu_stream->workspace->stack_head ++;
    assert (gpu_stream->workspace->stack_head < PARSEC_GPU_MAX_WORKSPACE);
#endif /* !defined(PARSEC_GPU_ALLOC_PER_TILE) */
    return 0;
}

int parsec_device_free_workspace(parsec_device_gpu_module_t * gpu_device)
{
    (void)gpu_device;
#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
    int i, j;
    for( i = 0; i < gpu_device->num_exec_streams; i++ ) {
        parsec_gpu_exec_stream_t *gpu_stream = gpu_device->exec_stream[i];
        if (gpu_stream->workspace != NULL) {
            for (j = 0; j < gpu_stream->workspace->total_workspace; j++) {
#if defined(PARSEC_PROF_TRACE)
                if((gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_MEM_USE) &&
                   (gpu_device->exec_stream[0]->prof_event_track_enable ||
                    gpu_device->exec_stream[1]->prof_event_track_enable)) {
                    parsec_profiling_trace_flags(gpu_stream->profiling,
                                                 parsec_gpu_allocate_memory_key, (int64_t)
                                                 gpu_stream->workspace->workspace[i], gpu_device->super.device_index,
                                                 NULL, PARSEC_PROFILING_EVENT_COUNTER);
                }
#endif
                PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                     "GPU[%d:%s] Release workspace %d (device_ptr %p)",
                                     gpu_device->super.device_index, gpu_device->super.name,
                                     j, gpu_stream->workspace->workspace[j]);
                zone_free( gpu_device->memory, gpu_stream->workspace->workspace[j] );
            }
            free(gpu_stream->workspace);
            gpu_stream->workspace = NULL;
        }
    }
#endif /* !defined(PARSEC_GPU_ALLOC_PER_TILE) */
    return 0;
}

#if defined(PARSEC_DEBUG_NOISIER)
char *parsec_device_describe_gpu_task( char *tmp, size_t len, parsec_gpu_task_t *gpu_task )
{
    char buffer[64];
    parsec_data_t *data;
    switch( gpu_task->task_type ) {
        case PARSEC_GPU_TASK_TYPE_KERNEL:
            return parsec_task_snprintf(tmp, len, gpu_task->ec);
        case PARSEC_GPU_TASK_TYPE_PREFETCH:
            assert(NULL != gpu_task->ec);
            assert(NULL != gpu_task->ec->data[0].data_in );
            data = gpu_task->ec->data[0].data_in->original;
            if( NULL == data || NULL == data->dc )
                snprintf(tmp, len, "PREFETCH for unbound data %p", data);
            else {
                data->dc->key_to_string(data->dc, data->key, buffer, 64);
                snprintf(tmp, len, "PREFETCH for %s (data %p)", buffer, data);
            }
            return tmp;
        case PARSEC_GPU_TASK_TYPE_WARMUP:
            assert(NULL != gpu_task->copy->original && NULL != gpu_task->copy->original->dc);
            gpu_task->copy->original->dc->key_to_string(gpu_task->copy->original->dc, gpu_task->copy->original->key, buffer, 64);
            snprintf(tmp, len, "WARMUP %s on device %d",
                     buffer, gpu_task->copy->device_index);
            return tmp;
        case PARSEC_GPU_TASK_TYPE_D2HTRANSFER:
            snprintf(tmp, len, "Device to Host Transfer");
            return tmp;
        case PARSEC_GPU_TASK_TYPE_D2D_COMPLETE:
            snprintf(tmp, len, "D2D Transfer Complete for data copy %p [ref_count %d]",
                     gpu_task->ec->data[0].data_out, gpu_task->ec->data[0].data_out->super.super.obj_reference_count);
            return tmp;
        default:
            snprintf(tmp, len, "*** Internal Error: unknown gpu task type %d ***", gpu_task->task_type);
            return tmp;
    }
}
#endif

void parsec_device_dump_exec_stream(parsec_gpu_exec_stream_t* exec_stream)
{
    char task_str[128];
    int i;

    parsec_debug_verbose(0, parsec_gpu_output_stream,
                         "Dev: GPU stream %d{%p} [events = %d, start = %d, end = %d, executed = %d]",
                         exec_stream->name, exec_stream, exec_stream->max_events, exec_stream->start, exec_stream->end,
                         exec_stream->executed);
    for( i = 0; i < exec_stream->max_events; i++ ) {
        if( NULL == exec_stream->tasks[i] ) continue;
        parsec_debug_verbose(0, parsec_gpu_output_stream,
                             "    %d: %s", i, parsec_task_snprintf(task_str, 128, exec_stream->tasks[i]->ec));
    }
    /* Don't yet dump the fifo_pending queue */
}

static void parsec_device_dump_exec_ready(parsec_device_gpu_module_t* gpu_device);

void parsec_device_dump_gpu_state(parsec_device_gpu_module_t* gpu_device)
{
    int i;
    uint64_t data_in_host, data_in_dev = 0;

    data_in_host = gpu_device->super.data_in_from_device[0];
    for(int i = 1; i < gpu_device->super.data_in_array_size; i++) {
        data_in_dev += gpu_device->super.data_in_from_device[i];
    }

    parsec_output(parsec_gpu_output_stream, "\n\n");
    parsec_output(parsec_gpu_output_stream, "Device %d:%d (%p) epoch\n", gpu_device->super.device_index,
                  gpu_device->super.device_index, gpu_device, gpu_device->data_avail_epoch);
    parsec_output(parsec_gpu_output_stream, "\tpeer mask %x executed tasks with %llu streams %d\n",
                  gpu_device->peer_access_mask, (unsigned long long)gpu_device->super.executed_tasks, gpu_device->num_exec_streams);
    parsec_output(parsec_gpu_output_stream, "\tstats transferred [in: %llu from host %llu from other device out: %llu] required [in: %llu out: %llu]\n",
                  (unsigned long long)data_in_host, (unsigned long long)data_in_dev,
                  (unsigned long long)gpu_device->super.data_out_to_host,
                  (unsigned long long)gpu_device->super.required_data_in, (unsigned long long)gpu_device->super.required_data_out);
    for( i = 0; i < gpu_device->num_exec_streams; i++ ) {
        parsec_device_dump_exec_stream(gpu_device->exec_stream[i]);
    }
    parsec_device_dump_exec_ready(gpu_device);
    if( !parsec_list_nolock_is_empty(&gpu_device->gpu_mem_lru) ) {
        parsec_output(parsec_gpu_output_stream, "#\n# LRU list\n#\n");
        i = 0;
        PARSEC_LIST_ITERATOR(&gpu_device->gpu_mem_lru, item,
                             {
                                 parsec_gpu_data_copy_t* gpu_copy = (parsec_gpu_data_copy_t*)item;
                                 parsec_output(parsec_gpu_output_stream, "  %d. elem %p flags 0x%x GPU mem %p\n",
                                               i, gpu_copy, gpu_copy->flags, gpu_copy->device_private);
                                 parsec_dump_data_copy(gpu_copy);
                                 i++;
                             });
    }
    if( !parsec_list_nolock_is_empty(&gpu_device->gpu_mem_owned_lru) ) {
        parsec_output(parsec_gpu_output_stream, "#\n# Owned LRU list\n#\n");
        i = 0;
        PARSEC_LIST_ITERATOR(&gpu_device->gpu_mem_owned_lru, item,
                             {
                                 parsec_gpu_data_copy_t* gpu_copy = (parsec_gpu_data_copy_t*)item;
                                 parsec_output(parsec_gpu_output_stream, "  %d. elem %p flags 0x%x GPU mem %p\n",
                                               i, gpu_copy, gpu_copy->flags, gpu_copy->device_private);
                                 parsec_dump_data_copy(gpu_copy);
                                 i++;
                             });
    }
    parsec_output(parsec_gpu_output_stream, "\n\n");
}


static parsec_flow_t parsec_device_data_prefetch_flow = {
    .name = "PREFETCH FLOW",
    .flow_flags = PARSEC_FLOW_ACCESS_READ,
    .flow_index = 0,
};

static parsec_task_class_t parsec_device_data_prefetch_tc = {
    .name = "DEVICE PREFETCH",
    .flags = 0,
    .task_class_id = 0,
    .nb_flows = 1,
    .nb_parameters = 0,
    .nb_locals = 0,
    .dependencies_goal = 0,
    .params = { NULL, },
    .in = { &parsec_device_data_prefetch_flow, NULL },
    .out = { NULL, },
    .priority = NULL,
    .properties = NULL,
    .initial_data = NULL,
    .final_data = NULL,
    .data_affinity = NULL,
    .key_functions = NULL,
    .make_key = NULL,
    .get_datatype = NULL,
    .prepare_input = NULL,
    .incarnations = NULL,
    .prepare_output = NULL,
    .find_deps = NULL,
    .iterate_successors = NULL,
    .iterate_predecessors = NULL,
    .release_deps = NULL,
    .complete_execution = NULL,
    .new_task = NULL,
    .release_task = NULL,
    .fini = NULL
};

/**
 * Release a gpu copy to the zone allocator.
 */
void parsec_device_release_gpu_copy(parsec_device_gpu_module_t* gpu_device, parsec_data_copy_t *gpu_elem)
{
#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
#if defined(PARSEC_PROF_TRACE)
    if((gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_MEM_USE) &&
        (gpu_device->exec_stream[0]->prof_event_track_enable ||
        gpu_device->exec_stream[1]->prof_event_track_enable)) {
        parsec_profiling_trace_flags(gpu_device->exec_stream[0]->profiling,
                                     parsec_gpu_free_memory_key, (int64_t)gpu_elem->device_private,
                                     gpu_device->super.device_index,
                                     NULL, PARSEC_PROFILING_EVENT_COUNTER);
        parsec_profiling_trace_flags(gpu_device->exec_stream[0]->profiling,
                                     parsec_gpu_use_memory_key_end,
                                     (uint64_t)gpu_elem->device_private,
                                     gpu_device->super.device_index, NULL, 0);
    }
#endif // PARSEC_PROF_TRACE
    if (0 != (gpu_elem->flags & PARSEC_DATA_FLAG_PARSEC_OWNED)) {
        //assert( 0 != (gpu_elem->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) );
        //assert(gpu_elem->device_private != NULL);
        parsec_data_t* data = gpu_elem->original;
        if (data != NULL) {
            /* have to take the lock to protect against double frees */
            PARSEC_DATA_LOCK(data);
        }
        if (gpu_elem->device_private != NULL) {
            zone_free( gpu_device->memory, (void*)(gpu_elem->device_private) );
            gpu_elem->device_private = NULL;
            gpu_device->data_avail_epoch++;
        }
        if (data != NULL) {
            /* release the lock */
            PARSEC_DATA_UNLOCK(data);
        }
    }
    PARSEC_OBJ_RELEASE(gpu_elem);
    assert( NULL == gpu_elem );
#endif // PARSEC_GPU_ALLOC_PER_TILE
}

static int
parsec_device_release_resources_prefetch_task(parsec_device_gpu_module_t* gpu_device,
                        parsec_gpu_task_t** out_task)
{
#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
#endif
    parsec_gpu_task_t *gpu_task = *out_task;
    (void)gpu_device;
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,  "GPU[%d:%s]: Releasing resources for task %s (%p with ec %p)",
                         gpu_device->super.device_index, gpu_device->super.name, parsec_device_describe_gpu_task(tmp, MAX_TASK_STRLEN, gpu_task),
                         gpu_task, gpu_task->ec);
    assert( PARSEC_GPU_TASK_TYPE_PREFETCH == gpu_task->task_type );
    PARSEC_DATA_COPY_RELEASE( gpu_task->ec->data[0].data_in);
    free( gpu_task->ec );
    gpu_task->ec = NULL;
    return 0;
}

#if defined(PARSEC_DEBUG_NOISIER)
static char *parsec_device_debug_advice_to_string(int advice)
{
    switch(advice) {
    case PARSEC_DEV_DATA_ADVICE_PREFETCH:
        return "Prefetch";
    case PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE:
        return "Set Preferred Device";
    case PARSEC_DEV_DATA_ADVICE_WARMUP:
        return "Mark data as recently used";
    default:
        assert(0);
        return "Undefined advice";
    }
}
#endif

int
parsec_device_data_advise(parsec_device_module_t *dev, parsec_data_t *data, int advice)
{
    parsec_device_gpu_module_t* gpu_device = (parsec_device_gpu_module_t*)dev;
#if defined(PARSEC_DEBUG_NOISIER)
    char buffer[64];
    if(NULL != data->dc) {
        data->dc->key_to_string(data->dc, data->key, buffer, 64);
    } else {
        snprintf(buffer, 64, "unbound data");
    }
#endif

    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,  "GPU[%d:%s]: User provides advice %s of %s (%p)",
                         gpu_device->super.device_index, gpu_device->super.name,
                         parsec_device_debug_advice_to_string(advice),
                         buffer,
                         data);

    switch(advice) {
    case PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE:
        data->preferred_device = dev->device_index;
        break;
    case PARSEC_DEV_DATA_ADVICE_PREFETCH:
        {
            if( parsec_type_contiguous(data->device_copies[ data->owner_device ]->dtt) != PARSEC_SUCCESS){
                parsec_warning( "GPU[%d:%s]: PARSEC_DEV_DATA_ADVICE_PREFETCH cannot be applied to non contiguous types @%s:%d",
                                gpu_device->super.device_index, gpu_device->super.name, __func__, __LINE__);
                return PARSEC_ERROR;
            }
            parsec_gpu_task_t* gpu_task = NULL;
            gpu_task = PARSEC_OBJ_NEW(parsec_gpu_task_t);
            gpu_task->task_type = PARSEC_GPU_TASK_TYPE_PREFETCH;
            gpu_task->ec = calloc(1, sizeof(parsec_task_t));
            PARSEC_OBJ_CONSTRUCT(gpu_task->ec, parsec_task_t);
            gpu_task->ec->task_class = &parsec_device_data_prefetch_tc;
            /* The pending heap compares gpu_task->priority, not gpu_task->ec->priority:
             * priority inheritance from ec normally happens in
             * parsec_device_kernel_scheduler(), which this direct-enqueue path bypasses.
             * Set it explicitly so this task is ranked the same as its ec priority. */
            gpu_task->priority = gpu_task->ec->priority;
            gpu_task->flow[0] = &parsec_device_data_prefetch_flow;
            gpu_task->flow_nb_elts[0] = data->device_copies[ data->owner_device ]->original->nb_elts;
            gpu_task->stage_in  = parsec_default_gpu_stage_in;
            gpu_task->stage_out = parsec_default_gpu_stage_out;
            PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Retain data copy %p [ref_count %d]",
                                 data->device_copies[ data->owner_device ],
                                 data->device_copies[ data->owner_device ]->super.super.obj_reference_count);
            PARSEC_OBJ_RETAIN(data->device_copies[ data->owner_device ]);
            gpu_task->ec->data[0].data_in = data->device_copies[ data->owner_device ];
            gpu_task->ec->data[0].data_out = NULL;
            gpu_task->ec->data[0].source_repo_entry = NULL;
            gpu_task->ec->data[0].source_repo = NULL;
            PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                 "GPU[%d:%s]: data copy %p [ref_count %d] linked to prefetch gpu task %p on GPU copy %p [ref_count %d]",
                                 gpu_device->super.device_index, gpu_device->super.name, gpu_task->ec->data[0].data_in, gpu_task->ec->data[0].data_in->super.super.obj_reference_count,
                                 gpu_task, gpu_task->ec->data[0].data_out);
            parsec_lifo_push( &(gpu_device->pending), (parsec_list_item_t*)gpu_task );
            return PARSEC_SUCCESS;
        }
        break;
    case PARSEC_DEV_DATA_ADVICE_WARMUP:
        return PARSEC_ERR_NOT_IMPLEMENTED;
        break;
    default:
        assert(0);
        return PARSEC_ERR_NOT_FOUND;
    }
    return PARSEC_SUCCESS;
}

/**
 * Register a taskpool with a device by checking that the device
 * supports the dynamic function required by the different incarnations.
 * If multiple devices of the same type exists we assume that all have
 * the same capabilities.
 */
int
parsec_device_taskpool_register(parsec_device_module_t* device,
                                parsec_taskpool_t* tp)
{
    parsec_device_gpu_module_t* gpu_device = (parsec_device_gpu_module_t*)device;
    int32_t rc = PARSEC_ERR_NOT_FOUND;
    uint32_t i, j;

    /**
     * Detect if a particular chore has a dynamic load dependency and if yes
     * load the corresponding module and find the function.
     */
    assert(PARSEC_DEV_IS_GPU(device->type));
    assert(tp->devices_index_mask & (1 << device->device_index));

    for( i = 0; i < tp->nb_task_classes; i++ ) {
        const parsec_task_class_t* tc = tp->task_classes_array[i];
        __parsec_chore_t* chores = (__parsec_chore_t*)tc->incarnations;
        for( j = 0; NULL != chores[j].hook; j++ ) {
            if( !(chores[j].type & device->type) )
                continue;
            if( NULL != chores[j].dyld_fn ) {
                /* the function has been set for another device of the same type */
                return PARSEC_SUCCESS;
            }
            if ( NULL == chores[j].dyld ) {
                chores[j].dyld_fn = NULL;  /* No dynamic support required for this kernel */
                rc = PARSEC_SUCCESS;
            } else {
                void* devf = gpu_device->find_incarnation(gpu_device, chores[j].dyld);
                if( NULL != devf ) {
                    chores[j].dyld_fn = devf;
                    rc = PARSEC_SUCCESS;
                }
            }
        }
    }
    if( PARSEC_SUCCESS != rc ) {
        tp->devices_index_mask &= ~(1 << device->device_index);  /* drop support for this device */
        parsec_debug_verbose(10, parsec_gpu_output_stream,
                             "Device %d:%s disabled for taskpool %d:%s (%p)", device->device_index, device->name,
                             tp->taskpool_id, tp->taskpool_name, tp);
    }
    return rc;
}

int
parsec_device_taskpool_unregister(parsec_device_module_t* device, parsec_taskpool_t* tp)
{
    (void)device; (void)tp;
    return PARSEC_SUCCESS;
}

/**
 * Attach a device to a PaRSEC context. A device can only be attached to
 * a single context at the time.
 */
int
parsec_device_attach( parsec_device_module_t* device, parsec_context_t* context )
{
    return parsec_mca_device_add(context, device);
}

/**
 * Detach a device from a context. Both the context and the device remain
 * valid, they are simply disconnected.
 * This function should only be called once all tasks and all data related to the
 * context has been removed from the device.
 */
int
parsec_device_detach( parsec_device_module_t* device, parsec_context_t* context )
{
    (void)context;
    return parsec_mca_device_remove(device);
}

/**
 * This function reserve the memory_percentage of the total device memory for PaRSEC.
 * This memory will be managed in chunks of size eltsize. However, multiple chunks
 * can be reserved in a single allocation.
 */
int
parsec_device_memory_reserve( parsec_device_gpu_module_t* gpu_device,
                              int           memory_percentage,
                              int           number_blocks,
                              size_t        eltsize )
{
    int rc;

    size_t alloc_size;
    size_t total_mem, initial_free_mem;
    size_t mem_elem_per_gpu = 0;

    rc = gpu_device->set_device(gpu_device);
    if(PARSEC_SUCCESS != rc)
        return rc;

    /* Determine how much memory we can allocate */
    rc = gpu_device->memory_info( gpu_device, &initial_free_mem, &total_mem );
    if(PARSEC_SUCCESS != rc)
        return rc;

    if( number_blocks != -1 ) {
        if( number_blocks == 0 ) {
            parsec_warning("GPU[%d:%s] Invalid argument: requesting 0 bytes of memory",
                           gpu_device->super.device_index, gpu_device->super.name);
            return PARSEC_ERROR;
        } else {
            alloc_size = number_blocks * eltsize;
        }
    } else {
        /* number_blocks == -1 means memory_percentage is used */
        alloc_size = (memory_percentage * initial_free_mem) / 100;
        /* round-up in eltsize */
        alloc_size = eltsize * ((alloc_size + eltsize - 1 ) / eltsize);
    }
    if( alloc_size >= initial_free_mem ) {
        /* Mapping more than 100% of GPU memory is obviously wrong
         * Mapping exactly 100% of the GPU memory ends up producing errors about __global__ function call is not configured
         * Mapping 95% works with low-end GPUs like 1060, how much to let available for gpu runtime, I don't know how to calculate */
        parsec_warning("GPU[%d:%s] Requested %zd bytes on GPU device, but only %zd bytes are available -- reducing allocation to 95%% of max available",
                       gpu_device->super.device_index, gpu_device->super.name, alloc_size, initial_free_mem);
        alloc_size = (95 * initial_free_mem) / 100;
        /* round-up in eltsize */
        alloc_size = eltsize * ((alloc_size + eltsize - 1 ) / eltsize);
    }
    if( alloc_size < eltsize ) {
        /* Handle another kind of jokers entirely, and cases of
         * not enough memory on the device */
        parsec_warning("GPU[%d:%s] Cannot allocate at least one element",
                       gpu_device->super.device_index, gpu_device->super.name);
        return PARSEC_ERROR;
    }

    /* The data copies describing the device memory are recycled through a mempool
     * owned by the device. Device copies are kept in the LRU for reuse (and only released
     * lazily once discarded), so their number grows with the data on the device: grow the
     * mempool in chunks instead of one malloc per copy. The mempool has a single thread
     * mempool, as copies are allocated by whichever thread manages the device and
     * released by any thread. The back pointer to the thread mempool is stored past the
     * end of the copy, where the copy's constructor does not overwrite it. */
    if( NULL == gpu_device->data_copy_mempool.thread_mempools ) {
        parsec_mempool_construct(&gpu_device->data_copy_mempool, PARSEC_OBJ_CLASS(parsec_data_copy_t),
                                 sizeof(parsec_data_copy_t) + sizeof(parsec_thread_mempool_t*),
                                 sizeof(parsec_data_copy_t), 1);
        parsec_mempool_set_elts_per_chunk(&gpu_device->data_copy_mempool, PARSEC_DEVICE_DATA_COPY_CHUNK);
    }

#if defined(PARSEC_GPU_ALLOC_PER_TILE)
    size_t free_mem = initial_free_mem;
    /*
     * We allocate a bunch of tiles that will be used
     * during the computations
     */
    while( (free_mem > eltsize )
           && ((total_mem - free_mem) < alloc_size) ) {
        parsec_gpu_data_copy_t* gpu_elem;
        void *device_ptr;

        rc = gpu_device->memory_allocate(gpu_device, eltsize, &device_ptr);
        if(PARSEC_SUCCESS != rc) {
            size_t _free_mem, _total_mem;
            gpu_device->memory_info(gpu_device, &_free_mem, &_total_mem );
            parsec_inform("GPU[%d:%s] Per context: free mem %zu total mem %zu (allocated tiles %zu)",
                          gpu_device->super.device_index, gpu_device->super.name,_free_mem, _total_mem, mem_elem_per_gpu);
            break;
        }
        gpu_elem = PARSEC_OBJ_NEW(parsec_data_copy_t, PARSEC_DEVICE_DATA_COPY_ALLOCATOR(gpu_device));
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                            "GPU[%d:%s] Allocate GPU copy %p [ref_count %d] for data [%p]",
                            gpu_device->super.device_index, gpu_device->super.name,gpu_elem, gpu_elem->super.obj_reference_count, NULL);
        gpu_elem->device_private = (void*)(long)device_ptr;
        gpu_elem->flags |= PARSEC_DATA_FLAG_PARSEC_OWNED;
        gpu_elem->device_index = gpu_device->super.device_index;
        mem_elem_per_gpu++;
        PARSEC_OBJ_RETAIN(gpu_elem);
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                            "GPU[%d:%s] Retain and insert GPU copy %p [ref_count %d] in LRU",
                            gpu_device->super.device_index, gpu_device->super.name, gpu_elem, gpu_elem->super.obj_reference_count);
        parsec_list_nolock_push_back( &gpu_device->gpu_mem_lru, (parsec_list_item_t*)gpu_elem );
        gpu_device->memory_info( gpu_device, &free_mem, &total_mem );
    }
    if( 0 == mem_elem_per_gpu && parsec_list_nolock_is_empty( &gpu_device->gpu_mem_lru ) ) {
        parsec_warning("GPU[%d:%s] Cannot allocate memory on GPU %s. Skip it!", gpu_device->super.device_index, gpu_device->super.name, gpu_device->super.name);
    }
    else {
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s] Allocate %zu tiles on the GPU memory",
                             gpu_device->super.device_index, gpu_device->super.name, mem_elem_per_gpu );
    }
    PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                         "GPU[%d:%s] Allocate %zu tiles on the GPU memory", gpu_device->super.device_index, gpu_device->super.name, mem_elem_per_gpu);
#else
    if( NULL == gpu_device->memory ) {
        void* base_ptr;

        rc = gpu_device->memory_allocate(gpu_device, alloc_size, &base_ptr);
        if(PARSEC_SUCCESS != rc) {
            parsec_warning("GPU[%d:%s] Allocating %zu bytes of memory on the GPU device failed (initial_free_mem was %zu)",
                           gpu_device->super.device_index, gpu_device->super.name, alloc_size, initial_free_mem);
            gpu_device->memory = NULL;
            parsec_mempool_destruct(&gpu_device->data_copy_mempool);
            return PARSEC_ERROR;
        }

        assert(alloc_size % eltsize == 0); /* we rounded up earlier... */
        mem_elem_per_gpu = alloc_size / eltsize;
        gpu_device->memory = zone_malloc_init( base_ptr, mem_elem_per_gpu, eltsize );
        if( gpu_device->memory == NULL ) {
            parsec_warning("GPU[%d:%s] Failed trying to allocate %zu bytes. We tried to do so based on an initial_free_mem of %zu bytes and elt_size of %zu bytes",
                           gpu_device->super.device_index, gpu_device->super.name, alloc_size, initial_free_mem, eltsize);
            parsec_mempool_destruct(&gpu_device->data_copy_mempool);
            return PARSEC_ERROR;
        }

        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                            "GPU[%d:%s] Allocate %zu segments of size %zu on the GPU memory",
                            gpu_device->super.device_index, gpu_device->super.name, mem_elem_per_gpu, eltsize );
    }
#endif
    gpu_device->mem_block_size = eltsize;
    gpu_device->mem_nb_blocks = mem_elem_per_gpu;

    return PARSEC_SUCCESS;
}

/**
 * Release discarded data copies from the LRU list.
 * Returns the number of discarded items released.
 */
static int parsec_device_memory_release_discarded(parsec_device_gpu_module_t* gpu_device,
                                                  parsec_list_t* list)
{
    parsec_list_item_t* item;
    int count = 0;

    if (gpu_device->super.nb_discarded == 0) {
        return 0;
    }

    /* Items are unlinked while iterating, so remember the successor before an
     * item is removed and released. An item must be removed from the list before
     * it is made a singleton (which resets its own links, not its neighbors') and
     * before it is released (which may free it). */
    for (item = PARSEC_LIST_ITERATOR_BEGIN(list);
         item != PARSEC_LIST_ITERATOR_END(list); ) {
        parsec_list_item_t* next = (parsec_list_item_t*)PARSEC_LIST_ITEM_NEXT(item);
        parsec_gpu_data_copy_t* gpu_copy = (parsec_gpu_data_copy_t*)item;
        parsec_data_t* original = gpu_copy->original;
        if (NULL != original) {
            parsec_data_copy_t *cpu_copy = original->device_copies[0];
            /* The device copy's own readers matter too: a copy that is the source of an
             * in-flight D2D transfer has a reader until the transfer-complete command
             * reaches this device, and that command still dereferences the copy. Readers
             * are taken without a lock, so claim the copy with the sentinel, as eviction does. */
            if (NULL != cpu_copy && (cpu_copy->flags & PARSEC_DATA_FLAG_DISCARDED) && cpu_copy->readers == 0
                && parsec_atomic_cas_int32(&gpu_copy->readers, 0, -PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL)) {
                count++;
                PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                    "Releasing discarded GPU copy %p from data %p", gpu_copy, original);
                parsec_list_nolock_remove(list, item);
                PARSEC_LIST_ITEM_SINGLETON(item);
                parsec_device_release_gpu_copy(gpu_device, gpu_copy);
            }
        }
        item = next;
    }
    parsec_atomic_fetch_sub_int64(&gpu_device->super.nb_discarded, count);
    return count;
}

static void parsec_device_memory_release_list(parsec_device_gpu_module_t* gpu_device,
                                              parsec_list_t* list)
{
    parsec_list_item_t* item;
    int num_discarded = 0;

    while(NULL != (item = parsec_list_nolock_pop_front(list)) ) {
        parsec_gpu_data_copy_t* gpu_copy = (parsec_gpu_data_copy_t*)item;
        parsec_data_t* original = gpu_copy->original;

        if (NULL != original) {
            parsec_data_copy_t *cpu_copy = original->device_copies[0];
            PARSEC_LIST_ITEM_SINGLETON(item);

            if (cpu_copy->flags & PARSEC_DATA_FLAG_DISCARDED) {
                num_discarded++;
                PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                    "Releasing discarded GPU copy %p from data %p", gpu_copy, original);
                parsec_device_release_gpu_copy(gpu_device, gpu_copy);
                continue;
            }
        }

        PARSEC_DEBUG_VERBOSE(35, parsec_gpu_output_stream,
                            "GPU[%d:%s] Release GPU copy %p (device_ptr %p) [ref_count %d: must be 1], attached to %p, in map %p",
                            gpu_device->super.device_index, gpu_device->super.name, gpu_copy, gpu_copy->device_private, gpu_copy->super.super.obj_reference_count,
                             original, (NULL != original ? original->dc : NULL));
        assert( gpu_copy->device_index == gpu_device->super.device_index );
        /* warn about device data that has not been pushed back to the host or was discarded */
        if( PARSEC_DATA_COHERENCY_OWNED == gpu_copy->coherency_state) {
            parsec_warning("GPU[%d:%s] still OWNS the master memory copy for data %d and it is discarding it!",
                           gpu_device->super.device_index, gpu_device->super.name, original->key);
        }
        assert(0 != (gpu_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) );

#if defined(PARSEC_GPU_ALLOC_PER_TILE)
        gpu_device->memory_free( gpu_copy->device_private );
        gpu_copy->device_private = NULL;

        /* At this point the data copies should have no attachment to a data_t. Thus,
         * before we get here (aka below parsec_fini), the destructor of the data
         * collection must have been called, releasing all the copies.
         */
        PARSEC_OBJ_RELEASE(gpu_copy); assert(NULL == gpu_copy);
#else
        parsec_device_release_gpu_copy(gpu_device, gpu_copy);
#endif
    }
    parsec_atomic_fetch_sub_int64(&gpu_device->super.nb_discarded, num_discarded);
}

static inline void parsec_device_drain_mem_inbox( parsec_device_gpu_module_t* gpu_device );

/**
 * This function only flushes the data copies pending in LRU, and checks
 * (in debug mode) that the entire allocated memory is free to use */
int
parsec_device_flush_lru( parsec_device_module_t *device )
{
    size_t in_use;
    parsec_device_gpu_module_t *gpu_device = (parsec_device_gpu_module_t*)device;
    /* Free all remaining memory on GPU */
#if !defined(NDEBUG)
    int64_t discarded_before = gpu_device->super.nb_discarded;
    size_t lru_len = 0, owned_len = 0;
    PARSEC_LIST_ITERATOR(&gpu_device->gpu_mem_lru, it, { (void)it; lru_len++; });
    PARSEC_LIST_ITERATOR(&gpu_device->gpu_mem_owned_lru, it, { (void)it; owned_len++; });
#endif
    /* copies handed back since the manager last drained the inbox */
    parsec_device_drain_mem_inbox(gpu_device);
    parsec_device_memory_release_list(gpu_device, &gpu_device->gpu_mem_lru);
#if !defined(NDEBUG)
    int64_t discarded_mid = gpu_device->super.nb_discarded;
#endif
    parsec_device_memory_release_list(gpu_device, &gpu_device->gpu_mem_owned_lru);
#if !defined(NDEBUG)
    if (gpu_device->super.nb_discarded != 0) {
        parsec_warning("GPU[%d:%s] flush_lru: nb_discarded %" PRId64 " before flush, %" PRId64 " after the read LRU (%zu items), %" PRId64 " after the owned LRU (%zu items)",
                       gpu_device->super.device_index, gpu_device->super.name, discarded_before, discarded_mid,
                       lru_len, gpu_device->super.nb_discarded, owned_len);
    }
#endif
    assert(gpu_device->super.nb_discarded == 0);
    parsec_device_free_workspace(gpu_device);
#if !defined(PARSEC_GPU_ALLOC_PER_TILE) && !defined(_NDEBUG)
    if( (in_use = zone_in_use(gpu_device->memory)) != 0 ) {
        parsec_warning("GPU[%d:%s] memory leak detected: %lu bytes still allocated on GPU",
                       device->device_index, device->name, in_use);
        zone_debug(gpu_device->memory, 0, parsec_gpu_output_stream, "flush_lru: ");
        assert(!in_use);
    }
#endif
    return PARSEC_SUCCESS;
}

/**
 * This function release the GPU memory reserved for this device.
 *
 * One has to notice that all the data available on the GPU is stored in one of
 * the two used to keep track of the allocated data, either the gpu_mem_lru or
 * the gpu_mem_owner_lru. Thus, going over all the elements in these two lists
 * should be enough to enforce a clean release.
 */
int
parsec_device_memory_release( parsec_device_gpu_module_t* gpu_device )
{
    int rc;

    parsec_gpu_dthread_stop(gpu_device);

    rc = gpu_device->set_device(gpu_device);
    if(PARSEC_SUCCESS != rc)
        return rc;

    parsec_device_flush_lru(&gpu_device->super);

    if( NULL != gpu_device->data_copy_mempool.thread_mempools ) {
        /* All data copies allocated by the device must have been released by
         * now: they keep the mempool as their allocator, and releasing one
         * once it is gone would fail far from the actual mistake. */
        uint64_t nb_in_use = parsec_mempool_destruct_in_use(&gpu_device->data_copy_mempool);
        if( 0 != nb_in_use ) {
            parsec_fatal("GPU[%d:%s]: %" PRIu64 " data copies allocated by the device are still in use",
                         gpu_device->super.device_index, gpu_device->super.name, nb_in_use);
        }
    }

#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
    assert( NULL != gpu_device->memory );
    void* ptr = zone_malloc_fini(&gpu_device->memory);
    rc = gpu_device->memory_free(gpu_device, ptr);
    if(PARSEC_SUCCESS != rc) {
        parsec_warning("GPU[%d:%s]: Failed to free the GPU backend memory.",
                       gpu_device->super.device_index, gpu_device->super.name);
        return rc;
    }
#endif

    return PARSEC_SUCCESS;
}

#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
/**
 * Allocate, with a single zone_malloc_batch() call, the device memory of all
 * flows of gpu_task that do not have a copy on the device yet. The resulting
 * pointers are stored in prealloc[flow index] (NULL for flows that need no new
 * copy or could not be allocated). The allocation is best effort: flows left
 * without memory go through the regular allocation and eviction path in
 * parsec_device_data_reserve_space().
 */
static void
parsec_device_data_prealloc_space( parsec_device_gpu_module_t* gpu_device,
                                   parsec_gpu_task_t *gpu_task,
                                   void **prealloc )
{
    parsec_task_t *this_task = gpu_task->ec;
    const parsec_flow_t *flow;
    parsec_data_t *master;
    void *ptrs[MAX_PARAM_COUNT];
    size_t sizes[MAX_PARAM_COUNT];
    int flows[MAX_PARAM_COUNT];
    int i, nb_items = 0, nb_allocated;

    for( i = 0; i < this_task->task_class->nb_flows; i++ ) {
        prealloc[i] = NULL;
        flow = gpu_task->flow[i];
        /* Skip CTL flows only */
        if(PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & flow->flow_flags)) continue;
        if( NULL == this_task->data[i].data_in ) continue;
        if( 0 == gpu_task->flow_nb_elts[i] ) continue;
        master = this_task->data[i].data_in->original;
        PARSEC_DATA_LOCK(master);
        if( NULL == PARSEC_DATA_GET_COPY(master, gpu_device->super.device_index) ) {
            flows[nb_items] = i;
            sizes[nb_items] = gpu_task->flow_nb_elts[i];
            nb_items++;
        }
        PARSEC_DATA_UNLOCK(master);
    }
    if( 0 == nb_items ) return;

    nb_allocated = zone_malloc_batch(gpu_device->memory, sizes, nb_items, ptrs);
    for( i = 0; i < nb_allocated; i++ ) {
        prealloc[flows[i]] = ptrs[i];
    }
}

/**
 * Release the preallocated device memory that has not been used by
 * parsec_device_data_reserve_space().
 */
static void
parsec_device_data_prealloc_release( parsec_device_gpu_module_t* gpu_device,
                                     void **prealloc, int nb_flows )
{
    void *ptrs[MAX_PARAM_COUNT];
    int i, nb_items = 0;

    for( i = 0; i < nb_flows; i++ ) {
        if( NULL == prealloc[i] ) continue;
        ptrs[nb_items++] = prealloc[i];
        prealloc[i] = NULL;
    }
    if( nb_items > 0 )
        zone_free_batch(gpu_device->memory, ptrs, nb_items);
}
#endif  /* !defined(PARSEC_GPU_ALLOC_PER_TILE) */

/**
 * Try to find memory space to move all data on the GPU. We attach a device_elem to
 * a memory_elem as soon as a device_elem is available. If we fail to find enough
 * available elements, we push all the elements handled during this allocation
 * back into the pool of available device_elem, to be picked up by another call
 * (this call will remove them from the current task).
 * The memory of all flows that need a new copy on the device is first allocated
 * in a single batch; flows that could not be served by the batch fall back to
 * individual allocations, evicting data from the LRU if necessary.
 * Returns:
 *   PARSEC_HOOK_RETURN_DONE:  All gpu_mem/mem_elem have been initialized
 *   PARSEC_HOOK_RETURN_NEXT:  The task needs to rescheduled
 */
static inline int
parsec_device_data_reserve_space( parsec_device_gpu_module_t* gpu_device,
                                  parsec_gpu_task_t *gpu_task )
{
    parsec_task_t *this_task = gpu_task->ec;
    parsec_gpu_data_copy_t* temp_loc[MAX_PARAM_COUNT], *gpu_elem, *lru_gpu_elem;
    parsec_data_t* master, *oldmaster;
    const parsec_flow_t *flow;
    int i, j, data_avail_epoch = 0, copy_readers_update = 0;
    parsec_gpu_data_copy_t *gpu_mem_lru_cycling = NULL;
#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
    void *prealloc[MAX_PARAM_COUNT];
#endif

    /* defensive (valgrind reported uninitialized accesses to temp_loc)*/
    memset(temp_loc, 0, sizeof(temp_loc));

#if defined(PARSEC_DEBUG_NOISIER)
    char task_name[MAX_TASK_STRLEN];
    parsec_task_snprintf(task_name, MAX_TASK_STRLEN, this_task);
#endif  /* defined(PARSEC_DEBUG_NOISIER) */

    (void)copy_readers_update; // potentially unused

#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
    parsec_device_data_prealloc_space(gpu_device, gpu_task, prealloc);
#endif

    /**
     * Parse all the input and output flows of data and ensure all have
     * corresponding data on the GPU available.
     */
    for( i = 0; i < this_task->task_class->nb_flows; i++ ) {
        flow = gpu_task->flow[i];
        assert( flow && (flow->flow_index == i) );

        /* Skip CTL flows only */
        if(PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & flow->flow_flags)) continue;

        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s]:%s: Investigating flow %s:%d flags %d",
                             gpu_device->super.device_index, gpu_device->super.name, task_name,
                             flow->name, i, flow->flow_flags);
        temp_loc[i] = NULL;
        if (this_task->data[i].data_in == NULL)
            continue;

        master   = this_task->data[i].data_in->original;
        PARSEC_DATA_LOCK(master);
        gpu_elem = PARSEC_DATA_GET_COPY(master, gpu_device->super.device_index);
        this_task->data[i].data_out = gpu_elem;

        /* There is already a copy on the device */
        if( NULL != gpu_elem ) {
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:%s: Flow %s:%i has a copy on the device %p%s",
                                 gpu_device->super.device_index, gpu_device->super.name, task_name,
                                 flow->name, i, gpu_elem,
                                 gpu_elem->data_transfer_status == PARSEC_DATA_STATUS_UNDER_TRANSFER ? " [in transfer]" : "");
            if ( gpu_elem->data_transfer_status == PARSEC_DATA_STATUS_UNDER_TRANSFER ) {
                /* The data is under transfer, which is fine for RO data since we always force an event
                 * at the end of this step so we do not need to have a special case for this. The forced
                 * event will ensure the data will be available on the GPU by the time this task will move
                 * to the next step. For WRITE flows, we have to abort here and come back later because
                 * transfer_ownership will bark at WRITE flows that are under transfer.
                 * Unless the transfer was started by this task in an earlier push attempt: it only
                 * completes once this task is pushed, and the stage-in of that flow is not repeated.
                 */
                if (0 != (PARSEC_FLOW_ACCESS_WRITE & flow->flow_flags) &&
                    0 == (gpu_task->staged_in & (1U << i))) {
                    this_task->data[i].data_out = NULL;
                    PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                        "GPU[%d:%s]:%s:\tWrite flow under transfer for copy %p",
                                        gpu_device->super.device_index, gpu_device->super.name, task_name,
                                        gpu_elem);
                    for (j = 0; j <= i; ++j) {
                        if (temp_loc[j] == NULL) continue;
                        if( 0 == (temp_loc[j]->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) continue;
                        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                            "GPU[%d:%s]:%s:\tAdd copy %p [ref_count %d] back to the LRU list",
                                            gpu_device->super.device_index, gpu_device->super.name, task_name,
                                            temp_loc[j], temp_loc[j]->super.super.obj_reference_count);
                        parsec_list_nolock_push_front(&gpu_device->gpu_mem_lru, (parsec_list_item_t*)temp_loc[j]);
                    }
                    PARSEC_DATA_UNLOCK(master);
#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
                    parsec_device_data_prealloc_release(gpu_device, prealloc, this_task->task_class->nb_flows);
#endif
                    stage_in_again[gpu_device->super.device_index][0]++;
                    return PARSEC_HOOK_RETURN_AGAIN;
                }

            }
            PARSEC_DATA_UNLOCK(master);
            continue;
        }

#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
        gpu_elem = PARSEC_OBJ_NEW(parsec_data_copy_t, PARSEC_DEVICE_DATA_COPY_ALLOCATOR(gpu_device));
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s]:%s: Allocate GPU copy %p sz %zu [ref_count %d] for data %p",
                             gpu_device->super.device_index, gpu_device->super.name, task_name,
                             gpu_elem, gpu_task->flow_nb_elts[i], gpu_elem->super.super.obj_reference_count, master);
        gpu_elem->flags = PARSEC_DATA_FLAG_PARSEC_OWNED | PARSEC_DATA_FLAG_PARSEC_MANAGED;
    malloc_data:
        copy_readers_update = 0;
        assert(0 != (gpu_elem->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) );
        if( NULL != prealloc[i] ) {
            /* use the memory allocated in the batch */
            gpu_elem->device_private = prealloc[i];
            prealloc[i] = NULL;
        } else {
            /* zone_malloc() returns NULL for a size of 0, which would be taken for a lack of
             * memory: allocate the smallest unit instead, a data of size 0 (e.g., an empty
             * buffer) would otherwise only find room by repurposing a copy of the LRU, and
             * never once the LRU is empty */
            gpu_elem->device_private = zone_malloc(gpu_device->memory,
                                                   gpu_task->flow_nb_elts[i] > 0 ? gpu_task->flow_nb_elts[i] : 1);
        }
        if( NULL == gpu_elem->device_private ) {
#endif

        find_another_data:
            temp_loc[i] = NULL;
            /* Look for a data_copy to free */
            lru_gpu_elem = (parsec_gpu_data_copy_t*)parsec_list_nolock_pop_front(&gpu_device->gpu_mem_lru);
            if( NULL == lru_gpu_elem ) {
                /* We can't find enough room on the GPU. Insert the tiles in the begining of
                 * the LRU (in order to be reused asap) and return with error.
                 */
            release_temp_and_return:
#if defined(PARSEC_DEBUG_NOISIER)
                PARSEC_DEBUG_VERBOSE(2, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:%s:\tRequest space on GPU failed for flow %s index %d/%d for task %s",
                                     gpu_device->super.device_index, gpu_device->super.name, task_name,
                                     flow->name, i, this_task->task_class->nb_flows, task_name );
#endif  /* defined(PARSEC_DEBUG_NOISIER) */
                for( j = 0; j <= i; j++ ) {
                    /* This flow could be a control flow */
                    if( NULL == temp_loc[j] ) continue;
                    /* This flow could be non-parsec-owned, in which case we can't reclaim it */
                    if( 0 == (temp_loc[j]->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) continue;
                    PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                         "GPU[%d:%s]:%s:\tAdd copy %p [ref_count %d] back to the LRU list",
                                         gpu_device->super.device_index, gpu_device->super.name, task_name,
                                         temp_loc[j], temp_loc[j]->super.super.obj_reference_count);
                    /* push them at the head to reach them again at the next iteration */
                    parsec_list_nolock_push_front(&gpu_device->gpu_mem_lru, (parsec_list_item_t*)temp_loc[j]);
                }
#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
                PARSEC_OBJ_RELEASE(gpu_elem);
#endif
                PARSEC_DATA_UNLOCK(master);
#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
                parsec_device_data_prealloc_release(gpu_device, prealloc, this_task->task_class->nb_flows);
#endif
                return PARSEC_HOOK_RETURN_NEXT;
            }
            /* A copy of discarded data is accounted for (nb_discarded) only once it is
             * detached for reuse below: until then it may still go back to an LRU (cycle,
             * readers, refcount), from where it is accounted for when it is released. */

            PARSEC_LIST_ITEM_SINGLETON(lru_gpu_elem);
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:%s: Evaluate LRU-retrieved GPU copy %p [ref_count %d] original %p",
                                 gpu_device->super.device_index, gpu_device->super.name, task_name,
                                 lru_gpu_elem, lru_gpu_elem->super.super.obj_reference_count,
                                 lru_gpu_elem->original);

            if( gpu_mem_lru_cycling == lru_gpu_elem ) {
                PARSEC_DEBUG_VERBOSE(2, parsec_gpu_output_stream,
                                     "GPU[%d:%s]: Cycle detected on allocating memory for %s",
                                     gpu_device->super.device_index, gpu_device->super.name, task_name);
                temp_loc[i] = lru_gpu_elem;  /* save it such that it gets pushed back into the LRU */
                goto release_temp_and_return;
            }

            /* If there are pending readers, let the gpu_elem loose. This is a weak coordination
             * protocol between here and the parsec_device_data_stage_in, where the readers don't necessarily
             * always remove the data from the LRU.
             */
            if( 0 != lru_gpu_elem->readers ) {
                PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:%s: Drop LRU-retrieved GPU copy %p [readers %d, ref_count %d] original %p",
                                     gpu_device->super.device_index, gpu_device->super.name, task_name,
                                     lru_gpu_elem, lru_gpu_elem->readers, lru_gpu_elem->super.super.obj_reference_count, lru_gpu_elem->original);
                /* We do not add the copy back into the LRU. This means that for now this copy is not
                 * tracked via the LRU (despite being only used in read mode) and instead is dangling
                 * on other tasks. Thus, it will eventually need to be added back into the LRU when
                 * current task using it completes.
                 */
                goto find_another_data;
            }
            /* It's also possible that the ref_count of that element is bigger than 1
             * In that case, it's because some task completion did not execute yet, and
             * we need to keep it in the list until it reaches 1.
             */
            if( lru_gpu_elem->super.super.obj_reference_count > 1 ) {
                /* It's also possible (although unlikely) that we livelock here:
                 * if gpu_mem_lru has *only* elements with readers == 0 but
                 * ref_count > 1, then we might pop/push forever. We save the
                 * earliest element found and if we see it again it means we
                 * run over the entire list without finding a suitable replacement.
                 * We need to make progress on something else. This remains safe for as long as the
                 * LRU is only modified by a single thread (in this case the current thread).
                 */
                PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:%s: Push back LRU-retrieved GPU copy %p [readers %d, ref_count %d] original %p",
                                     gpu_device->super.device_index, gpu_device->super.name, task_name,
                                     lru_gpu_elem, lru_gpu_elem->readers, lru_gpu_elem->super.super.obj_reference_count, lru_gpu_elem->original);
                assert(0 != (lru_gpu_elem->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) );
                parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
                gpu_mem_lru_cycling = (NULL == gpu_mem_lru_cycling) ? lru_gpu_elem : gpu_mem_lru_cycling;  /* update the cycle detector */
                goto find_another_data;
            }

            /* Make sure the new GPU element is clean and ready to be used */
            assert( master != lru_gpu_elem->original );
            if ( NULL != lru_gpu_elem->original ) {
                /* Let's check we're not trying to steal one of our own data */
                oldmaster = lru_gpu_elem->original;
                if( !PARSEC_DATA_TRYLOCK(oldmaster) ) {
                    /* Even if we have the lock on oldmaster, any other thread
                     * might be adding/removing other elements to the list, so we
                     * need to protect all accesses to gpu_mem_lru with the locked version */
                    assert(0 != (lru_gpu_elem->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) );
                    parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
                    gpu_mem_lru_cycling = (NULL == gpu_mem_lru_cycling) ? lru_gpu_elem : gpu_mem_lru_cycling;  /* update the cycle detector */
                    goto find_another_data;
                }
                for( j = 0; j < i; j++ ) {
                    if( NULL == this_task->data[j].data_in ) continue;
                    if( this_task->data[j].data_in->original == oldmaster ) {
                        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                             "GPU[%d:%s]:%s: Drop LRU-retrieved GPU copy %p [ref_count %d] already in use by same task %d:%d original %p",
                                             gpu_device->super.device_index, gpu_device->super.name, task_name,
                                             lru_gpu_elem, lru_gpu_elem->super.super.obj_reference_count, i, j, lru_gpu_elem->original);
                        /* If we are the owner of this tile we need to make sure it remains available for
                         * other tasks or we run in deadlock situations.
                         */
                        PARSEC_DATA_UNLOCK(oldmaster);
                        goto find_another_data;
                    }
                }
                /* There is still one last thing to ensure: if another accelerator uses this copy as a source
                 * for a d2d transfer it will mark it by atomically increasing the readers. So, we need to
                 * avoid altering the copy while they are using it, by protecting the access to the readers
                 * with a cas.
                 */
                if( !parsec_atomic_cas_int32(&lru_gpu_elem->readers, 0, -PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL) ) {
                    assert(lru_gpu_elem->readers > 0);
                    /* we can't use this copy, push it back */
                    parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
                    gpu_mem_lru_cycling = (NULL == gpu_mem_lru_cycling) ? lru_gpu_elem : gpu_mem_lru_cycling;  /* update the cycle detector */
                    PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                         "GPU[%d:%s]:%s: Push back LRU-retrieved GPU copy %p [readers %d, ref_count %d] original %p : Concurrent accesses",
                                         gpu_device->super.device_index, gpu_device->super.name, task_name,
                                         lru_gpu_elem, lru_gpu_elem->readers, lru_gpu_elem->super.super.obj_reference_count,
                                         lru_gpu_elem->original);
                    PARSEC_DATA_UNLOCK(oldmaster);
                    goto find_another_data;
                }
                /* A copy from the non-owned LRU may only be dropped if another copy holds this
                 * version of the data (with memory): checked under the data lock, and with the readers
                 * blocked by the sentinel, so no other device manager can change the copies meanwhile.
                 * If there is none, this copy is the only one with the data (e.g., an owned copy that
                 * became shared when another device read it): move it to the owned LRU instead, from
                 * where it is written back to the host before it is evicted. */
                /* Discarded data needs no write-back: its copy can always be reused. */
                const int oldmaster_discarded = (NULL != oldmaster->device_copies[0]) &&
                                                (oldmaster->device_copies[0]->flags & PARSEC_DATA_FLAG_DISCARDED);
                if( !oldmaster_discarded ) {
                    int other_copy = 0;
                    for( int t = 0; t < (int)parsec_nb_devices && !other_copy; t++ ) {
                        parsec_data_copy_t *c = oldmaster->device_copies[t];
                        if( NULL == c || c == (parsec_data_copy_t*)lru_gpu_elem ) continue;
                        if( PARSEC_DATA_COHERENCY_INVALID != c->coherency_state &&
                            c->version >= lru_gpu_elem->version &&
                            NULL != c->device_private ) other_copy = 1;
                    }
                    if( !other_copy ) {
                        /* release the readers again (others may have bumped them meanwhile) */
                        parsec_atomic_fetch_add_int32(&lru_gpu_elem->readers, PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL);
                        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                             "GPU[%d:%s]: LRU-retrieved GPU copy %p is the only copy of version %u of %p, moved to the owned LRU",
                                             gpu_device->super.device_index, gpu_device->super.name,
                                             lru_gpu_elem, lru_gpu_elem->version, oldmaster);
                        parsec_list_nolock_push_back(&gpu_device->gpu_mem_owned_lru, &lru_gpu_elem->super);
                        PARSEC_DATA_UNLOCK(oldmaster);
                        goto find_another_data;
                    }
                }
                copy_readers_update = PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL;
                /* The detach drops the copy's reference to oldmaster, which may be its last one.
                 * Checking the reference count beforehand cannot tell: the application drops its
                 * own reference without the lock (parsec_data_discard releases it after unlocking),
                 * so a count of 2 read here can be 1 by the time of the detach, which then frees
                 * oldmaster under the lock, and unlocking writes into the freed object (in a
                 * free-list, the lock overlaps the link to the next free object). Hold a reference
                 * across the unlock instead. */
                {
                    parsec_data_t *held = oldmaster;
                    PARSEC_OBJ_RETAIN(held);
                    parsec_data_copy_detach(oldmaster, lru_gpu_elem, gpu_device->super.device_index);
                    parsec_atomic_wmb();
                    PARSEC_DATA_UNLOCK(held);
                    PARSEC_OBJ_RELEASE(held);
                }
                if( oldmaster_discarded ) {
                    /* the copy of discarded data is reused: account for it (see above) */
                    parsec_atomic_fetch_dec_int64(&gpu_device->super.nb_discarded);
                }

                /* The data is not used, it's not one of ours, and it has been detached from the device
                 * so no other device can use it as a source for their copy : we can free it or reuse it */
                PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:%s:\ttask %s:%d repurpose copy %p [ref_count %d] to data %p instead of %p",
                                     gpu_device->super.device_index, gpu_device->super.name, task_name, this_task->task_class->name, i, lru_gpu_elem,
                                     lru_gpu_elem->super.super.obj_reference_count, master, oldmaster);
            }
            else {
                PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:%s:\ttask %s:%d found detached memory from previously destructed data %p",
                                     gpu_device->super.device_index, gpu_device->super.name, task_name, this_task->task_class->name, i, lru_gpu_elem);
                oldmaster = NULL;
            }
            gpu_device->super.nb_evictions++;
#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
            /* Let's free this space, and try again to malloc some space */
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:%s Release GPU copy %p (device_ptr %p) [ref_count %d: must be 1], attached to %p",
                                 gpu_device->super.device_index, gpu_device->super.name, task_name,
                                 lru_gpu_elem, lru_gpu_elem->device_private, lru_gpu_elem->super.super.obj_reference_count,
                                 oldmaster);
            parsec_device_release_gpu_copy(gpu_device, lru_gpu_elem);
            data_avail_epoch++;
            goto malloc_data;
        }
        PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                             "GPU[%d:%s] Succeeded Allocating GPU copy %p at real address %p [ref_count %d] for data %p",
                             gpu_device->super.device_index, gpu_device->super.name,
                             gpu_elem, gpu_elem->device_private, gpu_elem->super.super.obj_reference_count, master);
#if defined(PARSEC_PROF_TRACE)
        if((gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_MEM_USE) &&
                        (gpu_device->exec_stream[0]->prof_event_track_enable ||
                         gpu_device->exec_stream[1]->prof_event_track_enable)) {
            parsec_profiling_trace_flags(gpu_device->exec_stream[0]->profiling,
                                         parsec_gpu_allocate_memory_key, (int64_t)gpu_elem->device_private,
                                         gpu_device->super.device_index,
                                         &gpu_task->flow_nb_elts[i], PARSEC_PROFILING_EVENT_COUNTER|PARSEC_PROFILING_EVENT_HAS_INFO);
        }
#endif
#else
        gpu_elem = lru_gpu_elem;
        /* The readers must be manipulated via atomic operations to avoid race conditions
         * with threads that would use them as candidate for updating their own copies.
         */
        if (copy_readers_update != 0) {
            parsec_atomic_fetch_add_int32(&gpu_elem->readers, copy_readers_update);
        }
#endif

        /* Do not push it back into the LRU for now to prevent others from discovering
         * this copy and trying to acquire it. If we fail to find all the copies we need
         * we will push it back in the release_temp_and_return, otherwise they will become
         * available once properly updated.
         */
        gpu_elem->coherency_state = PARSEC_DATA_COHERENCY_INVALID;
        gpu_elem->version = UINT_MAX;  /* scrap value for now */
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                             "GPU[%d:%s]: GPU copy %p [ref_count %d] gets created with version 0",
                             gpu_device->super.device_index, gpu_device->super.name,
                             gpu_elem, gpu_elem->super.super.obj_reference_count);
        parsec_data_copy_attach(master, gpu_elem, gpu_device->super.device_index);
        this_task->data[i].data_out = gpu_elem;
        /* set the new datacopy type to the correct one */
        this_task->data[i].data_out->dtt = this_task->data[i].data_in->dtt;
        temp_loc[i] = gpu_elem;
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s]:%s: Retain and insert GPU copy %p [ref_count %d] in LRU",
                             gpu_device->super.device_index, gpu_device->super.name, task_name,
                             gpu_elem, gpu_elem->super.super.obj_reference_count);
        assert(0 != (gpu_elem->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) );
        // TODO: is this assert right?
        //assert(master->device_copies[0]->device_private == NULL ||
        //       master->device_copies[0]->coherency_state != PARSEC_DATA_COHERENCY_INVALID);
        PARSEC_DATA_UNLOCK(master);
    }
#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
    /* memory preallocated for flows that found a copy on the device in the meantime
     * (e.g., multiple flows of the task referring to the same data) */
    parsec_device_data_prealloc_release(gpu_device, prealloc, this_task->task_class->nb_flows);
#endif
    if( data_avail_epoch ) {
        gpu_device->data_avail_epoch++;
    }
    return PARSEC_HOOK_RETURN_DONE;
}

/**
 * @brief Generic fallback for parsec_device_memcpy_multi_async_fn_t: issues @p nb_items
 *    individual gpu->memcpy_async() calls. Stops at the first failure instead of
 *    submitting the remaining items: items already issued before the failure are
 *    genuinely queued on the stream (the caller must still account for them, e.g.
 *    by recording an event), so continuing past a failure would only grow that set
 *    without changing the overall (still-failing) outcome.
 *    Used by backends that do not (yet) provide a native batched copy primitive.
 */
int
parsec_device_generic_memcpy_multi_async(parsec_device_gpu_module_t *gpu, parsec_gpu_exec_stream_t *gpu_stream,
                                         void **dsts, void **srcs, size_t *sizes,
                                         parsec_device_transfer_direction_t *directions, int nb_items)
{
    int ret;

    for(int i = 0; i < nb_items; i++) {
        ret = gpu->memcpy_async(gpu, gpu_stream, dsts[i], srcs[i], sizes[i], directions[i]);
        if( PARSEC_SUCCESS != ret )
            return ret;
    }
    return PARSEC_SUCCESS;
}

/* Append the copies needed to stage in every flow set in flow_mask of gtask to
 * the parallel arrays dsts/srcs/sizes/directions, starting at index *nb_items.
 * The arrays must have room for MAX_PARAM_COUNT additional entries. Upon return
 * *nb_items accounts for the new entries and, if any entry was added, *dev is
 * the device that must issue the copies.
 */
static void
parsec_default_gpu_stage_in_collect(parsec_gpu_task_t                  *gtask,
                                    uint32_t                            flow_mask,
                                    void                              **dsts,
                                    void                              **srcs,
                                    size_t                             *sizes,
                                    parsec_device_transfer_direction_t *directions,
                                    int                                *nb_items,
                                    parsec_device_gpu_module_t        **dev)
{
    parsec_data_copy_t * source;
    parsec_data_copy_t * dest;
    parsec_device_gpu_module_t *src_dev;
    parsec_device_gpu_module_t *dst_dev;
    parsec_task_t *task = gtask->ec;
    size_t count;
    parsec_device_transfer_direction_t dir;
    int n = *nb_items;

    for(int i = 0; i < task->task_class->nb_flows; i++) {
        if( !(flow_mask & (1U << i)) ) continue;
        source = gtask->sources[i];
        assert(source->device_private != NULL);
        dest = task->data[i].data_out;
        src_dev = (parsec_device_gpu_module_t*)parsec_mca_device_get(source->device_index);
        dst_dev = (parsec_device_gpu_module_t*)parsec_mca_device_get(dest->device_index);

        if((src_dev->super.type & PARSEC_DEV_ANY_TYPE) == (dst_dev->super.type & PARSEC_DEV_ANY_TYPE)) {
            assert( src_dev->peer_access_mask & (1 << dst_dev->super.device_index) );
            dir = parsec_device_gpu_transfer_direction_d2d;
        } else {
            dir = parsec_device_gpu_transfer_direction_h2d;
        }

        count = (source->original->nb_elts <= dest->original->nb_elts) ?
            source->original->nb_elts : dest->original->nb_elts;
        if( 0 == count ) continue;  /* nothing to copy, and batched copies reject empty items */
        dsts[n]       = dest->device_private;
        srcs[n]       = source->device_private;
        sizes[n]      = count;
        directions[n] = dir;
        n++;
        /* All flows are batched into a single transfer issued on *dev, so they must
         * all target the same device (data_out is the copy reserved on the pushing device). */
        assert((NULL == *dev) || (*dev == dst_dev));
        *dev = dst_dev;
    }
    *nb_items = n;
}

/* Default stage_in function to transfer data to the GPU device.
 * Transfer the <count> contiguous bytes for every flow set in flow_mask from
 * task->data[i].data_in to task->data[i].data_out, as a single multi-item transfer.
 *
 * @param[in] task parsec_task_t containing task->data[i].data_in, task->data[i].data_out.
 * @param[in] flow_mask indicating task flows for which to transfer.
 * @param[in] gpu_stream parsec_gpu_exec_stream_t used for the transfer.
 *
 */
int
parsec_default_gpu_stage_in(parsec_gpu_task_t        *gtask,
                            uint32_t                  flow_mask,
                            parsec_gpu_exec_stream_t *gpu_stream)
{
    int ret, nb_items = 0;
    parsec_device_gpu_module_t *dst_dev = NULL;
    void *dsts[MAX_PARAM_COUNT];
    void *srcs[MAX_PARAM_COUNT];
    size_t sizes[MAX_PARAM_COUNT];
    parsec_device_transfer_direction_t directions[MAX_PARAM_COUNT];

    parsec_default_gpu_stage_in_collect(gtask, flow_mask, dsts, srcs, sizes, directions,
                                        &nb_items, &dst_dev);
    if( 0 == nb_items )
        return PARSEC_HOOK_RETURN_DONE;
    ret = dst_dev->memcpy_multi_async( dst_dev, gpu_stream, dsts, srcs, sizes, directions, nb_items );
    if(PARSEC_SUCCESS != ret)
        return PARSEC_HOOK_RETURN_ERROR;
    return PARSEC_HOOK_RETURN_DONE;
}

/* Append the copies needed to stage out every flow set in flow_mask of gtask to
 * the parallel arrays dsts/srcs/sizes/directions, starting at index *nb_items.
 * The arrays must have room for MAX_PARAM_COUNT additional entries. Upon return
 * *nb_items accounts for the new entries and, if any entry was added, *dev is
 * the device that must issue the copies.
 * Returns PARSEC_HOOK_RETURN_DONE, or PARSEC_HOOK_RETURN_ERROR if a host buffer
 * could not be allocated.
 */
static int
parsec_default_gpu_stage_out_collect(parsec_gpu_task_t                  *gtask,
                                     uint32_t                            flow_mask,
                                     void                              **dsts,
                                     void                              **srcs,
                                     size_t                             *sizes,
                                     parsec_device_transfer_direction_t *directions,
                                     int                                *nb_items,
                                     parsec_device_gpu_module_t        **dev)
{
    parsec_data_copy_t * source;
    parsec_data_copy_t * dest;
    parsec_device_gpu_module_t *dst_dev, *src_dev;
    parsec_task_t *task = gtask->ec;
    size_t count;
    parsec_device_transfer_direction_t dir;
    int i, n = *nb_items;

    for(i = 0; i < task->task_class->nb_flows; i++){
        if(flow_mask & (1U << i)){
            source = task->data[i].data_out;
            dest = source->original->device_copies[0];
            dst_dev = (parsec_device_gpu_module_t*)parsec_mca_device_get(dest->device_index);
            src_dev = (parsec_device_gpu_module_t*)parsec_mca_device_get(source->device_index);

            count = (source->original->nb_elts <= dest->original->nb_elts) ? source->original->nb_elts :
                        dest->original->nb_elts;
            if( 0 == count ) continue;  /* nothing to copy (and no host buffer to allocate) */
            if( (src_dev->super.type & PARSEC_DEV_ANY_TYPE) == (dst_dev->super.type & PARSEC_DEV_ANY_TYPE) ) {
                assert( src_dev->peer_access_mask & (1 << dst_dev->super.device_index) );
                dir = parsec_device_gpu_transfer_direction_d2d;
            } else {
                dir = parsec_device_gpu_transfer_direction_d2h;
                if (dest->device_private == NULL && dest->alloc_cb != NULL) {
                    /* under the data lock: the application (or another device pushing the same
                     * data out) may allocate the host memory at the same time, and a second
                     * allocation replaces the first while a transfer may already target it */
                    PARSEC_DATA_LOCK(source->original);
                    if (dest->device_private == NULL && dest->alloc_cb != NULL)
                        dest->alloc_cb(dest, 0); // allocate on host
                    PARSEC_DATA_UNLOCK(source->original);
                    PARSEC_DEBUG_VERBOSE(5, parsec_gpu_output_stream,
                                         "GPU[%d:%s]: Allocated host memory for CPU copy %p data %p ptr %p",
                                         src_dev->super.device_index, src_dev->super.name, dest, source->original, dest->device_private);
                }
                if (dest->device_private == NULL) {
                    parsec_warning("Application failed to allocate host memory for pushout data %p copy %p!", source->original, dest);
                    *nb_items = n;
                    return PARSEC_HOOK_RETURN_ERROR;
                }
            }
            dsts[n]       = dest->device_private;
            srcs[n]       = source->device_private;
            sizes[n]      = count;
            directions[n] = dir;
            n++;
            /* All flows are batched into a single transfer issued on *dev, so they must
             * all originate from the same device (data_out is the copy on the popping device). */
            assert((NULL == *dev) || (*dev == src_dev));
            *dev = src_dev;
        }
    }
    *nb_items = n;
    return PARSEC_HOOK_RETURN_DONE;
}

/* Default stage_out function to transfer data from the GPU device.
 * Transfer the <count> contiguous bytes for every flow set in flow_mask from
 * task->data[i].data_in to task->data[i].data_out, as a single multi-item transfer.
 *
 * @param[in] task parsec_task_t containing task->data[i].data_in, task->data[i].data_out.
 * @param[in] flow_mask indicating task flows for which to transfer.
 * @param[in] gpu_stream parsec_gpu_exec_stream_t used for the transfer.
 *
 */
int
parsec_default_gpu_stage_out(parsec_gpu_task_t        *gtask,
                             uint32_t                  flow_mask,
                             parsec_gpu_exec_stream_t *gpu_stream)
{
    int ret, nb_items = 0;
    parsec_device_gpu_module_t *src_dev = NULL;
    void *dsts[MAX_PARAM_COUNT];
    void *srcs[MAX_PARAM_COUNT];
    size_t sizes[MAX_PARAM_COUNT];
    parsec_device_transfer_direction_t directions[MAX_PARAM_COUNT];

    ret = parsec_default_gpu_stage_out_collect(gtask, flow_mask, dsts, srcs, sizes, directions,
                                               &nb_items, &src_dev);
    if( PARSEC_HOOK_RETURN_DONE != ret )
        return ret;
    if( 0 == nb_items )
        return PARSEC_HOOK_RETURN_DONE;
    ret = src_dev->memcpy_multi_async( src_dev, gpu_stream, dsts, srcs, sizes, directions, nb_items );
    if(PARSEC_SUCCESS != ret) {
        return PARSEC_HOOK_RETURN_ERROR;
    }
    return PARSEC_HOOK_RETURN_DONE;
}

/* Capacity of the copy descriptor arrays used to merge the default stage_in/stage_out
 * transfers of the tasks in a ring into batched copies. The arrays are flushed
 * whenever a task might not fit anymore.
 */
#define PARSEC_DEVICE_MAX_BATCH_COPIES (4 * MAX_PARAM_COUNT)

typedef struct parsec_device_copy_batch_s {
    int                                nb_items;
    int                                nb_tasks;
    parsec_gpu_task_t                 *tasks[PARSEC_DEVICE_MAX_BATCH_SIZE];  /**< tasks with copies in the batch */
    void                              *dsts[PARSEC_DEVICE_MAX_BATCH_COPIES];
    void                              *srcs[PARSEC_DEVICE_MAX_BATCH_COPIES];
    size_t                             sizes[PARSEC_DEVICE_MAX_BATCH_COPIES];
    parsec_device_transfer_direction_t directions[PARSEC_DEVICE_MAX_BATCH_COPIES];
} parsec_device_copy_batch_t;

/* Issue all pending copies of @p batch as a single batched copy on @p gpu_stream.
 * If the copy cannot be issued, all tasks that contributed copies to the batch get
 * @p error_rc as last_status.
 */
static void
parsec_device_copy_batch_flush(parsec_device_gpu_module_t *gpu_device,
                               parsec_device_copy_batch_t *batch,
                               parsec_gpu_exec_stream_t   *gpu_stream,
                               int                         error_rc)
{
    int rc;

    if( 0 != batch->nb_items ) {
        rc = gpu_device->memcpy_multi_async(gpu_device, gpu_stream, batch->dsts, batch->srcs,
                                            batch->sizes, batch->directions, batch->nb_items);
        if( PARSEC_SUCCESS != rc ) {
            parsec_warning("GPU[%d:%s]: batched copy of %d items for %d tasks failed rc=%d @%s:%d",
                           gpu_device->super.device_index, gpu_device->super.name,
                           batch->nb_items, batch->nb_tasks, rc, __func__, __LINE__);
            for( int i = 0; i < batch->nb_tasks; i++ ) {
                batch->tasks[i]->last_status = error_rc;
            }
        }
    }
    batch->nb_items = 0;
    batch->nb_tasks = 0;
}

/**
 * If the most current version of the data is not yet available on the GPU memory
 * decide whether a transfer is needed, and if so mark this flow's bit in
 * *transfer_mask. The caller is responsible for issuing the actual gpu_task->stage_in
 * call (once, covering every flow whose bit got set) after all flows have been decided.
 * Returns hook special return codes or a positive number:
 *    HOOK_DONE: The most recent version of the data is already available on the GPU
 *    1: A transfer is needed (bit set in *transfer_mask) or already scheduled
 *   HOOK_AGAIN: Retry this flow later, no ownership/coherency state has changed
 */
static inline int
parsec_device_data_stage_in( parsec_device_gpu_module_t* gpu_device,
                             const parsec_flow_t *flow,
                             parsec_data_pair_t* task_data,
                             parsec_gpu_task_t *gpu_task,
                             parsec_gpu_exec_stream_t *gpu_stream,
                             uint32_t *transfer_mask )
{
    int32_t type = flow->flow_flags;
    parsec_data_copy_t *candidate = task_data->data_in;  /* best candidate for now */
    parsec_data_t* original = candidate->original;
    parsec_gpu_data_copy_t* gpu_elem = task_data->data_out;
    size_t nb_elts = gpu_task->flow_nb_elts[flow->flow_index];
    int transfer_from = -1;

    if( gpu_task->task_type == PARSEC_GPU_TASK_TYPE_PREFETCH ) {
        PARSEC_DEBUG_VERBOSE(5, parsec_gpu_output_stream,
                             "GPU[%d:%s]: Prefetch task %p is staging in",
                             gpu_device->super.device_index, gpu_device->super.name, gpu_task);
    }

    PARSEC_DATA_LOCK(original);

    gpu_task->sources[flow->flow_index] = candidate;  /* default source for the transfer */
    /**
     * If the data will be accessed in write mode, remove it from any GPU data management
     * lists until the task is completed.
     */
    if( PARSEC_FLOW_ACCESS_WRITE & type ) {
        if (gpu_elem->readers > 0 ) {
            if( !((1 == gpu_elem->readers) && (PARSEC_FLOW_ACCESS_READ & type)) ) {
                parsec_warning("GPU[%d:%s]:\tWrite access to data copy %p [ref_count %d] with existing readers [%d]\n"
                               "\tPossible anti-dependency, or concurrent accesses: please prevent that with CTL dependencies\n",
                               gpu_device->super.device_index, gpu_device->super.name, gpu_elem, gpu_elem->super.super.obj_reference_count, gpu_elem->readers);
            }
        }
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\tDetach writable GPU copy %p [ref_count %d] from any lists",
                             gpu_device->super.device_index, gpu_device->super.name, gpu_elem, gpu_elem->super.super.obj_reference_count);
        /* make sure the element is not in any tracking lists */
        parsec_list_item_ring_chop((parsec_list_item_t*)gpu_elem);
        PARSEC_LIST_ITEM_SINGLETON(gpu_elem);
    }

    transfer_from = parsec_data_start_transfer_ownership_to_copy(original, gpu_device->super.device_index, (uint8_t)type);

#if 0
    // JS: this case should be handled by transfer-ownership because the host copy should be invalid if its version is 0
    /* If data is from NEW (it doesn't have a source_repo_entry and is not a direct data collection reference),
     * and nobody has touched it yet, then we don't need to pull it in, we have created it already, that's enough. */
    /*
     * TODO: this test is not correct for anything but PTG
     */
    if( (NULL == task_data->source_repo_entry) &&
        (NULL == task_data->data_in->original->dc) &&
        (0 == task_data->data_in->version) )
        transfer_from = -1;
#endif // 0

    /* Update the transferred required_data_in size */
    gpu_device->super.required_data_in += original->nb_elts;

    if( -1 == transfer_from ) {  /* Do not need to be transferred */
        gpu_elem->data_transfer_status = PARSEC_DATA_STATUS_COMPLETE_TRANSFER;

        parsec_data_end_transfer_ownership_to_copy(original, gpu_device->super.device_index, (uint8_t)type);

        if( (PARSEC_FLOW_ACCESS_WRITE & type) && (gpu_task->task_type != PARSEC_GPU_TASK_TYPE_PREFETCH) ) {
            gpu_elem->version = candidate->version + 1;
        }

        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\t\tNO Move for data copy %p v%d [ref_count %d, key %x]",
                             gpu_device->super.device_index, gpu_device->super.name,
                             gpu_elem, gpu_elem->version, gpu_elem->super.super.obj_reference_count, original->key);
        PARSEC_DATA_UNLOCK(original);
        /* TODO: data keeps the same coherence flags as before */
        return PARSEC_HOOK_RETURN_DONE;
    }
    /* If it is already under transfer, don't schedule the transfer again.
     * This happens if the task refers twice (or more) to the same input flow */
    if( gpu_elem->data_transfer_status == PARSEC_DATA_STATUS_UNDER_TRANSFER ) {
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\t\tMove data copy %p [ref_count %d, key %x] of %zu bytes: data copy is already under transfer, ignoring double request",
                             gpu_device->super.device_index, gpu_device->super.name,
                             gpu_elem, gpu_elem->super.super.obj_reference_count, original->key, nb_elts);
        PARSEC_DATA_UNLOCK(original);
        return 1;  /* positive returns have special meaning and are used for optimizations */
    }

    /* Try to find an alternate source, to avoid always transferring from the host to the device.
     * Current limitations: only for read-only data used read-only on the hosting GPU. */
    parsec_device_gpu_module_t *candidate_dev = (parsec_device_gpu_module_t*)parsec_mca_device_get( candidate->device_index );
    if( (PARSEC_FLOW_ACCESS_READ & type) && !(PARSEC_FLOW_ACCESS_WRITE & type) ) {
        int potential_alt_src = 0;
        PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\tSelecting candidate data copy %p [ref_count %d] on data %p",
                             gpu_device->super.device_index, gpu_device->super.name, task_data->data_in, task_data->data_in->super.super.obj_reference_count, original);
        if( (gpu_device->super.type & PARSEC_DEV_ANY_TYPE) == (candidate_dev->super.type & PARSEC_DEV_ANY_TYPE) ) {
            if( gpu_device->peer_access_mask & (1 << candidate_dev->super.device_index) ) {
                /* We can directly do D2D, so let's skip the selection */
                PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\tskipping candidate lookup: data_in copy %p on %s has PEER ACCESS",
                                     gpu_device->super.device_index, gpu_device->super.name, task_data->data_in, candidate_dev->super.name);
                goto src_selected;
            }
        }

        /* If gpu_elem is not invalid, then it is already there and the right version,
         * and we're not going to transfer from another source, skip the selection */
        if( gpu_elem->coherency_state != PARSEC_DATA_COHERENCY_INVALID ) {
            PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:\tskipping candidate lookup: VALID COPY for %p already on this GPU at %p",
                                 gpu_device->super.device_index, gpu_device->super.name, task_data->data_in, gpu_elem);
            goto src_selected;
        }

        for(int t = 1; t < (int)parsec_nb_devices; t++) {
            parsec_device_gpu_module_t *target = (parsec_device_gpu_module_t*)parsec_mca_device_get(t);
            if( !(gpu_device->peer_access_mask & (1 << target->super.device_index)) ) {
                PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\tskipping device: %s has NO PEER ACCESS",
                                     gpu_device->super.device_index, gpu_device->super.name, target->super.name);
                continue;
            }
            assert( PARSEC_DEV_IS_GPU(target->super.type) );

            candidate = original->device_copies[t];
            if( (NULL == candidate) || (candidate->version < task_data->data_in->version) ) {
                PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\tcopy %p:%d cannot be a candidate VERSION MISMATCH with %p:%d",
                                     gpu_device->super.device_index, gpu_device->super.name,
                                     candidate, candidate?(int)candidate->version:-1, task_data->data_in, task_data->data_in->version);
                continue;
            }

            PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:\tData copy %p [ref_count %d] on GPU device %d is a potential alternative source for data_in %p on data %p",
                                 gpu_device->super.device_index, gpu_device->super.name, candidate, candidate->super.super.obj_reference_count, target->super.device_index, task_data->data_in, original);
            if(PARSEC_DATA_COHERENCY_INVALID == candidate->coherency_state) {
                /* We're already pulling this data on candidate...
                 * If there is another candidate that already has it, we'll use
                 * that one; otherwise, we'll fall back on the CPU version. */
                potential_alt_src = 1;
                PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\tData copy %p [ref_count %d] on GPU device %d is invalid, continuing to look for alternatives",
                                     gpu_device->super.device_index, gpu_device->super.name, candidate, candidate->super.super.obj_reference_count, target->super.device_index);
                continue;
            }
            /* We have a candidate for the d2d transfer. */
            int readers = parsec_atomic_fetch_inc_int32(&candidate->readers);
            if( readers >= 0 ) {
                parsec_atomic_rmb();
                /* Coordination protocol with the owner of the candidate. If the owner had repurposed the copy, by the
                 * time we succesfully increase the readers, the device copy will be associated with a different data.
                 */
                if( (candidate->original == original) && (candidate->version >= task_data->data_in->version) ) {
                    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                         "GPU[%d:%s]:\tData copy %p [ref_count %d] on PaRSEC device %s is the best candidate to do Device to Device copy, increasing its readers to %d",
                                         gpu_device->super.device_index, gpu_device->super.name, candidate, candidate->super.super.obj_reference_count, target->super.name, candidate->readers+1);
                    candidate_dev = target;
                    goto src_selected;
                }
            }
            PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:\tCandidate %p [ref_count %d] on PaRSEC device %s is being repurposed by owner device. Looking for another candidate",
                                 gpu_device->super.device_index, gpu_device->super.name, candidate, candidate->super.super.obj_reference_count, target->super.name);
            /* We are trying to use a candidate that is repurposed by the owner device. Let's find another one */
            parsec_atomic_fetch_add_int32(&candidate->readers, -1);
        }
        if( potential_alt_src ) {
            parsec_data_copy_t *cpu_copy = original->device_copies[0];

            /* We found a potential GPU source, but it is not ready now. The
             * CPU fallback is safe only if the host copy is a ready copy of the
             * version this task expects; otherwise, retry the task later. */
            if( (NULL == cpu_copy) ||
                (cpu_copy->version != task_data->data_in->version) ||
                (PARSEC_DATA_COHERENCY_INVALID == cpu_copy->coherency_state) ||
                (PARSEC_DATA_STATUS_UNDER_TRANSFER == cpu_copy->data_transfer_status) ||
                (NULL == cpu_copy->device_private) ) {
                PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\tThere is a potential alternative source for data_in %p [ref_count %d] in original %p to go in copy %p [ref_count %d], but neither the GPU nor the CPU copy is ready; retry later",
                                     gpu_device->super.device_index, gpu_device->super.name, task_data->data_in, task_data->data_in->super.super.obj_reference_count, original, gpu_elem, gpu_elem->super.super.obj_reference_count);
                /* parsec_data_start_transfer_ownership_to_copy() above has already counted
                 * this task as a reader of gpu_elem: undo that (and the accounting), the
                 * retry will start the transfer of ownership again. The other changes it
                 * made are harmless to leave: older OWNED copies became INVALID, EXCLUSIVE
                 * copies (clean) became SHARED, and gpu_elem was marked INVALID. */
                parsec_atomic_fetch_sub_int32(&gpu_elem->readers, 1);
                gpu_device->super.required_data_in -= original->nb_elts;
                PARSEC_DATA_UNLOCK(original);
                stage_in_again[gpu_device->super.device_index][1]++;
                return PARSEC_HOOK_RETURN_AGAIN;
            }

            /* We found a potential alternative source, but it's not ready now.
             * Use the CPU copy because it has the expected version. */
            /** TODO: when considering RW accesses, don't forget to chop gpu_elem
             *        from its queue... */
            PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:\tThere is a potential alternative source for data_in %p [ref_count %d] in original %p to go in copy %p [ref_count %d], but it is not ready, falling back on CPU source",
                                 gpu_device->super.device_index, gpu_device->super.name, task_data->data_in, task_data->data_in->super.super.obj_reference_count, original, gpu_elem, gpu_elem->super.super.obj_reference_count);
        }

        /* We fall back on the CPU copy */
        candidate = original->device_copies[0];
        candidate_dev = (parsec_device_gpu_module_t*)parsec_mca_device_get( candidate->device_index );
    }

 src_selected:
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]:\t\tMove %s data copy %p [ref_count %d, key %x] of %zu bytes\t(src dev: %d, v:%d, ptr:%p, copy:%p [ref_count %d, under_transfer: %d, coherency_state: %d] / dst dev: %d, v:%d, ptr:%p)",
                         gpu_device->super.device_index, gpu_device->super.name,
                         PARSEC_DEV_IS_GPU(candidate_dev->super.type) ? "D2D": "H2D",
                         gpu_elem, gpu_elem->super.super.obj_reference_count, original->key, nb_elts,
                         candidate_dev->super.device_index, candidate->version, (void*)candidate->device_private,
                         candidate, candidate->super.super.obj_reference_count, candidate->data_transfer_status, candidate->coherency_state,
                         gpu_device->super.device_index, gpu_elem->version, (void*)gpu_elem->device_private);

#if defined(PARSEC_PROF_TRACE)
    if( gpu_stream->prof_event_track_enable  ) {
        parsec_profile_data_collection_info_t info;

        if( NULL != original->dc ) {
            info.desc    = original->dc;
            info.data_id = original->key;
        } else {
            assert( PARSEC_GPU_TASK_TYPE_PREFETCH != gpu_task->task_type );
            info.desc    = (parsec_dc_t*)original;
            info.data_id = -1;
        }
        gpu_task->prof_key_end = -1;

        if( PARSEC_GPU_TASK_TYPE_PREFETCH == gpu_task->task_type && (gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_PREFETCH) ) {
            gpu_task->prof_key_end = parsec_gpu_prefetch_key_end;
            gpu_task->prof_event_id = (int64_t)gpu_elem->device_private;
            gpu_task->prof_tp_id = gpu_device->super.device_index;
            PARSEC_PROFILING_TRACE(gpu_stream->profiling,
                                   parsec_gpu_prefetch_key_start,
                                   gpu_task->prof_event_id,
                                   gpu_task->prof_tp_id,
                                   &info);
        }
        if(PARSEC_GPU_TASK_TYPE_PREFETCH != gpu_task->task_type && (gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_DATA_IN) ) {
            PARSEC_PROFILING_TRACE(gpu_stream->profiling,
                                   parsec_gpu_movein_key_start,
                                   (int64_t)gpu_elem->device_private,
                                   gpu_device->super.device_index,
                                   &info);
        }
        if(gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_MEM_USE) {
            parsec_device_gpu_memory_prof_info_t _info;
            _info.size = (uint64_t)nb_elts;
            _info.data_key = gpu_elem->original->key;
            _info.dc_id = (uint64_t)(gpu_elem->original->dc);
            parsec_profiling_trace_flags(gpu_stream->profiling,
                                         parsec_gpu_use_memory_key_start, (uint64_t)
                                         gpu_elem->device_private,
                                         gpu_device->super.device_index, &_info,
                                         PARSEC_PROFILING_EVENT_HAS_INFO);
        }
    }
#endif
    gpu_task->sources[flow->flow_index] = candidate;  /* save the candidate for release on transfer completion */
    /* Mark this flow as needing a transfer from the source device; the caller issues
     * the actual gpu_task->stage_in call once, covering every flow marked this way. */
    assert(flow->flow_index < (sizeof(*transfer_mask)*8));
    *transfer_mask |= (1U << flow->flow_index);
    assert(candidate_dev->super.device_index < gpu_device->super.data_in_array_size);
    gpu_device->super.data_in_from_device[candidate_dev->super.device_index] += nb_elts;
    if( PARSEC_GPU_TASK_TYPE_KERNEL == gpu_task->task_type )
        gpu_device->super.nb_data_faults += nb_elts;

    /* We assign the version of the data preemptively (i.e. before the task is executing)
     * For read-only data, the GPU copy will get the same version as the source
     * For write-only or read-write data, we increment the version number.
     * The copy is still invalid & marked to be under transfer until the transfer_ownership is ended */
    assert((gpu_elem->version != candidate->version) || (gpu_elem->data_transfer_status == PARSEC_DATA_STATUS_NOT_TRANSFER));
    if( (PARSEC_FLOW_ACCESS_WRITE & type) && (gpu_task->task_type != PARSEC_GPU_TASK_TYPE_PREFETCH) )
        gpu_elem->version = candidate->version + 1;
    else
        gpu_elem->version = candidate->version;
    gpu_elem->data_transfer_status = PARSEC_DATA_STATUS_UNDER_TRANSFER;
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]: GPU copy %p [ref_count %d] gets the version %d from copy %p version %d [ref_count %d]",
                         gpu_device->super.device_index, gpu_device->super.name,
                         gpu_elem, gpu_elem->super.super.obj_reference_count, gpu_elem->version, candidate, candidate->version, candidate->super.super.obj_reference_count);

    PARSEC_DATA_UNLOCK(original);
    return 1;  /* positive returns have special meaning and are used for optimizations */
}

static inline int
parsec_gpu_task_is_singleton(parsec_gpu_task_t *task)
{
    parsec_list_item_t *item = &task->list_item;

#if defined(PARSEC_DEBUG_PARANOID)
    if( ((parsec_list_item_t *)(void *)0xdeadbeefL == item->list_next) ||
        ((parsec_list_item_t *)(void *)0xdeadbeefL == item->list_prev) ) {
        return 0;
    }
#endif
    return (item->list_next == item) && (item->list_prev == item);
}

static inline int
parsec_gpu_task_selected_chore_allows_batch(parsec_task_t *task,
                                            parsec_device_module_t *device);

/* Returns true if @p stream is an execution stream (not the h2d or d2h stream) */
static inline bool
parsec_gpu_stream_is_exec(parsec_device_gpu_module_t *gpu_device,
                          parsec_gpu_exec_stream_t *stream)
{
    return (stream != gpu_device->exec_stream[0]) && (stream != gpu_device->exec_stream[1]);
}

static void
parsec_device_exec_ready_push(parsec_device_gpu_module_t *gpu_device,
                              parsec_gpu_task_t *task);

static inline void
parsec_gpu_stream_push_pending(parsec_device_gpu_module_t *gpu_device,
                               parsec_gpu_exec_stream_t *stream,
                               parsec_gpu_task_t *task)
{
    /* Tasks headed for the execution stage are not bound to an execution stream:
     * they wait in the device-wide exec_ready table until a stream takes them. */
    if( parsec_gpu_stream_is_exec(gpu_device, stream) ) {
        parsec_device_exec_ready_push(gpu_device, task);
        return;
    }
    /* A completed batched kernel returns a proper task ring. Preserve that
     * order when feeding the tasks to the next stream.
     */
    if( !parsec_gpu_task_is_singleton(task) ) {
        parsec_list_nolock_chain_back(stream->fifo_pending, &task->list_item);
        return;
    }
    /* We prioritize internal tasks by pushing them to the front of the queue.
     * Kernels will be handled in the order in which they arrive. */
    if (task->task_type != PARSEC_GPU_TASK_TYPE_KERNEL) {
        parsec_list_nolock_push_front(stream->fifo_pending, (parsec_list_item_t*)task);
    } else if (stream == gpu_device->exec_stream[0] && 0 == parsec_device_check_space_needed(gpu_device, task)) {
        /**
         * Push this task to the front if it has all inputs ready.
         * The sorting is only relevant for stream 0 where we handle inputs.
         * For other streams, we just push the task to the end of the queue.
         */
        parsec_list_nolock_push_front(stream->fifo_pending, (parsec_list_item_t*)task);
    } else {
        parsec_list_nolock_push_back(stream->fifo_pending, &task->list_item);
    }
}

static inline int
parsec_gpu_task_selected_chore_allows_batch(parsec_task_t *task,
                                            parsec_device_module_t *device)
{
    const __parsec_chore_t *chore;

    if( (NULL == task) ||
        (NULL == task->task_class) ||
        (NULL == device) ||
        (task->selected_device != device) ||
        (task->selected_chore < 0) ) {
        return 0;
    }

    chore = &task->task_class->incarnations[task->selected_chore];
    return (PARSEC_DEV_NONE != (chore->type & PARSEC_DEV_ANY_TYPE)) &&
           (0 != (chore->type & device->type)) &&
           (0 != (chore->type & PARSEC_DEV_CHORE_ALLOW_BATCH));
}

/**
 * Returns 1 if the two tasks belong to the same batch group: tasks of a group move
 * together through the device stages and compete for a single batch. Tasks with a
 * batch_key belong to the group of their key, the other tasks to the group of the
 * hook of their selected incarnation.
 */
static inline int parsec_gpu_task_same_batch(parsec_gpu_task_t *task1, parsec_gpu_task_t *task2)
{
    parsec_task_t *t1 = task1->ec;
    parsec_task_t *t2 = task2->ec;

    if( (NULL != task1->batch_key) || (NULL != task2->batch_key) ) {
        return task1->batch_key == task2->batch_key;
    }
    if( (NULL == t1) ||
        (NULL == t1->task_class) ||
        (NULL == t2) ||
        (NULL == t2->task_class) ||
        (t1->selected_chore != t2->selected_chore) ||
        (t1->task_class->incarnations[t1->selected_chore].hook != t2->task_class->incarnations[t2->selected_chore].hook) ) {
        return 0;
    }

    return 1;
}

/*
 * Kernels waiting for an execution stream.
 *
 * Kernels that completed the stage-in are not bound to an execution stream up
 * front: they wait in the exec_ready table of the device until an execution
 * stream takes them (see parsec_device_exec_ready_grab()). Batchable kernels are
 * kept per batch group (see parsec_gpu_task_same_batch()), so that a batch head
 * collects the tasks of its group from a single queue, and a head parked by
 * PARSEC_HOOK_RETURN_BATCH_WAIT waits in its group. The other kernels share a
 * single queue. Only the thread managing the device accesses the table.
 */
typedef struct parsec_gpu_batch_group_s {
    struct parsec_gpu_batch_group_s *next;
    const void        *batch_key;  /* key of the group, or NULL if grouped by hook */
    parsec_hook_t     *hook;       /* hook of the selected incarnation, if grouped by hook */
    int32_t            chore;      /* selected incarnation, if grouped by hook */
    int32_t            nb_tasks;   /* number of tasks in tasks */
    parsec_list_t      tasks;      /* tasks of the group waiting for an execution stream, in arrival order */
    parsec_gpu_task_t *parked;     /* head (with its followers) parked by PARSEC_HOOK_RETURN_BATCH_WAIT */
    uint64_t           visit;      /* visit of the execution streams during which the head was parked */
} parsec_gpu_batch_group_t;

typedef struct parsec_gpu_exec_ready_s {
    parsec_list_t             tasks;        /* kernels that cannot be batched, in arrival order */
    parsec_gpu_batch_group_t *groups;       /* groups with waiting tasks or a parked head */
    parsec_gpu_batch_group_t *free_groups;  /* recycled groups */
    int32_t                   nb_tasks;     /* tasks waiting, parked batches excluded */
    uint64_t                  visit;        /* counts the visits of the execution streams */
} parsec_gpu_exec_ready_t;

static parsec_gpu_exec_ready_t*
parsec_device_exec_ready_get(parsec_device_gpu_module_t *gpu_device)
{
    parsec_gpu_exec_ready_t *ready = gpu_device->exec_ready;

    if( NULL == ready ) {
        ready = (parsec_gpu_exec_ready_t*)calloc(1, sizeof(parsec_gpu_exec_ready_t));
        PARSEC_OBJ_CONSTRUCT(&ready->tasks, parsec_list_t);
        gpu_device->exec_ready = ready;
    }
    return ready;
}

void
parsec_device_exec_ready_fini(parsec_device_gpu_module_t *gpu_device)
{
    parsec_gpu_exec_ready_t *ready = gpu_device->exec_ready;
    parsec_gpu_batch_group_t *group;

    if( NULL == ready )
        return;
    /* the device is idle: no task is waiting, but groups whose head was resumed
     * may not have been recycled yet */
    assert(parsec_list_nolock_is_empty(&ready->tasks));
    while( NULL != ready->groups ) {
        group = ready->groups;
        assert((0 == group->nb_tasks) && (NULL == group->parked));
        ready->groups = group->next;
        group->next = ready->free_groups;
        ready->free_groups = group;
    }
    while( NULL != (group = ready->free_groups) ) {
        ready->free_groups = group->next;
        PARSEC_OBJ_DESTRUCT(&group->tasks);
        free(group);
    }
    PARSEC_OBJ_DESTRUCT(&ready->tasks);
    free(ready);
    gpu_device->exec_ready = NULL;
}

/* Returns true if @p task belongs to the batch group @p group, see parsec_gpu_task_same_batch() */
static inline bool
parsec_device_batch_group_matches(const parsec_gpu_batch_group_t *group,
                                  parsec_gpu_task_t *task)
{
    parsec_task_t *t = task->ec;

    if( (NULL != group->batch_key) || (NULL != task->batch_key) ) {
        return group->batch_key == task->batch_key;
    }
    return (t->selected_chore == group->chore) &&
           (t->task_class->incarnations[t->selected_chore].hook == group->hook);
}

/* Find the batch group of @p task in @p ready. If the group has no waiting task
 * nor parked head, it is created if @p create is true, otherwise NULL is returned. */
static parsec_gpu_batch_group_t*
parsec_device_batch_group_find(parsec_gpu_exec_ready_t *ready,
                               parsec_gpu_task_t *task,
                               bool create)
{
    parsec_gpu_batch_group_t *group;
    parsec_task_t *t = task->ec;

    for( group = ready->groups; NULL != group; group = group->next ) {
        if( parsec_device_batch_group_matches(group, task) )
            return group;
    }
    if( !create )
        return NULL;
    group = ready->free_groups;
    if( NULL != group ) {
        ready->free_groups = group->next;
    } else {
        group = (parsec_gpu_batch_group_t*)malloc(sizeof(parsec_gpu_batch_group_t));
        PARSEC_OBJ_CONSTRUCT(&group->tasks, parsec_list_t);
    }
    group->batch_key = task->batch_key;
    group->chore     = t->selected_chore;
    group->hook      = t->task_class->incarnations[t->selected_chore].hook;
    group->nb_tasks  = 0;
    group->parked    = NULL;
    group->visit     = 0;
    group->next      = ready->groups;
    ready->groups    = group;
    return group;
}

/* Recycle @p group if it has no waiting task nor parked head */
static void
parsec_device_batch_group_release_if_idle(parsec_gpu_exec_ready_t *ready,
                                          parsec_gpu_batch_group_t *group)
{
    parsec_gpu_batch_group_t **pgroup;

    if( (0 != group->nb_tasks) || (NULL != group->parked) )
        return;
    assert(parsec_list_nolock_is_empty(&group->tasks));
    for( pgroup = &ready->groups; *pgroup != group; pgroup = &(*pgroup)->next )
        assert(NULL != *pgroup);
    *pgroup = group->next;
    group->next = ready->free_groups;
    ready->free_groups = group;
}

/* Add @p task (a single task or a task ring) to the tasks waiting for an execution stream */
static void
parsec_device_exec_ready_push(parsec_device_gpu_module_t *gpu_device,
                              parsec_gpu_task_t *task)
{
    parsec_gpu_exec_ready_t *ready = parsec_device_exec_ready_get(gpu_device);
    bool can_batch = parsec_mca_device_type_supports_batch(gpu_device->super.type);
    parsec_gpu_batch_group_t *group;
    parsec_gpu_task_t *next;

    do {
        next = (parsec_gpu_task_t*)parsec_list_item_ring_chop(&task->list_item);
        PARSEC_LIST_ITEM_SINGLETON(&task->list_item);
        if( task->task_type != PARSEC_GPU_TASK_TYPE_KERNEL ) {
            parsec_list_nolock_push_front(&ready->tasks, &task->list_item);
        } else if( can_batch &&
                   parsec_gpu_task_selected_chore_allows_batch(task->ec, (parsec_device_module_t*)gpu_device) ) {
            group = parsec_device_batch_group_find(ready, task, true);
            parsec_list_nolock_push_back(&group->tasks, &task->list_item);
            group->nb_tasks++;
        } else {
            parsec_list_nolock_push_back(&ready->tasks, &task->list_item);
        }
        ready->nb_tasks++;
        task = next;
    } while( NULL != task );
}

static void
parsec_device_dump_exec_ready(parsec_device_gpu_module_t* gpu_device)
{
    parsec_gpu_exec_ready_t *ready = gpu_device->exec_ready;
    parsec_gpu_batch_group_t *group;
    char task_str[128];
    int nb_batchable = 0;

    if( NULL == ready )
        return;
    for( group = ready->groups; NULL != group; group = group->next )
        nb_batchable += group->nb_tasks;
    parsec_debug_verbose(0, parsec_gpu_output_stream,
                         "Dev: %d tasks waiting for an execution stream (%d not batchable)",
                         ready->nb_tasks, ready->nb_tasks - nb_batchable);
    for( group = ready->groups; NULL != group; group = group->next ) {
        parsec_debug_verbose(0, parsec_gpu_output_stream,
                             "    batch group %p/%d: %d tasks waiting", (void*)group->batch_key,
                             group->chore, group->nb_tasks);
        if( NULL != group->parked ) {
            parsec_debug_verbose(0, parsec_gpu_output_stream,
                                 "    waiting batch of %d tasks headed by %s",
                                 parsec_gpu_task_batch_size(group->parked),
                                 parsec_task_snprintf(task_str, 128, group->parked->ec));
        }
    }
}

size_t parsec_device_gpu_summary(parsec_device_gpu_module_t* gpu_device, char* buf, size_t len)
{
    size_t pos = 0;
    char task_str[128];
#define SUMMARY_APPEND(...) do {                                         \
        if( pos < len ) {                                                \
            int n_ = snprintf(buf + pos, len - pos, __VA_ARGS__);        \
            if( n_ > 0 ) pos += (size_t)n_;                              \
            if( pos > len ) pos = len;                                   \
        }                                                                \
    } while(0)

#define SUMMARY_FLOWS(T_) do {                                                                 \
        parsec_gpu_task_t *ft_ = (T_);                                                         \
        if( PARSEC_GPU_TASK_TYPE_KERNEL != ft_->task_type || NULL == ft_->ec ) break;          \
        SUMMARY_APPEND("      status %d staged_in 0x%x\n", ft_->last_status, ft_->staged_in);  \
        for( int f_ = 0; f_ < ft_->ec->task_class->nb_flows && f_ < MAX_PARAM_COUNT; f_++ ) { \
            parsec_data_copy_t *in_ = ft_->ec->data[f_].data_in;                               \
            if( NULL == in_ ) continue;                                                        \
            parsec_data_t *o_ = in_->original;                                                 \
            SUMMARY_APPEND("      flow %d flags 0x%x in %p dev %d v%u out %p; data %p owner %d:", \
                           f_, (NULL != ft_->flow[f_]) ? (unsigned)ft_->flow[f_]->flow_flags : 0u, \
                           (void*)in_, in_->device_index, in_->version,                       \
                           (void*)ft_->ec->data[f_].data_out, (void*)o_,                      \
                           (NULL != o_) ? o_->owner_device : -2);                             \
            for( uint32_t d_ = 0; NULL != o_ && d_ < parsec_nb_devices; d_++ ) {               \
                parsec_data_copy_t *c_ = o_->device_copies[d_];                                \
                if( NULL == c_ ) continue;                                                     \
                SUMMARY_APPEND(" [%u %p coh %d v%u xfer %d rd %d priv %s fl 0x%x]", d_, (void*)c_, \
                               (int)c_->coherency_state, c_->version,                         \
                               (int)c_->data_transfer_status, c_->readers,                    \
                               (NULL != c_->device_private) ? "y" : "n", (unsigned)c_->flags); \
            }                                                                                  \
            SUMMARY_APPEND("\n");                                                              \
        }                                                                                      \
    } while(0)
    size_t n_lru = 0, n_owned = 0;
    PARSEC_LIST_NOLOCK_ITERATOR(&gpu_device->gpu_mem_lru, item, { (void)item; n_lru++; });
    PARSEC_LIST_NOLOCK_ITERATOR(&gpu_device->gpu_mem_owned_lru, item, { (void)item; n_owned++; });
    SUMMARY_APPEND("device %d %s: mutex %d epoch %llu executed %llu evictions %llu discarded %lld w2r %d"
                   " pending_lifo %s pending_heap %zu lru %zu owned_lru %zu\n",
                   gpu_device->super.device_index, gpu_device->super.name, gpu_device->mutex,
                   (unsigned long long)gpu_device->data_avail_epoch,
                   (unsigned long long)gpu_device->super.executed_tasks,
                   (unsigned long long)gpu_device->super.nb_evictions,
                   (long long)gpu_device->super.nb_discarded,
                   active_w2r_tasks[gpu_device->super.device_index],
                   parsec_lifo_is_empty(&gpu_device->pending) ? "empty" : "NONEMPTY",
                   gpu_device->pending_heap.size, n_lru, n_owned);
    SUMMARY_APPEND("  stage-in retries: write flow under transfer %llu, no ready source %llu; copies handed back by a reader release %llu\n",
                   (unsigned long long)stage_in_again[gpu_device->super.device_index][0],
                   (unsigned long long)stage_in_again[gpu_device->super.device_index][1],
                   (unsigned long long)readers_handed_back[gpu_device->super.device_index]);
    parsec_gpu_exec_ready_t *ready = gpu_device->exec_ready;
    if( NULL != ready ) {
        size_t n_nonbatch = 0;
        PARSEC_LIST_NOLOCK_ITERATOR(&ready->tasks, item, { (void)item; n_nonbatch++; });
        SUMMARY_APPEND("  exec_ready: %d tasks (%zu not batchable), visit %llu\n", ready->nb_tasks, n_nonbatch,
                       (unsigned long long)ready->visit);
        for( parsec_gpu_batch_group_t *group = ready->groups; NULL != group; group = group->next ) {
            SUMMARY_APPEND("  group %p/%d: %d tasks waiting, visit %llu", (void*)group->batch_key, group->chore,
                           group->nb_tasks, (unsigned long long)group->visit);
            if( NULL != group->parked ) {
                SUMMARY_APPEND(", parked batch of %d headed by %s (status %d)", parsec_gpu_task_batch_size(group->parked),
                               parsec_task_snprintf(task_str, sizeof(task_str), group->parked->ec),
                               group->parked->last_status);
            }
            SUMMARY_APPEND("\n");
        }
    }
    for( int i = 0; i < gpu_device->num_exec_streams; i++ ) {
        parsec_gpu_exec_stream_t *stream = gpu_device->exec_stream[i];
        int inflight = 0;
        size_t n_fifo = 0;
        for( int e = 0; e < stream->max_events; e++ ) if( NULL != stream->tasks[e] ) inflight++;
        if( NULL != stream->fifo_pending ) {
            PARSEC_LIST_NOLOCK_ITERATOR(stream->fifo_pending, item, { (void)item; n_fifo++; });
        }
        SUMMARY_APPEND("  stream %s: start %d end %d executed %d in flight %d fifo_pending %zu\n",
                       stream->name, stream->start, stream->end, stream->executed, inflight, n_fifo);
        int shown = 0;
        for( int e = 0; e < stream->max_events && shown < 4; e++ ) {
            parsec_gpu_task_t *t = stream->tasks[e];
            if( NULL == t ) continue;
            shown++;
            SUMMARY_APPEND("    [%d] type %d batch %d %s\n", e, t->task_type, parsec_gpu_task_batch_size(t),
                           (NULL != t->ec) ? parsec_task_snprintf(task_str, sizeof(task_str), t->ec) : "-");
            if( 0 == i ) SUMMARY_FLOWS(t);
        }
        if( NULL != stream->fifo_pending ) {
            shown = 0;
            PARSEC_LIST_NOLOCK_ITERATOR(stream->fifo_pending, item, {
                parsec_gpu_task_t *t = (parsec_gpu_task_t*)item;
                if( shown++ < 4 ) {
                    SUMMARY_APPEND("    pending: type %d status %d %s\n", t->task_type, t->last_status,
                                   (NULL != t->ec) ? parsec_task_snprintf(task_str, sizeof(task_str), t->ec) : "-");
                    if( shown <= 2 ) SUMMARY_FLOWS(t);
                }
            });
        }
    }
#undef SUMMARY_FLOWS
#undef SUMMARY_APPEND
    return pos;
}

/* Append the tasks of fifo_pending accepted by callback to batch_head, and
 * account for them in *nb_tasks. Returns PARSEC_SUCCESS, or the negative
 * callback error code (in which case *nb_tasks still accounts for the tasks
 * appended before the error). */
static int
parsec_gpu_task_collect_batch_from(parsec_list_t *fifo_pending,
                                   parsec_device_module_t *device,
                                   parsec_gpu_task_t *batch_head,
                                   parsec_gpu_task_batch_cb_t callback,
                                   void *callback_data,
                                   int *nb_tasks)
{
    parsec_list_item_t *item, *next;
    int rc;

    assert(NULL != fifo_pending);

    for(item = (parsec_list_item_t *)fifo_pending->ghost_element.list_next;
        item != &fifo_pending->ghost_element;
        item = next) {
        parsec_gpu_task_t *candidate = (parsec_gpu_task_t *)item;
        parsec_task_t *candidate_task = candidate->ec;

        next = (parsec_list_item_t *)item->list_next;
        if( !parsec_gpu_task_selected_chore_allows_batch(candidate_task, device) ) {
            continue;
        }
        rc = callback(candidate, batch_head, callback_data);
        if( rc < 0 ) {
            return rc;
        }
        if( 0 == rc ) {
            (void)parsec_list_nolock_remove(fifo_pending, item);
            (void)parsec_list_item_ring_push(&batch_head->list_item, item);
            (*nb_tasks)++;
        }
    }
    return PARSEC_SUCCESS;
}

int
parsec_gpu_task_collect_batch(parsec_gpu_exec_stream_t *gpu_stream,
                              parsec_gpu_task_t *batch_head,
                              parsec_gpu_task_batch_cb_t callback,
                              void *callback_data)
{
    parsec_device_gpu_module_t *gpu_device;
    parsec_gpu_exec_ready_t *ready;
    parsec_gpu_batch_group_t *group;
    parsec_task_t *head_task;
    parsec_device_module_t *device;
    int nb_tasks = 0;
    int rc;

    assert(NULL != gpu_stream);
    assert(NULL != batch_head);
    assert(NULL != callback);

    /* batch_head may already carry followers (parked by PARSEC_HOOK_RETURN_BATCH_WAIT,
     * or retried after PARSEC_HOOK_RETURN_AGAIN): append the new tasks after them.
     * parsec_device_kernel_exec() makes sure a fresh batch_head is a singleton. */
    head_task = batch_head->ec;
    if( (NULL == head_task) || (NULL == head_task->selected_device) ) {
        return nb_tasks;
    }
    device = head_task->selected_device;
    if( !parsec_mca_device_type_supports_batch(device->type) ||
        !parsec_gpu_task_selected_chore_allows_batch(head_task, device) ) {
        return nb_tasks;
    }

    gpu_device = (parsec_device_gpu_module_t*)device;
    if( !parsec_gpu_stream_is_exec(gpu_device, gpu_stream) ) {
        rc = parsec_gpu_task_collect_batch_from(gpu_stream->fifo_pending, device, batch_head,
                                                callback, callback_data, &nb_tasks);
        return (rc < 0) ? rc : nb_tasks;
    }

    /* The candidates are the tasks of batch_head's group waiting for an execution
     * stream: they completed the stage-in, so they can execute on gpu_stream. The
     * table is only accessed by the thread managing the device. */
    ready = gpu_device->exec_ready;
    if( NULL == ready ) {
        return nb_tasks;
    }
    group = parsec_device_batch_group_find(ready, batch_head, false);
    if( NULL == group ) {
        return nb_tasks;
    }
    rc = parsec_gpu_task_collect_batch_from(&group->tasks, device, batch_head,
                                            callback, callback_data, &nb_tasks);
    group->nb_tasks -= nb_tasks;
    ready->nb_tasks -= nb_tasks;
    parsec_device_batch_group_release_if_idle(ready, group);
    return (rc < 0) ? rc : nb_tasks;
}

static parsec_flow_t parsec_device_d2d_complete_flow = {
    .name = "D2D FLOW",
    .flow_flags = PARSEC_FLOW_ACCESS_READ,
    .flow_index = 0,
};

static parsec_task_class_t parsec_device_d2d_complete_tc = {
    .name = "D2D TRANSFER COMPLETE",
    .flags = 0,
    .task_class_id = 0,
    .nb_flows = 1,
    .nb_parameters = 0,
    .nb_locals = 0,
    .dependencies_goal = 0,
    .params = { NULL, },
    .in = { &parsec_device_d2d_complete_flow, NULL },
    .out = { NULL, },
    .priority = NULL,
    .properties = NULL,
    .initial_data = NULL,
    .final_data = NULL,
    .data_affinity = NULL,
    .key_functions = NULL,
    .make_key = NULL,
    .get_datatype = NULL,
    .prepare_input = NULL,
    .incarnations = NULL,
    .prepare_output = NULL,
    .find_deps = NULL,
    .iterate_successors = NULL,
    .iterate_predecessors = NULL,
    .release_deps = NULL,
    .complete_execution = NULL,
    .new_task = NULL,
    .release_task = NULL,
    .fini = NULL
};

static void
parsec_device_send_transfercomplete_cmd_to_device(parsec_data_copy_t *copy,
                                                  parsec_device_module_t *current_dev,
                                                  parsec_device_module_t *dst_dev)
{
    parsec_gpu_task_t* gpu_task = NULL;
    gpu_task = PARSEC_OBJ_NEW(parsec_gpu_task_t);
    gpu_task->task_type = PARSEC_GPU_TASK_TYPE_D2D_COMPLETE;
    gpu_task->ec = calloc(1, sizeof(parsec_task_t));
    PARSEC_OBJ_CONSTRUCT(gpu_task->ec, parsec_task_t);
    gpu_task->ec->task_class = &parsec_device_d2d_complete_tc;
    gpu_task->flow[0] = &parsec_device_d2d_complete_flow;
    gpu_task->flow_nb_elts[0] = copy->original->nb_elts;
    gpu_task->ec->priority = INT32_MAX; /* This task should be executed as soon as possible */
    /* The pending heap compares gpu_task->priority, not gpu_task->ec->priority: priority
     * inheritance from ec normally happens in parsec_device_kernel_scheduler(), which this
     * direct-enqueue path bypasses. Set it explicitly so this command is not starved behind
     * normal work. */
    gpu_task->priority = INT32_MAX;
    gpu_task->stage_in  = parsec_default_gpu_stage_in;
    gpu_task->stage_out = parsec_default_gpu_stage_out;
    gpu_task->ec->data[0].data_in = copy;  /* We need to set not-null in data_in, so that the fake flow is
                                            * not ignored when poping the data from the fake task */
    gpu_task->ec->data[0].data_out = copy; /* We "free" data[i].data_out if its readers reaches 0 */
    gpu_task->ec->data[0].source_repo_entry = NULL;
    gpu_task->ec->data[0].source_repo = NULL;
#if defined(PARSEC_PROF_TRACE)
    gpu_task->prof_key_end = -1; /* D2D complete tasks are pure internal management, we do not trace them */
#endif
    (void)current_dev;
    PARSEC_DEBUG_VERBOSE(3, parsec_gpu_output_stream,
                         "GPU[%d:%s]: data copy %p [ref_count %d] D2D transfer is complete, sending order to count it "
                         "to GPU Device %d:%s",
                         current_dev->device_index, current_dev->name, gpu_task->ec->data[0].data_out,
                         gpu_task->ec->data[0].data_out->super.super.obj_reference_count,
                         dst_dev->device_index, dst_dev->name);
    parsec_lifo_push( &(((parsec_device_gpu_module_t*)dst_dev)->pending), (parsec_list_item_t*)gpu_task );
}

/**
 * Release a reader of @p source, a copy on @p src_device used as the source of a transfer
 * (a D2D transfer to @p gpu_device, or a send to another process). Only the manager of
 * @p src_device may put the copy back into its lists: if nobody manages that device, take its
 * door and release the reader here (handing the copy back through the inbox if it was the last
 * reader and the copy is in no list); otherwise send its manager a command to do it.
 */
static void
parsec_device_release_source_reader(parsec_device_gpu_module_t *gpu_device,
                                    parsec_device_gpu_module_t *src_device,
                                    parsec_data_copy_t *source)
{
    int om;
    while(1) {
        /* There are two ways out:
         *   either we exit with om = 0, and then nobody was managing src_device,
         *   and nobody can start managing src_device until we make it change from -1 to 0
         *   (but anybody who has work to do will wait until that happens), or
         *   we exit with om > 0, then there is a manager for that thread, and we have
         *   increased mutex to warn the manager that there is another task for it to do.
         */
        om = src_device->mutex;
        if(om == 0) {
            /* Nobody at the door, let's try to lock the door */
            if( parsec_atomic_cas_int32(&src_device->mutex, 0, -1) )
                break;
            continue;
        }
        if(om < 0 ) {
            /* Damn, another thread is also trying to do an atomic operation on src_device,
             * we give it some time and try again */
            struct timespec delay;
            delay.tv_nsec = 100;
            delay.tv_sec = 0;
            nanosleep(&delay, NULL);
            continue;
        }
        /* There is a manager, let's try to reserve another task to do.
         * If that fails, the manager may have leaved, try a gain. */
        if( parsec_atomic_cas_int32(&src_device->mutex, om, om+1) )
            break;
    }
    if( 0 == om ) {
        int rc;
        /* Nobody is at the door to handle that event on the source of that data...
         * we do the command directly */
        PARSEC_DATA_LOCK(source->original);
        int readers = parsec_atomic_fetch_sub_int32(&source->readers, 1) - 1;
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\tExecuting D2D transfer complete for copy %p [ref_count %d] for "
                             "device %s -- readers now %d",
                             gpu_device->super.device_index, gpu_device->super.name, source,
                             source->super.super.obj_reference_count, src_device->super.name,
                             readers);
        assert(readers >= 0);
        /* Only a copy that is in no list needs to be handed back to its device: a copy
         * still in one of the LRUs is tracked already, and a copy pushed into the inbox
         * by an earlier D2D completion (its device has not drained the inbox yet) must
         * not be unlinked, as the inbox is a LIFO and not a doubly-linked list. */
        if(0 == readers && 0 != (source->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) &&
           ((parsec_list_item_t*)source)->list_next == (parsec_list_item_t*)source) {
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:\tMake read-only copy %p [ref_count %d] available",
                                 gpu_device->super.device_index, gpu_device->super.name, source,
                                 source->super.super.obj_reference_count);
            parsec_lifo_push(&src_device->gpu_mem_inbox, (parsec_list_item_t*)source);
            src_device->data_avail_epoch++;
            readers_handed_back[src_device->super.device_index]++;
        }
        PARSEC_DATA_UNLOCK(source->original);
        /* Notify any waiting thread that we're done messing with that device structure */
        rc = parsec_atomic_cas_int32(&src_device->mutex, -1, 0); (void)rc;
        assert(rc);
    } else {
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\tSending D2D transfer complete command to %s for copy %p "
                             "[ref_count %d] -- readers is still %d",
                             gpu_device->super.device_index, gpu_device->super.name, src_device->super.name, source,
                             source->super.super.obj_reference_count, source->readers);
        parsec_device_send_transfercomplete_cmd_to_device(source,
                                                          (parsec_device_module_t*)gpu_device,
                                                          (parsec_device_module_t*)src_device);
    }
}

int parsec_device_gpu_release_reader(parsec_data_copy_t* copy)
{
    parsec_device_module_t *device = parsec_mca_device_get(copy->device_index);

    if( NULL == copy->original || NULL == device || !PARSEC_DEV_IS_GPU(device->type) ) {
        return parsec_atomic_fetch_sub_int32(&copy->readers, 1) - 1;
    }
    /* as for the source of a D2D transfer, from outside of any device manager */
    parsec_device_release_source_reader((parsec_device_gpu_module_t*)device,
                                        (parsec_device_gpu_module_t*)device, copy);
    return copy->readers;
}

static int
parsec_device_callback_complete_push(parsec_device_gpu_module_t   *gpu_device,
                                     parsec_gpu_task_t           **gpu_task,
                                     parsec_gpu_exec_stream_t     *gpu_stream)
{
    (void)gpu_stream;

    parsec_gpu_task_t *gtask = *gpu_task;
    parsec_task_t *task;
    int32_t i;
#if defined(PARSEC_DEBUG_NOISIER)
    char task_str[MAX_TASK_STRLEN];
#endif
    const parsec_flow_t        *flow;
    /**
     * Even though gpu event return success, the PUSH may not be
     * completed if no PUSH is required by this task and the PUSH is
     * actually done by another task, so we need to check if the data is
     * actually ready to use
     */
    assert(gpu_stream == gpu_device->exec_stream[0]);
    task = gtask->ec;
    PARSEC_DEBUG_VERBOSE(19, parsec_gpu_output_stream,
                         "GPU[%d:%s]: parsec_device_callback_complete_push, PUSH of %s",
                         gpu_device->super.device_index, gpu_device->super.name, parsec_task_snprintf(task_str, MAX_TASK_STRLEN, task));

    for( i = 0; i < task->task_class->nb_flows; i++ ) {
        /* Make sure data_in is not NULL */
        if( NULL == task->data[i].data_in ) continue;
        /* We also don't push back non-parsec-owned copies */
        if(NULL != task->data[i].data_out &&
           0 == (task->data[i].data_out->flags & PARSEC_DATA_FLAG_PARSEC_OWNED)) continue;

        flow = gtask->flow[i];
        assert( flow );
        assert( flow->flow_index == i );
        if(PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & flow->flow_flags)) continue;
        if(PARSEC_DATA_STATUS_UNDER_TRANSFER == task->data[i].data_out->data_transfer_status ) {
            /* only the task who did the PUSH can modify the status */
            PARSEC_DATA_LOCK(task->data[i].data_out->original);
            parsec_data_end_transfer_ownership_to_copy(task->data[i].data_out->original,
                                                       gpu_device->super.device_index,
                                                       flow->flow_flags);
            task->data[i].data_out->data_transfer_status = PARSEC_DATA_STATUS_COMPLETE_TRANSFER;

            parsec_data_copy_t* source = gtask->sources[i];
            parsec_device_gpu_module_t *src_device =
                    (parsec_device_gpu_module_t*)parsec_mca_device_get( source->device_index );
            if (task->data[i].data_in->flags & PARSEC_DATA_FLAG_EVICTED) {
                /**
                 * The device copy had been evicted to the host and brought back in.
                 * If this is the only device on which that data is used we can release
                 * the host memory back to the application. If there are other devices
                 * we cannot release the host memory because the data may actually be used
                 * by a host task (e.g., after being sent there from a different device)
                 * or be used as input to the other device.
                 */
                parsec_data_copy_t *cpu_copy = task->data[i].data_out->original->device_copies[0];
                parsec_data_copy_t *gpu_copy = task->data[i].data_out;
                parsec_data_t *original = task->data[i].data_out->original;
                /* release host memory if requested, unless someone still reads it (e.g., a
                 * send in flight from the host copy, which holds a reader until it completes) */
                if (parsec_device_release_evicted_host &&
                    cpu_copy->device_private != NULL &&
                    cpu_copy->release_cb != NULL &&
                    0 == cpu_copy->pending_writers &&  /* no eviction is writing into it */
                    0 == parsec_atomic_fetch_add_int32(&cpu_copy->readers, 0)) {
                    bool may_release = true;
                    /* check if there are any other device copies */
                    for (uint32_t i = 1; i < parsec_nb_devices; ++i) {
                        parsec_data_copy_t *copy = original->device_copies[i];
                        if (NULL != copy && copy != gpu_copy) {
                            may_release = false;
                            break;
                        }
                    }
                    if (may_release) {
                        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                            "GPU[%d:%s]: CPU copy %p [ref_count %d] memory %p eager release",
                                            gpu_device->super.device_index, gpu_device->super.name,
                                            cpu_copy, cpu_copy->super.super.obj_reference_count, cpu_copy->device_private);
                        cpu_copy->release_cb(cpu_copy, 0);
                        cpu_copy->device_private = NULL;
                        cpu_copy->version = 0;
                        cpu_copy->coherency_state = PARSEC_DATA_COHERENCY_INVALID;
                        /* this copy is now the only one holding the data: it must be written
                         * back before being evicted, i.e., it is dirty and must be OWNED (an
                         * EXCLUSIVE copy is considered clean and becomes SHARED once read). */
                        gpu_copy->coherency_state = PARSEC_DATA_COHERENCY_OWNED;
                        original->owner_device = gpu_device->super.device_index;
                    }
                }
                task->data[i].data_in->flags ^= PARSEC_DATA_FLAG_EVICTED;
            }

            PARSEC_DATA_UNLOCK(task->data[i].data_out->original);

#if defined(PARSEC_PROF_TRACE)
            if(gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_DATA_IN) {
                PARSEC_PROFILING_TRACE(gpu_stream->profiling,
                                       parsec_gpu_movein_key_end,
                                       (int64_t)(int64_t)task->data[i].data_out->device_private,
                                       gpu_device->super.device_index,
                                       NULL);
            }
#endif
            if( PARSEC_DEV_IS_GPU(src_device->super.type) ) {
                parsec_device_release_source_reader(gpu_device, src_device, source);
            }
            continue;
        }
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\tparsec_device_callback_complete_push, PUSH of %s: task->data[%d].data_out = %p [ref_count = %d], and %s because transfer_status is %d",
                             gpu_device->super.device_index, gpu_device->super.name, parsec_task_snprintf(task_str, MAX_TASK_STRLEN, task),
                             i, task->data[i].data_out, task->data[i].data_out->super.super.obj_reference_count,
                             (task->data[i].data_out->data_transfer_status != PARSEC_DATA_STATUS_UNDER_TRANSFER) ? "all is good" : "Assertion",
                             task->data[i].data_out->data_transfer_status);
        if( task->data[i].data_out->data_transfer_status == PARSEC_DATA_STATUS_UNDER_TRANSFER ) {  /* data is not ready */
            /**
             * As long as we have only one stream to push the data on the GPU we should never
             * end up in this case. Remove previous assert if changed.
             */
            return PARSEC_HOOK_RETURN_ERROR;
        }
    }
    gtask->complete_stage = NULL;

    if( PARSEC_GPU_TASK_TYPE_PREFETCH == gtask->task_type ) {
        parsec_data_copy_t *gpu_copy = task->data[0].data_out;
#if defined(PARSEC_DEBUG_NOISIER)
        char tmp[MAX_TASK_STRLEN];
        assert(NULL != gpu_copy);
        if( NULL != gpu_copy->original->dc )
            gpu_copy->original->dc->key_to_string(gpu_copy->original->dc, gpu_copy->original->key, tmp, MAX_TASK_STRLEN);
        else
            snprintf(tmp, MAX_TASK_STRLEN, "unbound data");
#endif
        PARSEC_DEBUG_VERBOSE(3, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\tPrefetch for data copy %p [ref_count %d] (%s) done. readers = %d, device_index = %d, version = %d, flags = %d, state = %d, data_transfer_status = %d",
                             gpu_device->super.device_index, gpu_device->super.name, gpu_copy, gpu_copy->super.super.obj_reference_count,
                             tmp,
                             gpu_copy->readers, gpu_copy->device_index, gpu_copy->version,
                             gpu_copy->flags, gpu_copy->coherency_state, gpu_copy->data_transfer_status);
        int readers = parsec_atomic_fetch_sub_int32(&gpu_copy->readers, 1);
        if( 0 == readers ) {
            parsec_list_item_ring_chop((parsec_list_item_t*)gpu_copy);
            PARSEC_LIST_ITEM_SINGLETON(gpu_copy);
            PARSEC_DEBUG_VERBOSE(3, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:\tMake copy %p [ref_count %d] available after prefetch from gpu_task %p, ec %p",
                                 gpu_device->super.device_index, gpu_device->super.name, gpu_copy, gpu_copy->super.super.obj_reference_count, gtask, gtask->ec);
            parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, (parsec_list_item_t*)gpu_copy);
        }
        (void)parsec_device_release_resources_prefetch_task(gpu_device, gpu_task);
        return PARSEC_HOOK_RETURN_ASYNC;
    }

    return PARSEC_HOOK_RETURN_DONE;
}

/**
 * Returns true if tasks are in flight on the execution stream @p stream, or
 * waiting for an execution stream (in which case they will run on @p stream
 * or on another execution stream soon). The data thread calls this function
 * without synchronization with the thread managing the device, as a hint only.
 */
static inline bool
parsec_device_stream_has_tasks( parsec_device_gpu_module_t* gpu_device,
                                parsec_gpu_exec_stream_t* stream )
{
    parsec_gpu_exec_ready_t *ready = gpu_device->exec_ready;

    return (NULL != stream->tasks[stream->end]) ||
           ((NULL != ready) && (0 != ready->nb_tasks));
}

/**
 * Retrieve the task (or task ring) attached to the oldest event of @p stream,
 * if that event has completed.
 *
 * @returns 1 if the event completed (*task is set), 0 if there is no event or the
 * oldest event is still pending, and PARSEC_HOOK_RETURN_AGAIN if the event could
 * not be queried.
 */
static inline int
parsec_device_stream_pop_completed( parsec_device_gpu_module_t* gpu_device,
                                    parsec_gpu_exec_stream_t* stream,
                                    parsec_gpu_task_t** task )
{
    int rc;
#if defined(PARSEC_DEBUG_NOISIER)
    char task_str[MAX_TASK_STRLEN];
#endif

    *task = NULL;
    if( NULL == stream->tasks[stream->end] )
        return 0;
    rc = gpu_device->event_query(gpu_device, stream, stream->end);
    if( 1 != rc ) {
        return (0 == rc) ? 0 : PARSEC_HOOK_RETURN_AGAIN;
    }
    *task = stream->tasks[stream->end];
    PARSEC_DEBUG_VERBOSE(19, parsec_gpu_output_stream,
                         "GPU[%d:%s]: Completed %s on stream %s{%p}",
                         gpu_device->super.device_index, gpu_device->super.name,
                         parsec_task_snprintf(task_str, MAX_TASK_STRLEN, (*task)->ec),
                         stream->name, (void*)stream);
    stream->tasks[stream->end] = NULL;
    stream->end = (stream->end + 1) % stream->max_events;
    return 1;
}

/**
 * Record an event on @p stream and attach @p task (a single task or a task ring)
 * to it. The caller must make sure there is room on the stream.
 */
static inline void
parsec_device_stream_record( parsec_device_gpu_module_t* gpu_device,
                             parsec_gpu_exec_stream_t* stream,
                             parsec_gpu_task_t* task )
{
    int rc;

    assert( NULL == stream->tasks[stream->start] );
    rc = gpu_device->event_record(gpu_device, stream, stream->start);
    assert(PARSEC_SUCCESS == rc); (void)rc;
    stream->tasks[stream->start] = task;
    stream->start = (stream->start + 1) % stream->max_events;
    PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                         "GPU[%d:%s]: Submitted %s(task %p) on stream %s{%p}",
                         gpu_device->super.device_index, gpu_device->super.name,
                         (NULL != task->ec) ? task->ec->task_class->name : "(released)", (void*)task->ec,
                         stream->name, (void*)stream);
}

static inline void
parsec_device_stream_trace_end( parsec_gpu_exec_stream_t* stream,
                                parsec_gpu_task_t* task )
{
#if defined(PARSEC_PROF_TRACE)
    if( stream->prof_event_track_enable ) {
        if( task->prof_key_end != -1 ) {
            PARSEC_PROFILING_TRACE(stream->profiling, task->prof_key_end, task->prof_event_id, task->prof_tp_id, NULL);
        }
    }
#else
    (void)stream; (void)task;
#endif /* (PARSEC_PROF_TRACE) */
}

/* Append @p task (a single task or a task ring) at the end of @p *ring. */
static inline void
parsec_gpu_task_ring_append( parsec_gpu_task_t** ring,
                             parsec_gpu_task_t* task )
{
    if( NULL == *ring ) {
        *ring = task;
    } else {
        parsec_list_item_ring_merge(&(*ring)->list_item, &task->list_item);
    }
}

/**
 * Detach the unit of work @p iter from its ring and return the next unit, or NULL
 * if @p iter was the last one. When batching, each task of the ring is a unit.
 * Otherwise the whole ring is a single unit: a batched submit function may have
 * turned the task into a ring that must be kept together (see
 * parsec_gpu_task_collect_batch()).
 */
static inline parsec_gpu_task_t*
parsec_gpu_task_ring_next_unit( parsec_gpu_task_t* iter,
                                bool batch )
{
    parsec_gpu_task_t *next;

    if( !batch )
        return NULL;
    next = (parsec_gpu_task_t*)parsec_list_item_ring_chop((parsec_list_item_t*)iter);
    PARSEC_LIST_ITEM_SINGLETON(iter);
    return next;
}

/**
 * Extract the next ring of tasks to progress from the pending queue of @p stream.
 * Without batching, the ring contains a single task. With batching, the ring
 * gathers up to PARSEC_DEVICE_MAX_BATCH_SIZE pending tasks whose selected
 * incarnation allows batching on @p gpu_device and that belong to the batch
 * group of the first task (see parsec_gpu_task_same_batch()). Pending tasks
 * that do not match are skipped and left in
 * the queue, in order, for the following rings. A task that is not batchable
 * always forms a ring of its own.
 */
static inline parsec_gpu_task_t*
parsec_device_stream_grab_ring( parsec_device_gpu_module_t* gpu_device,
                                parsec_gpu_exec_stream_t* stream,
                                bool batch )
{
    parsec_list_t *fifo_pending = stream->fifo_pending;
    parsec_list_item_t *item, *next;
    parsec_gpu_task_t *ring, *task;
    int nb_tasks = 1;

    ring = (parsec_gpu_task_t*)parsec_list_nolock_pop_front(fifo_pending);
    if( NULL == ring )
        return NULL;
    PARSEC_LIST_ITEM_SINGLETON((parsec_list_item_t*)ring);

    if( !batch ||
        !parsec_gpu_task_selected_chore_allows_batch(ring->ec, (parsec_device_module_t*)gpu_device) )
        return ring;

    for( item = (parsec_list_item_t*)fifo_pending->ghost_element.list_next;
         (item != &fifo_pending->ghost_element) && (nb_tasks < stream->max_batch);
         item = next ) {
        next = (parsec_list_item_t*)item->list_next;
        task = (parsec_gpu_task_t*)item;
        if( !parsec_gpu_task_selected_chore_allows_batch(task->ec, (parsec_device_module_t*)gpu_device) ||
            !parsec_gpu_task_same_batch(task, ring) ) {
            /* the task does not match the current batch, leave it for a following one */
            continue;
        }
        (void)parsec_list_nolock_remove(fifo_pending, item);
        PARSEC_LIST_ITEM_SINGLETON(item);
        parsec_list_item_ring_push(&ring->list_item, item);
        nb_tasks++;
    }
    return ring;
}

/**
 * Returns true if batchable tasks are delayed on the execution stream @p stream:
 * the stream still has work in flight. The tasks will be submitted on an execution
 * stream once it drained, and delaying their submission allows the submit function
 * to batch them with the tasks arriving in the meantime.
 */
static inline bool
parsec_device_stream_delay_batch( parsec_gpu_exec_stream_t* stream )
{
    return parsec_gpu_exec_delay_batch && (NULL != stream->tasks[stream->end]);
}

/* Returns the number of events in flight on @p stream */
static inline int
parsec_device_stream_inflight( parsec_gpu_exec_stream_t* stream )
{
    int n;

    if( NULL == stream->tasks[stream->end] )
        return 0;
    n = (stream->start - stream->end + stream->max_events) % stream->max_events;
    return (0 == n) ? stream->max_events : n;
}

/**
 * Returns true if no other execution stream of @p gpu_device has fewer events in
 * flight than @p stream. Tasks waiting for an execution stream are handed to the
 * least loaded streams, so that they spread over the execution streams.
 */
static inline bool
parsec_device_stream_least_loaded( parsec_device_gpu_module_t* gpu_device,
                                   parsec_gpu_exec_stream_t* stream )
{
    int inflight = parsec_device_stream_inflight(stream);

    if( 0 == inflight )
        return true;
    for( int i = 2; i < gpu_device->num_exec_streams; i++ ) {
        if( (gpu_device->exec_stream[i] != stream) &&
            (parsec_device_stream_inflight(gpu_device->exec_stream[i]) < inflight) )
            return false;
    }
    return true;
}

/* Returns true if @p task1 is to be submitted before @p task2: it has a higher
 * priority, or the same priority and arrived on the device first. */
static inline bool
parsec_gpu_task_goes_first( parsec_gpu_task_t* task1,
                            parsec_gpu_task_t* task2 )
{
    return (task1->priority > task2->priority) ||
           ((task1->priority == task2->priority) && (task1->heap_seq < task2->heap_seq));
}

/**
 * Start a visit of an execution stream, see parsec_device_exec_ready_grab(), and
 * return its identifier.
 */
static inline uint64_t
parsec_device_exec_ready_visit( parsec_device_gpu_module_t* gpu_device )
{
    return ++parsec_device_exec_ready_get(gpu_device)->visit;
}

/**
 * Extract the next task to submit on the execution stream @p stream from the
 * tasks waiting for an execution stream, or return NULL if there is none or if
 * another execution stream is less loaded (see parsec_device_stream_least_loaded()).
 *
 * The candidates are the oldest non-batchable task, and for each batch group its
 * parked head (unless it was parked or resumed during the current visit @p visit)
 * or, if no head is parked, its oldest task: tasks of a group with a parked head
 * are left for the head to collect instead of starting a competing batch. The
 * candidate with the highest priority (the oldest one in case of a tie) is
 * selected. If it is batchable and batchable tasks are delayed on @p stream (see
 * parsec_device_stream_delay_batch()), nothing is submitted: the non-batchable
 * tasks with a lower priority wait as well, so that they don't keep the
 * execution streams busy and delay the batch further.
 */
static parsec_gpu_task_t*
parsec_device_exec_ready_grab( parsec_device_gpu_module_t* gpu_device,
                               parsec_gpu_exec_stream_t* stream,
                               uint64_t visit )
{
    parsec_gpu_exec_ready_t *ready = gpu_device->exec_ready;
    parsec_gpu_batch_group_t *group, *next, *best_group = NULL;
    parsec_gpu_task_t *task = NULL, *best = NULL, *candidate;

    if( (NULL == ready) || ((0 == ready->nb_tasks) && (NULL == ready->groups)) )
        return NULL;
    if( !parsec_device_stream_least_loaded(gpu_device, stream) )
        return NULL;

    if( !parsec_list_nolock_is_empty(&ready->tasks) )
        task = (parsec_gpu_task_t*)ready->tasks.ghost_element.list_next;
    for( group = ready->groups; NULL != group; group = next ) {
        next = group->next;
        if( NULL != group->parked ) {
            if( group->visit == visit )
                continue;  /* give the parked head a chance once per visit */
            candidate = group->parked;
        } else if( 0 == group->nb_tasks ) {
            /* The parked head resumed during an earlier visit did not wait again:
             * the group is not needed anymore. */
            if( group->visit != visit )
                parsec_device_batch_group_release_if_idle(ready, group);
            continue;
        } else {
            candidate = (parsec_gpu_task_t*)group->tasks.ghost_element.list_next;
        }
        if( (NULL == best) || parsec_gpu_task_goes_first(candidate, best) ) {
            best = candidate;
            best_group = group;
        }
    }

    if( (NULL != best) && ((NULL == task) || parsec_gpu_task_goes_first(best, task)) ) {
        if( parsec_device_stream_delay_batch(stream) )
            return NULL;
        if( best == best_group->parked ) {
            /* the group is not released: if the head waits again, it must not be
             * resumed again during this visit */
            best_group->parked = NULL;
            best_group->visit = visit;
            return best;
        }
        (void)parsec_list_nolock_pop_front(&best_group->tasks);
        PARSEC_LIST_ITEM_SINGLETON(&best->list_item);
        best_group->nb_tasks--;
        ready->nb_tasks--;
        parsec_device_batch_group_release_if_idle(ready, best_group);
        return best;
    }
    if( NULL == task )
        return NULL;
    (void)parsec_list_nolock_pop_front(&ready->tasks);
    PARSEC_LIST_ITEM_SINGLETON(&task->list_item);
    ready->nb_tasks--;
    return task;
}

/**
 * Park the batch head @p head (with its ring of followers), whose submit function
 * returned PARSEC_HOOK_RETURN_BATCH_WAIT during the visit @p visit, in its batch
 * group until a later visit of an execution stream (see
 * parsec_device_exec_ready_grab()). If another head of the group is parked
 * already (@p head was retried after PARSEC_HOOK_RETURN_AGAIN in the meantime),
 * the tasks are returned to the front of the group, in order, for the parked
 * head to collect.
 */
static void
parsec_device_exec_ready_park( parsec_device_gpu_module_t* gpu_device,
                               parsec_gpu_task_t* head,
                               uint64_t visit )
{
    parsec_gpu_exec_ready_t *ready = parsec_device_exec_ready_get(gpu_device);
    parsec_gpu_batch_group_t *group = parsec_device_batch_group_find(ready, head, true);
    parsec_gpu_task_t *tail;

    if( NULL == group->parked ) {
        group->parked = head;
        group->visit = visit;
        return;
    }
    while( head->list_item.list_prev != &head->list_item ) {
        tail = (parsec_gpu_task_t*)head->list_item.list_prev;
        (void)parsec_list_item_ring_chop(&tail->list_item);
        PARSEC_LIST_ITEM_SINGLETON(&tail->list_item);
        parsec_list_nolock_push_front(&group->tasks, &tail->list_item);
        group->nb_tasks++;
        ready->nb_tasks++;
    }
    parsec_list_nolock_push_front(&group->tasks, &head->list_item);
    group->nb_tasks++;
    ready->nb_tasks++;
}

/**
 * Release the GPU tasks in @p ring (a single task or a task ring), and return the
 * number of GPU tasks released. The allocator of a GPU task decides how it is
 * disposed of: the GPU task may be embedded in its parent task, so it must be
 * released before its parent task is handed back to the runtime (scheduled,
 * rescheduled or released). The caller remains in charge of accounting for the
 * released tasks in the device mutex.
 */
static inline int
parsec_device_release_gpu_tasks( parsec_device_gpu_module_t* gpu_device,
                                 parsec_gpu_task_t* ring )
{
    parsec_gpu_task_t *iter = ring, *next;
    int cnt = 0;

    do {
        next = (parsec_gpu_task_t*)parsec_list_item_ring_chop((parsec_list_item_t*)iter);
        PARSEC_LIST_ITEM_SINGLETON(iter);
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream, "GPU[%d:%s]: gpu_task %p freed",
                             gpu_device->super.device_index, gpu_device->super.name, iter);
        PARSEC_OBJ_RELEASE(iter);
        cnt++;
        iter = next;
    } while( NULL != iter );
    (void)gpu_device;
    return cnt;
}

/**
 * Release the tasks in @p ring that have been withdrawn from the device by a
 * data movement stage while other tasks are still managed by the device (so
 * that this thread remains the manager of the device).
 */
static void
parsec_device_release_withdrawn_tasks( parsec_device_gpu_module_t* gpu_device,
                                       parsec_gpu_task_t* ring )
{
    if( NULL != parsec_gpu_dthread_self ) {
        /* the data thread does not touch the mutex: the manager accounts for the tasks */
        parsec_gpu_hq_push(&parsec_gpu_dthread_self->withdrawn, ring);
        return;
    }
    int cnt = parsec_device_release_gpu_tasks(gpu_device, ring);

    /* The tasks still managed by the device keep the count positive. Beware:
     * prefetch tasks are pushed into the pending queue without being accounted
     * for in the mutex, so the count cannot be checked here. */
    (void)parsec_atomic_fetch_sub_int32(&gpu_device->mutex, cnt);
}

/**
 * Sort a task into the ring matching the return code @p rc of one of its stage
 * functions: tasks that completed the stage go into @p done_ring, tasks withdrawn
 * from the device (PARSEC_HOOK_RETURN_ASYNC) into @p async_ring, and on any other
 * error the task is kept in @p error_task (only the first error is kept).
 */
static inline void
parsec_device_sort_stage_result( int rc,
                                 parsec_gpu_task_t* task,
                                 parsec_gpu_task_t** done_ring,
                                 parsec_gpu_task_t** async_ring,
                                 parsec_gpu_task_t** error_task,
                                 int* error_rc )
{
    if( PARSEC_HOOK_RETURN_DONE == rc ) {
        parsec_gpu_task_ring_append(done_ring, task);
    } else if( PARSEC_HOOK_RETURN_ASYNC == rc ) {
        parsec_gpu_task_ring_append(async_ring, task);
    } else if( NULL == *error_task ) {
        *error_task = task;
        *error_rc = rc;
    }
}

/**
 * This function tries to progress a stream, by picking up ready tasks
 * and applying the progress function. The tasks to be progressed are
 * always taken from the front of the waiting queue, even when a task
 * has been specified as an input argument.
 *
 * If @p batch is false, tasks are handed one at a time to @p progress_fct, and
 * its return value is the outcome for the task. This is the mode used for the
 * execution streams: the submit function of the task is in charge of batching
 * kernels, and may turn the task into a task ring (see
 * parsec_gpu_task_collect_batch()) which is then handled as a single unit.
 *
 * If @p batch is true, rings of tasks sharing the same batchable incarnation
 * (see parsec_device_stream_grab_ring()) are handed to @p progress_fct in a
 * single call, so that the progress function can, e.g., merge the data
 * transfers of all tasks into batched copies. The progress function stores
 * the outcome for each task of the ring in its last_status. At most one ring
 * is submitted per call, so that the caller can progress all stages evenly.
 *
 * Outcomes follow the parsec_gpu_step_function_t convention: a positive value
 * if work was queued on the stream, 0 if nothing was queued, or a negative
 * parsec_hook_return_t. All tasks of a ring that queued work, or requested to
 * be retried (PARSEC_HOOK_RETURN_AGAIN), share a single event on the stream.
 *
 * Beware: this function does not generate errors by itself, instead
 * it propagates upward the return code of the progress function.
 *
 * @returns
 *   PARSEC_HOOK_RETURN_DONE: *out_task is the ring of tasks that completed the
 *                            stage (or NULL).
 *   PARSEC_HOOK_RETURN_ASYNC: *out_task is the ring of tasks withdrawn from the
 *                             device, and no task completed the stage.
 *   PARSEC_HOOK_RETURN_NEXT: some tasks were delayed because of physical
 *                            constraints (e.g., not enough memory on the device),
 *                            and no task completed the stage. *out_task is NULL.
 *   PARSEC_HOOK_RETURN_AGAIN: the stream could not be queried. *out_task is NULL.
 *   other errors: *out_task is the task that raised the error.
 */
static int
parsec_device_progress_stream( parsec_device_gpu_module_t* gpu_device,
                               parsec_gpu_exec_stream_t* stream,
                               parsec_gpu_step_function_t progress_fct,
                               parsec_gpu_task_t* task,
                               parsec_gpu_task_t** out_task,
                               bool batch )
{
    parsec_gpu_task_t *done_ring = NULL;   /* tasks that completed the stage */
    parsec_gpu_task_t *async_ring = NULL;  /* tasks withdrawn from the device */
    parsec_gpu_task_t *next_ring = NULL;   /* tasks delayed by physical constraints */
    parsec_gpu_task_t *again_ring = NULL;  /* tasks to be retried on this stream */
    parsec_gpu_task_t *error_task = NULL;
    parsec_gpu_task_t *ring = NULL, *event_ring, *iter, *next;
    int rc, error_rc = PARSEC_HOOK_RETURN_DONE;
    uint64_t visit = 0;       /* execution streams: identifies this visit, see parsec_device_exec_ready_grab() */

    /* We prioritize internal tasks by pushing them to the front of the queue.
     * Kernels will be handled in the order in which they arrive. */
    if( NULL != task ) {
        parsec_gpu_stream_push_pending(gpu_device, stream, task);
    }
    *out_task = NULL;
    if( !batch ) {
        visit = parsec_device_exec_ready_visit(gpu_device);
    }

    rc = parsec_device_stream_pop_completed(gpu_device, stream, &ring);
    if( rc < 0 ) {
        return rc;
    }
    if( 1 == rc ) {
        /* Complete the stage for all tasks sharing the event, in submission order */
        iter = ring;
        do {
            next = parsec_gpu_task_ring_next_unit(iter, batch);
            parsec_device_stream_trace_end(stream, iter);
            if( PARSEC_HOOK_RETURN_AGAIN == iter->last_status ) {
                /* we can now reschedule the task on the same execution stream */
                PARSEC_DEBUG_VERBOSE(2, parsec_gpu_output_stream,
                                     "GPU[%d:%s]: GPU task %p[%p] is ready to be rescheduled on the same GPU device and same stream",
                                     gpu_device->super.device_index, gpu_device->super.name, (void*)iter, (void*)iter->ec);
                parsec_gpu_task_ring_append(&again_ring, iter);
            } else {
                assert( PARSEC_HOOK_RETURN_ASYNC != iter->last_status );
                rc = PARSEC_HOOK_RETURN_DONE;
                if( iter->complete_stage )
                    rc = iter->complete_stage(gpu_device, &iter, stream);
                /* the task can be withdrawn by the system */
                if( NULL != iter )
                    parsec_device_sort_stage_result(rc, iter, &done_ring, &async_ring, &error_task, &error_rc);
            }
            iter = next;
        } while( NULL != iter );

        /* Hand the completed tasks to the upper level right away. */
        if( (NULL != done_ring) || (NULL != async_ring) || (NULL != error_task) ) {
            if( NULL != again_ring ) {
                /* only possible when batching, so these are single tasks */
                assert(batch);
                parsec_list_nolock_chain_front(stream->fifo_pending, &again_ring->list_item);
            }
            /* Execution streams delaying batchable tasks submit them as soon as the
             * stream drained, instead of waiting for the next visit of the stream. */
            if( batch || !parsec_gpu_exec_delay_batch || (NULL != error_task) )
                goto complete;
        }
    }

    /* Retry the tasks that requested it first (they belong to the same batch,
     * or form the unit created by the submit function), otherwise take tasks
     * from the pending queue. When batching, a single ring is processed per
     * call. Without batching, tasks are submitted as long as there is room on
     * the stream. Stop as soon as tasks are delayed or an error occurred. */
    ring = again_ring;
    while( (NULL == stream->tasks[stream->start]) &&
           (NULL == next_ring) && (NULL == error_task) ) {
        if( NULL == ring ) {
            if( batch ) {
                ring = parsec_device_stream_grab_ring(gpu_device, stream, batch);
            } else {
                ring = parsec_device_exec_ready_grab(gpu_device, stream, visit);
            }
        }
        if( NULL == ring ) {  /* No tasks, we're done */
            break;
        }

        rc = progress_fct( gpu_device, ring, stream );
        if( !batch ) {
            ring->last_status = rc;
        }

        event_ring = NULL;
        iter = ring;
        ring = NULL;
        do {
            next = parsec_gpu_task_ring_next_unit(iter, batch);
            rc = iter->last_status;
            if( (rc > 0) || (PARSEC_HOOK_RETURN_AGAIN == rc) ||
                ((0 == rc) && !parsec_device_skip_empty_events) ) {
                /**
                 * Do not skip the gpu event generation. The problem is that some of the inputs
                 * might be in the pipe of being transferred to the GPU. If we activate this task
                 * too early, it might get executed before the data is available on the GPU.
                 * Obviously, this lead to incorrect results.
                 * The progress result is kept in last_status while the task is parked behind
                 * the event. In particular, AGAIN is not an error: it means the event completion
                 * path must retry this same stage instead of advancing the task.
                 */
                parsec_gpu_task_ring_append(&event_ring, iter);
            } else if( 0 == rc ) {
                /* Nothing was added on the stream for this task, skip the event */
                parsec_device_stream_trace_end(stream, iter);
                rc = PARSEC_HOOK_RETURN_DONE;
                if( iter->complete_stage )
                    rc = iter->complete_stage(gpu_device, &iter, stream);
                if( NULL != iter )
                    parsec_device_sort_stage_result(rc, iter, &done_ring, &async_ring, &error_task, &error_rc);
            } else if( PARSEC_HOOK_RETURN_NEXT == rc ) {
                /* We are running into physical constraints and need to delay the resubmission
                 * of this task as much as possible, but without loosing track of it. */
                parsec_gpu_task_ring_append(&next_ring, iter);
            } else if( PARSEC_HOOK_RETURN_BATCH_WAIT == rc ) {
                /* The batch head wants to wait for more tasks: park it with its followers
                 * in its batch group. It is not resumed again during this visit. */
                assert(!batch);
                parsec_device_exec_ready_park(gpu_device, iter, visit);
            } else {
                /* Withdrawn from the device, or something else is going on with this task:
                 * return it to the upper level for final decision on its fate. */
                parsec_device_sort_stage_result(rc, iter, &done_ring, &async_ring, &error_task, &error_rc);
            }
            iter = next;
        } while( NULL != iter );

        if( NULL != event_ring ) {
            parsec_device_stream_record(gpu_device, stream, event_ring);
        }
        /* When batching, move on to the next stage once a ring has been processed, so
         * that all stages progress evenly. In any case, hand the tasks that completed
         * the stage to the upper level right away. */
        if( batch || (NULL != done_ring) )
            break;
    }

    assert(NULL == ring);

  complete:
    if( NULL != next_ring ) {
        /* Dont reorder the push_back, see above. */
        iter = next_ring;
        do {
            next = parsec_gpu_task_ring_next_unit(iter, batch);
            parsec_gpu_stream_push_pending(gpu_device, stream, iter);
            iter = next;
        } while( NULL != iter );
    }
    if( NULL != error_task ) {
        /* The device will be disabled, no need to take care of the other tasks */
        *out_task = error_task;
        return error_rc;
    }
    if( NULL != async_ring ) {
        if( NULL == done_ring ) {
            *out_task = async_ring;
            return PARSEC_HOOK_RETURN_ASYNC;
        }
        /* The tasks in done_ring keep this thread managing the device */
        parsec_device_release_withdrawn_tasks(gpu_device, async_ring);
    }
    if( NULL != done_ring ) {
        *out_task = done_ring;
        return PARSEC_HOOK_RETURN_DONE;
    }
    return (NULL != next_ring) ? PARSEC_HOOK_RETURN_NEXT : PARSEC_HOOK_RETURN_DONE;
}

/**
 *  @brief This function prepare memory on the target device for all the inputs and output
 *  of the task, and then initiate the necessary copies from the best location of the input
 *  data. The best location is defined as any other accelerator that has the same version
 *  of the data (taking advantage of faster accelerator-to-accelerator connectors, such as
 *  NVLink), or from the CPU memory if no other candidate is found.
 *  The copies are not issued by this function: the flows to be transferred are
 *  marked in @p transfer_mask, and the caller must issue the transfers for them,
 *  even if an error is returned.
 *
 *  @returns
 *     a positive number: the number of data to be moved.
 *     PARSEC_HOOK_RETURN_DONE: all data is already available on the device.
 *     PARSEC_HOOK_RETURN_NEXT: no room on the device for the data of this task, and
 *                              no memory has been released since the last attempt.
 *     PARSEC_HOOK_RETURN_AGAIN: retry once the operations queued on the stream completed.
 *     PARSEC_HOOK_RETURN_ASYNC: the (prefetch) task has been released.
 */
static int
parsec_device_kernel_push_task( parsec_device_gpu_module_t      *gpu_device,
                                parsec_gpu_task_t               *gpu_task,
                                parsec_gpu_exec_stream_t        *gpu_stream,
                                uint32_t                        *transfer_mask )
{
    parsec_task_t *this_task = gpu_task->ec;
    const parsec_flow_t *flow;
    int i, ret = 0, how_many = 0;
#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
#endif

    /* If no changes were made to the available memory dont waste time, the reservation
     * would fail again. Report the lack of memory every time (and not only on the
     * attempt that failed), so that the scheduler can trigger evictions whenever no
     * other task progresses. */
    if( gpu_task->last_data_check_epoch == gpu_device->data_avail_epoch )
        return PARSEC_HOOK_RETURN_NEXT;
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]: Try to Push %s",
                         gpu_device->super.device_index, gpu_device->super.name,
                         parsec_device_describe_gpu_task(tmp, MAX_TASK_STRLEN, gpu_task) );

    if( PARSEC_GPU_TASK_TYPE_PREFETCH == gpu_task->task_type ) {
        if( NULL == gpu_task->ec->data[0].data_in->original ) {
            /* The PREFETCH order comes after the copy was detached and released, ignore it */
            PARSEC_DEBUG_VERBOSE(3, parsec_gpu_output_stream,
                                 "GPU[%d:%s]: %s has been released already, destroying prefetch request",
                                 gpu_device->super.device_index, gpu_device->super.name,
                                 parsec_device_describe_gpu_task(tmp, MAX_TASK_STRLEN, gpu_task));
            parsec_device_release_resources_prefetch_task(gpu_device, &gpu_task);
            return PARSEC_HOOK_RETURN_ASYNC;
        }
        if( NULL != gpu_task->ec->data[0].data_in->original->device_copies[gpu_device->super.device_index] &&
            gpu_task->ec->data[0].data_in->original->owner_device == gpu_device->super.device_index ) {
            /* There is already a copy of this data in the GPU */
            PARSEC_DEBUG_VERBOSE(3, parsec_gpu_output_stream,
                                 "GPU[%d:%s]: %s data_copy at index %d is %p, destroying prefetch request",
                                 gpu_device->super.device_index, gpu_device->super.name,
                                 parsec_device_describe_gpu_task(tmp, MAX_TASK_STRLEN, gpu_task),
                                 gpu_device->super.device_index,
                                 gpu_task->ec->data[0].data_in->original->device_copies[gpu_device->super.device_index]);
            parsec_device_release_resources_prefetch_task(gpu_device, &gpu_task);
            return PARSEC_HOOK_RETURN_ASYNC;
        }
    }

    /* Do we have enough available memory on the GPU to hold the input and output data ?
     * Read the epoch before trying: memory released by other threads while we try
     * (e.g., discarded data, see parsec_data_discard()) advances the epoch, and must make
     * the next attempt go through. Reading the epoch after the failed attempt would mark
     * such a release as already seen, and if nothing else is released afterwards the task
     * would never be tried again. */
    const uint64_t epoch_before = gpu_device->data_avail_epoch;
    ret = parsec_device_data_reserve_space( gpu_device, gpu_task );
    if( ret < 0 ) {
        gpu_task->last_data_check_epoch = epoch_before;
        return ret;
    }

    for( i = 0; i < this_task->task_class->nb_flows; i++ ) {

        flow = gpu_task->flow[i];
        /* Skip CTL flows */
        if(PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & flow->flow_flags)) continue;

        /* Make sure data_in is not NULL */
        if( NULL == this_task->data[i].data_in ) continue;

        /* The stage-in of this flow already happened during an earlier attempt to push
         * this task: doing it again would count the task again as a reader of the copy, and
         * overwrite the source of the transfer (whose readers are released on completion). */
        if( gpu_task->staged_in & (1U << i) ) {
            how_many++;
            continue;
        }

        /* If there is already a GPU data copy (set by reserve_device_space), and this copy
         * is not parsec-owned, don't stage in */
        if( NULL != this_task->data[i].data_out &&
            (0 == (this_task->data[i].data_out->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) ) continue;

        assert( NULL != parsec_data_copy_get_ptr(this_task->data[i].data_in)
             || NULL != this_task->data[i].data_in->alloc_cb );

        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\t\tIN  Data of %s <%x> on GPU",
                             gpu_device->super.device_index, gpu_device->super.name, flow->name,
                             this_task->data[i].data_out->original->key);
        ret = parsec_device_data_stage_in( gpu_device, flow,
                                           &(this_task->data[i]), gpu_task, gpu_stream, transfer_mask );
        if( ret < 0 ) {
            /* Transfers already decided for earlier flows are left in *transfer_mask:
             * those flows are already marked UNDER_TRANSFER and the caller must issue
             * a matching physical copy for them before propagating this error/retry.
             *
             * On a retry (AGAIN/NEXT) nothing releases that state here: complete_stage
             * is only set once the whole push succeeds, so parsec_device_callback_complete_push
             * does not run for this attempt. The destination copies stay UNDER_TRANSFER and
             * the source readers stay held until the task is pushed again. On that push the
             * flows take the already-under-transfer branch of parsec_device_data_stage_in
             * without re-issuing a copy, and the completion callback of the successful push
             * clears the state. With AGAIN the flushed copies are covered by the event
             * progress_stream records for this attempt; with NEXT no event is recorded, so
             * this is only safe because the input stream is in-order and the event recorded
             * by the later successful push covers the copies issued here. */
            return ret;
        }
        assert(i < (int)(sizeof(gpu_task->staged_in)*8));
        gpu_task->staged_in |= (1U << i);
        if( flow->flow_flags & PARSEC_FLOW_ACCESS_READ ) gpu_task->reader_held |= (1U << i);
        how_many += ret;
    }
    gpu_task->staged_in = 0;

    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]: Push task %s DONE",
                         gpu_device->super.device_index, gpu_device->super.name,
                         parsec_task_snprintf(tmp, MAX_TASK_STRLEN, this_task) );
    gpu_task->complete_stage = parsec_device_callback_complete_push;
#if defined(PARSEC_PROF_TRACE)
    gpu_task->prof_key_end = -1; /* We do not log that event as the completion of this task */
#endif
    return how_many;
}

/**
 * Issue the transfers decided for the tasks in @p tasks, as recorded in the flow
 * masks @p masks, on @p gpu_stream. The transfers of all tasks relying on the
 * @p default_stage function are merged into batched copies, the other tasks
 * issue their transfers through their own stage function. Tasks whose transfers
 * could not be issued get @p error_rc as last_status.
 */
static void
parsec_device_issue_transfers( parsec_device_gpu_module_t  *gpu_device,
                               parsec_gpu_exec_stream_t    *gpu_stream,
                               parsec_gpu_task_t          **tasks,
                               uint32_t                    *masks,
                               int                          nb_tasks,
                               bool                         stage_in,
                               int                          error_rc )
{
    parsec_device_copy_batch_t batch;
    parsec_device_gpu_module_t *dev = gpu_device;
    parsec_stage_in_function_t *stage_fct;
    int rc;

    batch.nb_items = 0;
    batch.nb_tasks = 0;
    for( int t = 0; t < nb_tasks; t++ ) {
        parsec_gpu_task_t *gpu_task = tasks[t];
        if( 0 == masks[t] ) continue;

        stage_fct = stage_in ? gpu_task->stage_in : gpu_task->stage_out;
        if( stage_fct == (stage_in ? parsec_default_gpu_stage_in : parsec_default_gpu_stage_out) ) {
            if( batch.nb_items + MAX_PARAM_COUNT > PARSEC_DEVICE_MAX_BATCH_COPIES ) {
                parsec_device_copy_batch_flush(gpu_device, &batch, gpu_stream, error_rc);
            }
            if( stage_in ) {
                parsec_default_gpu_stage_in_collect(gpu_task, masks[t], batch.dsts, batch.srcs,
                                                    batch.sizes, batch.directions, &batch.nb_items, &dev);
                rc = PARSEC_HOOK_RETURN_DONE;
            } else {
                rc = parsec_default_gpu_stage_out_collect(gpu_task, masks[t], batch.dsts, batch.srcs,
                                                          batch.sizes, batch.directions, &batch.nb_items, &dev);
            }
            /* all copies are issued by the device managing the tasks */
            assert(dev == gpu_device);
            batch.tasks[batch.nb_tasks++] = gpu_task;
            if( PARSEC_HOOK_RETURN_DONE != rc ) {
                gpu_task->last_status = error_rc;
            }
        } else if( NULL != stage_fct ) {
            rc = stage_fct(gpu_task, masks[t], gpu_stream);
            if( PARSEC_SUCCESS != rc ) {
                parsec_warning( "GPU[%d:%s]: gpu_task->%s rc=%d @%s:%d\n"
                                "\ttask %s transfer_mask=0x%x\n",
                                gpu_device->super.device_index, gpu_device->super.name,
                                stage_in ? "stage_in" : "stage_out", rc, __func__, __LINE__,
                                gpu_task->ec->task_class->name, masks[t]);
                gpu_task->last_status = error_rc;
            }
        }
    }
    parsec_device_copy_batch_flush(gpu_device, &batch, gpu_stream, error_rc);
    (void)dev;
}

/**
 *  @brief Stage in the data of a ring of tasks. Each task of the ring is handled as
 *  described in parsec_device_kernel_push_task(), and the outcome for each task is
 *  stored in its last_status. The transfers of all tasks are then issued together,
 *  merging the copies of the tasks using the default stage_in function into batched
 *  copies.
 *
 *  @returns PARSEC_HOOK_RETURN_DONE, per-task results are in last_status.
 */
static int
parsec_device_kernel_push( parsec_device_gpu_module_t      *gpu_device,
                           parsec_gpu_task_t               *gpu_tasks,
                           parsec_gpu_exec_stream_t        *gpu_stream)
{
    parsec_gpu_task_t *tasks[PARSEC_DEVICE_MAX_BATCH_SIZE];
    uint32_t masks[PARSEC_DEVICE_MAX_BATCH_SIZE];
    parsec_gpu_task_t *iter = gpu_tasks;
    int nb_tasks = 0;
    bool out_of_memory = false;

    /* Collect the tasks first, the stage function may release some of them. */
    do {
        assert(nb_tasks < PARSEC_DEVICE_MAX_BATCH_SIZE);
        tasks[nb_tasks++] = iter;
        iter = (parsec_gpu_task_t*)iter->list_item.list_next;
    } while( iter != gpu_tasks );

    for( int t = 0; t < nb_tasks; t++ ) {
        masks[t] = 0;
        if( out_of_memory ) {
            /* All tasks of the ring belong to the same batch group: once a task fails to
             * find room on the device the following ones would most likely fail too,
             * don't waste time scanning the LRU for them. */
            tasks[t]->last_status = PARSEC_HOOK_RETURN_NEXT;
            continue;
        }
        tasks[t]->last_status = parsec_device_kernel_push_task(gpu_device, tasks[t], gpu_stream, &masks[t]);
        out_of_memory = (PARSEC_HOOK_RETURN_NEXT == tasks[t]->last_status);
    }
    parsec_device_issue_transfers(gpu_device, gpu_stream, tasks, masks, nb_tasks,
                                  true, PARSEC_HOOK_RETURN_ERROR);
    return PARSEC_HOOK_RETURN_DONE;
}

/**
 * @brief Prepare a task for execution on the GPU. Basically, does some upstream initialization,
 * setup the profiling information and then calls directly into the task submission body. Upon
 * return from the body handle the state machine of the task, taking care of the special cases
 * such as AGAIN and ASYNC.
 * @returns An error if anything unexpected came out of the task submission body, otherwise
 */
static int
parsec_device_kernel_exec( parsec_device_gpu_module_t      *gpu_device,
                           parsec_gpu_task_t               *gpu_task,
                           parsec_gpu_exec_stream_t        *gpu_stream)
{
    parsec_advance_task_function_t progress_fct = gpu_task->submit;
    parsec_task_t* this_task = gpu_task->ec;
    int rc;

#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream, "GPU[%d:%s]:\tEnqueue on device %s stream %s"     ,
                         gpu_device->super.device_index, gpu_device->super.name, parsec_task_snprintf(tmp, MAX_TASK_STRLEN,
                         (parsec_task_t *) this_task), gpu_stream->name);
#endif /* defined(PARSEC_DEBUG_NOISIER) */
#if defined(PARSEC_PROF_TRACE)
    if (gpu_stream->prof_event_track_enable &&
        (0 == gpu_task->prof_key_end)) {
        parsec_task_class_t* tc = (parsec_task_class_t*)this_task->task_class;
        PARSEC_TASK_PROF_TRACE(gpu_stream->profiling,
                               PARSEC_PROF_FUNC_KEY_START(this_task->taskpool,
                                                          tc->task_class_id),
                               (parsec_task_t *) this_task, 1);
        gpu_task->prof_key_end = PARSEC_PROF_FUNC_KEY_END(this_task->taskpool, tc->task_class_id);
        gpu_task->prof_event_id = tc->key_functions->key_hash(
                                        tc->make_key(this_task->taskpool, ((parsec_task_t *) this_task)->locals), NULL);
        gpu_task->prof_tp_id = this_task->taskpool->taskpool_id;
    }
#endif /* PARSEC_PROF_TRACE */

#if defined(PARSEC_DEBUG_PARANOID)
    const parsec_flow_t *flow;
    for( int i = 0; i < this_task->task_class->nb_flows; i++ ) {
        /* Make sure data_in is not NULL */
        if( NULL == this_task->data[i].data_in ) continue;

        flow = gpu_task->flow[i];
        if(PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & flow->flow_flags)) continue;
        if( 0 == (this_task->data[i].data_out->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) continue;
        assert(this_task->data[i].data_out->data_transfer_status != PARSEC_DATA_STATUS_UNDER_TRANSFER);
    }
#endif /* defined(PARSEC_DEBUG_PARANOID) */

    /* The submit hook may turn gpu_task into a batch ring. Start from a clean
     * singleton so stale list links left by release-mode list operations cannot
     * be mistaken for a preexisting ring.
     * However, if the task returned PARSEC_HOOK_RETURN_AGAIN or was parked by
     * PARSEC_HOOK_RETURN_BATCH_WAIT, we must preserve the ring as it may contain
     * the follower tasks of the batch.
     */
    if ((gpu_task->last_status != PARSEC_HOOK_RETURN_AGAIN) &&
        (gpu_task->last_status != PARSEC_HOOK_RETURN_BATCH_WAIT)) {
        /* The task is being rescheduled, we need to reset the status */
        PARSEC_LIST_ITEM_SINGLETON(&gpu_task->list_item);
    }

    (void)this_task;
    rc = progress_fct( gpu_device, gpu_task, gpu_stream );
    if( (PARSEC_HOOK_RETURN_BATCH_WAIT == rc) &&
        (PARSEC_HOOK_RETURN_BATCH_WAIT != gpu_task->last_status) ) {
        gpu_task->batch_wait_start = take_time();
    }
    gpu_task->last_status = rc;
    /* Negative hook returns are scheduler control flow and must be propagated
     * immediately. Non-negative returns mean the submit hook queued GPU work,
     * so ask the stream progress engine to record an execution event -- unless
     * the hook reported that it queued nothing (nothing_queued): then there is
     * nothing to wait for, and the stage completes right away if empty events
     * are skipped (parsec_device_skip_empty_events).
     */
    if( rc < 0 ) {
        gpu_task->nothing_queued = 0;
        return rc;
    }
    if( gpu_task->nothing_queued ) {
        gpu_task->nothing_queued = 0;
        return 0;
    }
    return 1;
}

/**
 *  This function schedule the move of all the modified data for a
 *  specific task from the GPU memory into the main memory.
 *  The copies are not issued by this function: the flows to be transferred
 *  are marked in @p transfer_mask, and the caller must issue the transfers.
 *
 *  Returns: HOOK_ERROR if any error occurred.
 *           positive: the number of data to be moved.
 */
static int
parsec_device_kernel_pop_task( parsec_device_gpu_module_t   *gpu_device,
                               parsec_gpu_task_t            *gpu_task,
                               parsec_gpu_exec_stream_t     *gpu_stream,
                               uint32_t                     *transfer_mask )
{
    parsec_task_t *this_task = gpu_task->ec;
    parsec_gpu_data_copy_t     *gpu_copy;
    parsec_data_t              *original;
    size_t                      nb_elts;
    const parsec_flow_t        *flow;
    int how_many = 0, i, update_data_epoch = 0;
#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
#endif
    (void)gpu_stream;

    if (gpu_task->task_type == PARSEC_GPU_TASK_TYPE_D2HTRANSFER) {
        for( i = 0; i < this_task->locals[0].value; i++ ) {
            gpu_copy = this_task->data[i].data_out;
            /* If the gpu copy is not owned by parsec, we don't manage it at all */
            if( 0 == (gpu_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) continue;
            /* Sanity check: MAX_PARAM_COUNT may be increased to accommodate more parameters,
             * but the transfer_mask must still be able to represent all of them.
             */
            assert(i < (int)(sizeof(*transfer_mask)*8));
            *transfer_mask |= (1U << i);
            how_many++;
        }
        return how_many;
    }

    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                        "GPU[%d:%s]: Try to Pop %s",
                        gpu_device->super.device_index, gpu_device->super.name,
                        parsec_task_snprintf(tmp, MAX_TASK_STRLEN, this_task) );

    size_t pending_bytes = 0;
    int nb_pushout = 0;
    for( i = 0; i < this_task->task_class->nb_flows; i++ ) {
        /* We need to manage all data that has been used as input, even if they were read only */

        /* Make sure data_in is not NULL */
        if( NULL == this_task->data[i].data_in ) continue;

        flow = gpu_task->flow[i];
        if( PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & flow->flow_flags) )  continue;  /* control flow */

        gpu_copy = this_task->data[i].data_out;

        /* If the gpu copy is not owned by parsec, we don't manage it at all */
        if( 0 == (gpu_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) continue;

        original = gpu_copy->original;
        nb_elts = gpu_task->flow_nb_elts[i];

        assert( this_task->data[i].data_in == NULL || original == this_task->data[i].data_in->original );

#if 0
        if( (gpu_task->task_type != PARSEC_GPU_TASK_TYPE_D2D_COMPLETE) && !(flow->flow_flags & PARSEC_FLOW_ACCESS_WRITE) ) {
            /* Do not propagate GPU copies to successors (temporary solution) */
            this_task->data[i].data_out = original->device_copies[0];
            PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                 "GPU[%d:%s]: pop %s swap flow %d GPU read-only data_out %p [ref_count %d] with the corresponding CPU copy %p [ref_count %d] original %p",
                                 gpu_device->super.device_index, gpu_device->super.name,
                                     parsec_task_snprintf(tmp, MAX_TASK_STRLEN, this_task), i,
                                     gpu_copy, gpu_copy->super.super.obj_reference_count,
                                     this_task->data[i].data_out, this_task->data[i].data_out->super.super.obj_reference_count,
                                     original);
        }
#endif // 0

        PARSEC_DATA_LOCK(original);
        if( !(flow->flow_flags & PARSEC_FLOW_ACCESS_WRITE) && (gpu_task->pushout & (1U << i)) ) {
            /* Pushout of data the task only read: copy it to the host without taking
             * ownership. The task keeps its reader on the device copy until the epilog,
             * so the copy is not evicted or repurposed while the transfer reads it, and
             * concurrent readers of the copy are not disturbed. No transfer is needed if
             * the host copy is already current. */
            parsec_data_copy_t *cpu_copy = original->device_copies[0];
            const int held = (0 != (gpu_task->reader_held & (1U << i)));
            if( (cpu_copy->flags & PARSEC_DATA_FLAG_DISCARDED) ||
                ((NULL != cpu_copy->device_private) && (cpu_copy->version == gpu_copy->version)) ) {
                gpu_task->pushout &= ~(1U << i);
                if( !held ) {
                    /* added after the push: never staged in, no reader to release */
                    this_task->data[i].data_out = cpu_copy;
                    PARSEC_DATA_UNLOCK(original);
                    continue;
                }
                /* else handled below as a plain read */
            } else {
                if( !held ) {
                    /* added after the push: take the reader the transfer needs now. As
                     * for the write pushout this replaces, the copy is assumed to be the
                     * current one on this device (data_out was set when the flow was added). */
                    parsec_atomic_fetch_inc_int32(&gpu_copy->readers);
                }
                PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\tMove D2H read-only data <%s:%x> copy %p [ref_count %d, readers %d] requested",
                                     gpu_device->super.device_index, gpu_device->super.name, flow->name, original->key,
                                     gpu_copy, gpu_copy->super.super.obj_reference_count, gpu_copy->readers);
                gpu_device->super.required_data_out += nb_elts;
                assert(flow->flow_index < (sizeof(*transfer_mask)*8));
                *transfer_mask |= (1U << flow->flow_index);
                pending_bytes += nb_elts;
                nb_pushout++;
                PARSEC_DATA_UNLOCK(original);
                continue;
            }
        }
        if( flow->flow_flags & PARSEC_FLOW_ACCESS_READ ) {
            int current_readers = parsec_atomic_fetch_sub_int32(&gpu_copy->readers, 1) - 1;
            if( current_readers < 0 ) {
                PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                     "GPU[%d:%s]: While trying to Pop %s, gpu_copy %p [ref_count %d] on flow %d with original %p had a negative number of readers (%d)",
                                     gpu_device->super.device_index, gpu_device->super.name,
                                     parsec_task_snprintf(tmp, MAX_TASK_STRLEN, this_task),
                                     gpu_copy, gpu_copy->super.super.obj_reference_count,
                                     i, original, current_readers);
            }
            assert(current_readers >= 0);
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:\tread copy %p [ref_count %d] on flow %s has readers (%i)",
                                 gpu_device->super.device_index, gpu_device->super.name, gpu_copy, gpu_copy->super.super.obj_reference_count, flow->name, current_readers);
            if (flow->flow_flags == PARSEC_FLOW_ACCESS_READ) {
                /* Do not propagate GPU copies to successors */
                this_task->data[i].data_out = original->device_copies[0];
                if( (0 == current_readers) && gpu_copy->coherency_state == PARSEC_DATA_COHERENCY_SHARED ) {
                    PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                        "GPU[%d:%s]:\tMake read-only copy %p [ref_count %d] available on flow %s",
                                        gpu_device->super.device_index, gpu_device->super.name, gpu_copy, gpu_copy->super.super.obj_reference_count, flow->name);
                    parsec_list_item_ring_chop((parsec_list_item_t*)gpu_copy);
                    PARSEC_LIST_ITEM_SINGLETON(gpu_copy); /* TODO: singleton instead? */
                    parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, (parsec_list_item_t*)gpu_copy);
                    update_data_epoch = 1;
                    PARSEC_DATA_UNLOCK(original);
                    continue;  /* done with this element, go for the next one */
                } else if (gpu_copy->coherency_state != PARSEC_DATA_COHERENCY_SHARED) {
                    PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                        "GPU[%d:%s]:\tMake read-only copy %p [ref_count %d] available to owned LRU",
                                        gpu_device->super.device_index, gpu_device->super.name, gpu_copy, gpu_copy->super.super.obj_reference_count);
                    parsec_list_item_ring_chop((parsec_list_item_t*)gpu_copy);
                    PARSEC_LIST_ITEM_SINGLETON(gpu_copy); /* TODO: singleton instead? */
                    parsec_list_nolock_push_back(&gpu_device->gpu_mem_owned_lru, (parsec_list_item_t*)gpu_copy);
                    PARSEC_DATA_UNLOCK(original);
                    continue;  /* done with this element, go for the next one */
                }
            }
        }
        if( flow->flow_flags & PARSEC_FLOW_ACCESS_WRITE ) {
            assert( gpu_copy == parsec_data_get_copy(gpu_copy->original, gpu_device->super.device_index) );

            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                "GPU[%d:%s]:\tOUT Data copy %p [ref_count %d] for flow %s",
                                gpu_device->super.device_index, gpu_device->super.name, gpu_copy, gpu_copy->super.super.obj_reference_count, flow->name);

            /* Stage the transfer of the data back to main memory */
            gpu_device->super.required_data_out += nb_elts;
            assert( ((parsec_list_item_t*)gpu_copy)->list_next == (parsec_list_item_t*)gpu_copy );
            assert( ((parsec_list_item_t*)gpu_copy)->list_prev == (parsec_list_item_t*)gpu_copy );

            assert( PARSEC_DATA_COHERENCY_OWNED == gpu_copy->coherency_state );
            if( gpu_task->pushout & (1 << i) ) {
                /* TODO: make sure no readers are working on the CPU version */
                original = gpu_copy->original;
                PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                    "GPU[%d:%s]:\tMove D2H data <%s:%x> copy %p [ref_count %d] -- D:%p -> H:%p requested",
                                    gpu_device->super.device_index, gpu_device->super.name, flow->name, original->key, gpu_copy, gpu_copy->super.super.obj_reference_count,
                                     (void*)gpu_copy->device_private, original->device_copies[0]->device_private);
#if defined(PARSEC_PROF_TRACE)
                if( gpu_stream->prof_event_track_enable ) {
                    if(gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_DATA_OUT) {
                        parsec_profile_data_collection_info_t info;
                        if( NULL != original->dc ) {
                            info.desc    = original->dc;
                            info.data_id = original->key;
                        } else {
                            info.desc    = (parsec_dc_t*)original;
                            info.data_id = -1;
                        }
                        gpu_task->prof_key_end = parsec_gpu_moveout_key_end;
                        gpu_task->prof_tp_id   = this_task->taskpool->taskpool_id;
                        gpu_task->prof_event_id = this_task->task_class->key_functions->key_hash(this_task->task_class->make_key(this_task->taskpool, this_task->locals), NULL);
                        PARSEC_PROFILING_TRACE(gpu_stream->profiling,
                                               parsec_gpu_moveout_key_start,
                                               gpu_task->prof_event_id,
                                               gpu_task->prof_tp_id,
                                               &info);
                    } else {
                        gpu_task->prof_key_end = -1;
                    }
                }
#endif
                /* Defer the actual transfer: accumulate this flow into transfer_mask,
                 * the caller issues the transfers of all flows (and tasks) at once. */
                assert(flow->flow_index < (sizeof(*transfer_mask)*8));
                *transfer_mask |= (1U << flow->flow_index);
                pending_bytes += nb_elts; /* TODO: not hardcoded, use datatype size */
                nb_pushout++;
            } else {
                assert( 0 == gpu_copy->readers );
            }
        }
        PARSEC_DATA_UNLOCK(original);
    }

    if( 0 != nb_pushout ) {
        gpu_device->super.data_out_to_host += pending_bytes;
        how_many += nb_pushout;
    }

    gpu_task->reader_held = 0;  /* released above, or held by a read-only pushout until the epilog */
    if( update_data_epoch ) {
        gpu_device->data_avail_epoch++;
    }
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]: Pop %s DONE (return %d data epoch %"PRIu64")",
                         gpu_device->super.device_index, gpu_device->super.name,
                         parsec_task_snprintf(tmp, MAX_TASK_STRLEN, this_task), how_many, gpu_device->data_avail_epoch );

    return how_many;
}

/**
 *  @brief Stage out the data of a ring of tasks. Each task of the ring is handled as
 *  described in parsec_device_kernel_pop_task(), and the outcome for each task is
 *  stored in its last_status. The transfers of all tasks are then issued together,
 *  merging the copies of the tasks using the default stage_out function into batched
 *  copies.
 *
 *  @returns PARSEC_HOOK_RETURN_DONE, per-task results are in last_status.
 */
static int
parsec_device_kernel_pop( parsec_device_gpu_module_t   *gpu_device,
                          parsec_gpu_task_t            *gpu_tasks,
                          parsec_gpu_exec_stream_t     *gpu_stream)
{
    parsec_gpu_task_t *tasks[PARSEC_DEVICE_MAX_BATCH_SIZE];
    uint32_t masks[PARSEC_DEVICE_MAX_BATCH_SIZE];
    parsec_gpu_task_t *iter = gpu_tasks;
    int nb_tasks = 0;

    do {
        assert(nb_tasks < PARSEC_DEVICE_MAX_BATCH_SIZE);
        tasks[nb_tasks++] = iter;
        iter = (parsec_gpu_task_t*)iter->list_item.list_next;
    } while( iter != gpu_tasks );

    for( int t = 0; t < nb_tasks; t++ ) {
        masks[t] = 0;
        tasks[t]->last_status = parsec_device_kernel_pop_task(gpu_device, tasks[t], gpu_stream, &masks[t]);
    }
    parsec_device_issue_transfers(gpu_device, gpu_stream, tasks, masks, nb_tasks,
                                  false, PARSEC_HOOK_RETURN_DISABLE);
    return PARSEC_HOOK_RETURN_DONE;
}

/**
 * Make sure all data on the device is correctly put back into the queues.
 */
static int
parsec_device_kernel_epilog( parsec_device_gpu_module_t *gpu_device,
                             parsec_gpu_task_t          *gpu_task )
{
    parsec_task_t *this_task = gpu_task->ec;
    parsec_gpu_data_copy_t     *gpu_copy, *cpu_copy;
    parsec_data_t              *original;
    int i;

#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]: Epilog of %s",
                         gpu_device->super.device_index, gpu_device->super.name,
                         parsec_task_snprintf(tmp, MAX_TASK_STRLEN, this_task) );
#endif

    for( i = 0; i < this_task->task_class->nb_flows; i++ ) {
        /* Make sure data_in is not NULL */
        if( NULL == this_task->data[i].data_in ) continue;

        /* Don't bother if there is no real data (aka. CTL or no output) */
        if(NULL == this_task->data[i].data_out) continue;


        if( !(gpu_task->flow[i]->flow_flags & PARSEC_FLOW_ACCESS_WRITE) ) {
            if( gpu_task->pushout & (1U << i) ) {
                /* read-only pushout (see pop): the host copy now holds the device data.
                 * Both copies are valid; release the reader held since the pop. */
                gpu_copy = this_task->data[i].data_out;
                original = gpu_copy->original;
                cpu_copy = original->device_copies[0];
                PARSEC_DATA_LOCK(original);
                cpu_copy->version = gpu_copy->version;
                cpu_copy->coherency_state = PARSEC_DATA_COHERENCY_SHARED;
                gpu_copy->coherency_state = PARSEC_DATA_COHERENCY_SHARED;
                this_task->data[i].data_out = cpu_copy;  /* as pop does for read-only flows */
                int current_readers = parsec_atomic_fetch_sub_int32(&gpu_copy->readers, 1) - 1;
                assert(current_readers >= 0);
                /* the copy is SHARED now: (re)list it on the read LRU, as the write pushout
                 * did, even if others still read it (eviction skips copies with readers).
                 * It must not be left unlisted: not every reader is released by a pop that
                 * would list it again (e.g., TTG's remote sends hold readers until the
                 * transfer completes), and an unlisted copy is never released, which also
                 * leaves a discarded copy uncounted (nb_discarded). It may sit on the owned
                 * LRU, put there by another reader's pop while it was OWNED. */
                parsec_list_item_ring_chop((parsec_list_item_t*)gpu_copy);
                PARSEC_LIST_ITEM_SINGLETON(gpu_copy);
                parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, (parsec_list_item_t*)gpu_copy);
                if( 0 == current_readers ) {
                    gpu_device->data_avail_epoch++;
                }
                PARSEC_DATA_UNLOCK(original);
                PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                     "GPU[%d:%s]: read-only pushout of copy %p [ref_count %d] done, readers %d",
                                     gpu_device->super.device_index, gpu_device->super.name,
                                     gpu_copy, gpu_copy->super.super.obj_reference_count, current_readers);
            }
            /* otherwise data_out for read only flows has been overwritten in pop */
            continue;
        }

        gpu_copy = this_task->data[i].data_out;
        original = gpu_copy->original;
        cpu_copy = original->device_copies[0];

        /* If it is a copy managed by the user, don't bother either */
        if( 0 == (gpu_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) continue;

        /**
         * There might be a race condition here. We can't assume the first CPU
         * version is the corresponding CPU copy, as a new CPU-bound data
         * might have been created meanwhile.
         *
         * WARNING: For now we always forward the cpu_copy to the next task, to
         * do that, we lie to the engine by updating the CPU copy to the same
         * status than the GPU copy without updating the data itself. Thus, the
         * cpu copy is really invalid. this is related to Issue #88, and the
         * fact that:
         *      - we don't forward the gpu copy as output
         *      - we always take a cpu copy as input, so it has to be in the
         *        same state as the GPU to prevent an extra data movement.
         */
        assert( PARSEC_DATA_COHERENCY_OWNED == gpu_copy->coherency_state );

        /* Don't mess with the host copy if it's not allocated */
#if 0
        // TODO: THIS IS INSANE! Why do we mess with the CPU copy if we haven't done a pushout?
        if ( NULL != cpu_copy->device_private ) {
            gpu_copy->coherency_state = PARSEC_DATA_COHERENCY_SHARED;
            cpu_copy->coherency_state = PARSEC_DATA_COHERENCY_SHARED;
            cpu_copy->version = gpu_copy->version;
            PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                "GPU[%d:%s]: CPU copy %p [ref_count %d, ptr %p] gets the same version %d as GPU copy %p [ref_count %d]",
                                gpu_device->super.device_index, gpu_device->super.name,
                                cpu_copy, cpu_copy->super.super.obj_reference_count, cpu_copy->device_private, cpu_copy->version,
                                gpu_copy, gpu_copy->super.super.obj_reference_count);
        } else
#endif // 0
        {
            PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                "GPU[%d:%s]: CPU copy %p [ref_count %d] version not updated to %d of GPU copy %p [ref_count %d] because no host data allocated",
                                gpu_device->super.device_index, gpu_device->super.name,
                                cpu_copy, cpu_copy->super.super.obj_reference_count, cpu_copy->version, gpu_copy, gpu_copy->super.super.obj_reference_count);
        }

        /**
         * Let's lie to the engine by reporting that working version of this
         * data is now on the CPU.
         */
        this_task->data[i].data_out = cpu_copy;

        assert( 0 <= gpu_copy->readers );

        if ((cpu_copy->flags & PARSEC_DATA_FLAG_DISCARDED) &&
            !parsec_atomic_cas_int32(&gpu_copy->readers, 0, -PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL)) {
            /* Another device already reads this copy as the source of a D2D transfer (it took a
             * reader without a lock, see the source selection in the stage-in): the copy must
             * outlive the transfer-complete command that will be sent here. Keep it listed;
             * parsec_device_memory_release_discarded() releases it once the readers are gone. */
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s] Discarded GPU copy %p still has %d readers, deferring its release",
                                 gpu_device->super.device_index, gpu_device->super.name, gpu_copy, gpu_copy->readers);
            parsec_list_item_ring_chop((parsec_list_item_t*)gpu_copy);
            PARSEC_LIST_ITEM_SINGLETON(gpu_copy);
            parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, (parsec_list_item_t*)gpu_copy);
        } else if (cpu_copy->flags & PARSEC_DATA_FLAG_DISCARDED) {
            /* readers now hold the sentinel: a D2D source selection backs off this copy */
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s] Release discarded GPU copy %p (device_ptr %p) [ref_count %d: must be 1], attached to %p",
                                 gpu_device->super.device_index, gpu_device->super.name,
                                 gpu_copy, gpu_copy->device_private, gpu_copy->super.super.obj_reference_count,
                                 original);
            parsec_list_item_ring_chop((parsec_list_item_t*)gpu_copy);
            PARSEC_LIST_ITEM_SINGLETON(gpu_copy);
            /* release the original and */
            parsec_device_release_gpu_copy(gpu_device, gpu_copy);
            parsec_atomic_fetch_dec_int64(&gpu_device->super.nb_discarded);
        } else if( gpu_task->pushout & (1 << i)) {
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU copy %p [ref_count %d] moved to the read LRU in %s",
                                 gpu_copy, gpu_copy->super.super.obj_reference_count, __func__);
            parsec_list_item_ring_chop((parsec_list_item_t*)gpu_copy);
            PARSEC_LIST_ITEM_SINGLETON(gpu_copy);
            gpu_copy->coherency_state = PARSEC_DATA_COHERENCY_SHARED;
            cpu_copy->coherency_state = PARSEC_DATA_COHERENCY_SHARED;
            cpu_copy->version = gpu_copy->version;
            parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, (parsec_list_item_t*)gpu_copy);
        } else {
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU copy %p [ref_count %d] moved to the owned LRU in %s",
                                 gpu_copy, gpu_copy->super.super.obj_reference_count, __func__);
            parsec_list_item_ring_chop((parsec_list_item_t*)gpu_copy);
            PARSEC_LIST_ITEM_SINGLETON(gpu_copy);
            parsec_list_nolock_push_back(&gpu_device->gpu_mem_owned_lru, (parsec_list_item_t*)gpu_copy);
        }
    }
    return 0;
}

/** @brief Release the GPU copies of the data used in WRITE mode.
 *
 * @details This function can be used when the GPU task didn't run
 *          to completion on the device (either due to an error, or
 *          simply because the body requested a reexecution on a
 *          different location). It releases the GPU copies of the
 *          output data, allowing them to be reused by the runtime.
 *          This function has the drawback of kicking in too late,
 *          after all data transfers have been completed toward the
 *          device.
 *
 * @param [IN] gpu_device, the GPU device the the task has been
 *             supposed to execute.
 * @param [IN] gpu_task, the task that has been cancelled, and which
 *             needs it's data returned to the runtime.
 * @return Currently only success.
 */
static int
parsec_device_kernel_cleanout( parsec_device_gpu_module_t *gpu_device,
                               parsec_gpu_task_t          *gpu_task )
{
    parsec_task_t *this_task = gpu_task->ec;
    parsec_gpu_data_copy_t     *gpu_copy, *cpu_copy;
    parsec_data_t              *original;
    int i, data_avail_epoch = 0;

#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]: Cleanup of %s",
                         gpu_device->super.device_index, gpu_device->super.name,
                         parsec_task_snprintf(tmp, MAX_TASK_STRLEN, this_task) );
#endif

    for( i = 0; i < this_task->task_class->nb_flows; i++ ) {
        /* Make sure data_in is not NULL */
        if( NULL == this_task->data[i].data_in ) continue;

        /* Don't bother if there is no real data (aka. CTL or no output) */
        if(NULL == this_task->data[i].data_out) continue;
        if( !(gpu_task->flow[i]->flow_flags & PARSEC_FLOW_ACCESS_WRITE) ) {
            /* Warning data_out for read only flows has been overwritten in pop */
            continue;
        }

        gpu_copy = this_task->data[i].data_out;
        original = gpu_copy->original;
        PARSEC_DATA_LOCK(original);
        assert(gpu_copy->super.super.obj_reference_count > 1);
        /* Issue #134 */
        parsec_data_copy_detach(original, gpu_copy, gpu_device->super.device_index);
        gpu_copy->coherency_state = PARSEC_DATA_COHERENCY_SHARED;
        cpu_copy = original->device_copies[0];

        /**
         * Let's lie to the engine by reporting that working version of this
         * data (aka. the one that GEMM worked on) is now on the CPU.
         */
        this_task->data[i].data_out = cpu_copy;
        if( 0 != (gpu_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) {
            parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, (parsec_list_item_t*)gpu_copy);
        }
        PARSEC_DATA_UNLOCK(original);
        data_avail_epoch++;
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU copy %p [ref_count %d] moved to the read LRU in %s\n",
                             gpu_copy, gpu_copy->super.super.obj_reference_count, __func__);
    }
    if( data_avail_epoch )  /* Update data availability epoch */
        gpu_device->data_avail_epoch++;
    return 0;
}

/* parsec_lifo_detach_chain() returns tasks in LIFO order (most recently
 * pushed first). parsec_heap_push_chain() stamps the FIFO tie-break
 * sequence number in traversal order, so pushing a LIFO-ordered chain
 * directly would give newer tasks smaller (i.e. "older") sequence numbers,
 * inverting arrival-order fairness among equal-priority tasks within a
 * single detached batch. Reverse the chain in place so it is walked
 * oldest-first, matching true arrival order. */
static parsec_list_item_t *
parsec_gpu_pending_chain_reverse(parsec_list_item_t *chain)
{
    parsec_list_item_t *prev = NULL;
    while (NULL != chain) {
        parsec_list_item_t *next = (parsec_list_item_t *)chain->list_next;
        chain->list_next = prev;
        prev = chain;
        chain = next;
    }
    return prev;
}

/* Drain the gpu_mem_inbox to reclaim lru elements (manager or data thread only) */
static inline void
parsec_device_drain_mem_inbox( parsec_device_gpu_module_t* gpu_device )
{
    parsec_gpu_data_copy_t *gpu_copy;

    if( parsec_lifo_is_empty(&gpu_device->gpu_mem_inbox) )
        return;
    while( NULL != (gpu_copy = (parsec_gpu_data_copy_t*)parsec_lifo_pop(&gpu_device->gpu_mem_inbox)) ) {
        PARSEC_LIST_ITEM_SINGLETON(gpu_copy);
        /* dirty copies (e.g., OWNED copies used as the source of a D2D transfer) must be
         * written back before they are evicted, so they go to the owned LRU */
        bool owned = (NULL != gpu_copy->original &&
                      PARSEC_DATA_COHERENCY_SHARED != gpu_copy->coherency_state);
        parsec_list_nolock_push_back(owned ? &gpu_device->gpu_mem_owned_lru : &gpu_device->gpu_mem_lru,
                                     (parsec_list_item_t*)gpu_copy);
    }
}

/* Detach the shared pending queue into the heap and pop the next chain of tasks
 * (a ring of same-batch tasks), or NULL. */
static parsec_gpu_task_t*
parsec_device_fetch_pending_chain( parsec_device_gpu_module_t* gpu_device )
{
    parsec_gpu_task_t *gpu_task;
    parsec_list_item_t *chain = parsec_lifo_detach_chain(&gpu_device->pending);

    if( NULL != chain ) {
        chain = parsec_gpu_pending_chain_reverse(chain);
        parsec_heap_push_chain(&gpu_device->pending_heap, chain);
    }
    gpu_task = (parsec_gpu_task_t*)parsec_heap_pop(&gpu_device->pending_heap);
    if( NULL == gpu_task )
        return NULL;
    gpu_task->last_data_check_epoch = gpu_device->data_avail_epoch - 1;  /* force at least one tour */
    if( PARSEC_GPU_TASK_TYPE_D2D_COMPLETE == gpu_task->task_type )
        return gpu_task;
    int chain_len = 1;
    bool can_batch = parsec_gpu_task_selected_chore_allows_batch(gpu_task->ec, (parsec_device_module_t*)gpu_device);
    while( can_batch && chain_len < PARSEC_DEVICE_MAX_BATCH_SIZE ) {
        parsec_gpu_task_t *candidate = (parsec_gpu_task_t*)parsec_heap_peek(&gpu_device->pending_heap);
        if( NULL == candidate ||
            !parsec_gpu_task_same_batch(gpu_task, candidate) ||
            !parsec_gpu_task_selected_chore_allows_batch(candidate->ec, (parsec_device_module_t*)gpu_device) )
            break;
        parsec_heap_pop(&gpu_device->pending_heap);
        parsec_list_item_ring_push((parsec_list_item_t*)gpu_task, (parsec_list_item_t*)candidate);
        chain_len++;
    }
    return gpu_task;
}

static void*
parsec_gpu_dthread_main( void *arg )
{
    parsec_gpu_dthread_t *dt = (parsec_gpu_dthread_t*)arg;
    parsec_device_gpu_module_t *gpu_device = dt->gpu_device;
    const int dev_idx = gpu_device->super.device_index;
    const int nexec = gpu_device->num_exec_streams - 2;
    parsec_gpu_task_t *gpu_task, *progress_task, *iter, *next, *fin;
    int rc, rr = 0, idle = 0;
    int clear_device_counter = PARSEC_DEVICE_CLEAR_EVERY;

    parsec_gpu_dthread_self = dt;
#if defined(__linux__)
    prctl(PR_SET_TIMERSLACK, 1000UL);  /* 1 us: the idle naps must stay short */
#endif
    if( PARSEC_SUCCESS != gpu_device->set_device(gpu_device) ) {
        parsec_fatal("GPU[%d:%s]: data thread could not set the device", dev_idx, gpu_device->super.name);
    }

    while( !dt->stop ) {
        /* The device has work while the manager accounts for tasks, or evictions are in flight */
        if( gpu_device->mutex <= 0 && 0 == active_w2r_tasks[dev_idx] &&
            0 == dt->executed.n && 0 == dt->cleanout.n ) {
            if( ++idle > 4096 ) {
                struct timespec delay = { .tv_sec = 0, .tv_nsec = 5000 };
                nanosleep(&delay, NULL);
            }
            continue;
        }
        idle = 0;

        parsec_device_drain_mem_inbox(gpu_device);

        /* Tasks that returned NEXT from the execution stage */
        if( parsec_gpu_hq_take(&dt->cleanout, &dt->d_cleanout) ) {
            for( int i = 0; i < dt->d_cleanout.n; i++ ) {
                parsec_device_kernel_cleanout(gpu_device, dt->d_cleanout.buf[i]);
                parsec_gpu_hq_push(&dt->resched, dt->d_cleanout.buf[i]);
            }
            dt->d_cleanout.n = 0;
        }
        /* Tasks that completed the execution stage go to the stage-out stream */
        if( parsec_gpu_hq_take(&dt->executed, &dt->d_executed) ) {
            for( int i = 0; i < dt->d_executed.n; i++ )
                parsec_gpu_stream_push_pending(gpu_device, gpu_device->exec_stream[1], dt->d_executed.buf[i]);
            dt->d_executed.n = 0;
        }

        /* Stage in */
        gpu_task = parsec_device_fetch_pending_chain(gpu_device);
        if( (NULL != gpu_task) && (PARSEC_GPU_TASK_TYPE_D2D_COMPLETE == gpu_task->task_type) ) {
            parsec_gpu_stream_push_pending(gpu_device, gpu_device->exec_stream[1], gpu_task);
            gpu_task = NULL;
        }
        rc = parsec_device_progress_stream( gpu_device, gpu_device->exec_stream[0],
                                            parsec_device_kernel_push, gpu_task, &progress_task, true );
        rr = (rr + 1) % nexec;
        if( rc < 0 ) {
            if( PARSEC_HOOK_RETURN_ERROR == rc )
                parsec_fatal("GPU[%d:%s]: stage-in error", dev_idx, gpu_device->super.name);
            if( PARSEC_HOOK_RETURN_ASYNC == rc ) {
                parsec_gpu_hq_push(&dt->withdrawn, progress_task);
            } else if( 0 == parsec_device_memory_release_discarded(gpu_device, &gpu_device->gpu_mem_owned_lru) ) {
                /* Out of memory: evict once the next execution stream runs dry (it reads the
                 * manager's stream state without synchronization, as a hint only) */
                if( (0 == active_w2r_tasks[dev_idx]) &&
                    !parsec_device_stream_has_tasks(gpu_device, gpu_device->exec_stream[2 + rr]) ) {
                    gpu_task = parsec_gpu_create_w2r_task(gpu_device, dt->es);
                    if( NULL != gpu_task ) {
                        active_w2r_tasks[dev_idx]++;
                        parsec_gpu_stream_push_pending(gpu_device, gpu_device->exec_stream[1], gpu_task);
                    }
                }
            }
        } else if( NULL != progress_task ) {
            parsec_gpu_hq_push(&dt->staged, progress_task);
        }

        /* Stage out */
        rc = parsec_device_progress_stream( gpu_device, gpu_device->exec_stream[1],
                                            parsec_device_kernel_pop, NULL, &progress_task, true );
        if( (PARSEC_HOOK_RETURN_ERROR == rc) || (PARSEC_HOOK_RETURN_DISABLE == rc) )
            parsec_fatal("GPU[%d:%s]: stage-out error", dev_idx, gpu_device->super.name);
        if( NULL != progress_task ) {
            fin = NULL;
            iter = progress_task;
            do {
                next = (parsec_gpu_task_t*)parsec_list_item_ring_chop((parsec_list_item_t*)iter);
                PARSEC_LIST_ITEM_SINGLETON(iter);
                if( PARSEC_GPU_TASK_TYPE_D2HTRANSFER == iter->task_type ) {
                    parsec_gpu_complete_w2r_task(gpu_device, iter, dt->es);
                    active_w2r_tasks[dev_idx]--;
                    assert(active_w2r_tasks[dev_idx] >= 0);
                } else {
                    if( PARSEC_GPU_TASK_TYPE_D2D_COMPLETE != iter->task_type )
                        parsec_device_kernel_epilog(gpu_device, iter);
                    parsec_gpu_task_ring_append(&fin, iter);
                }
                iter = next;
            } while( NULL != iter );
            if( NULL != fin )
                parsec_gpu_hq_push(&dt->finished, fin);
        } else if( clear_device_counter-- == 0 ) {
            parsec_device_memory_release_discarded(gpu_device, &gpu_device->gpu_mem_owned_lru);
            parsec_device_memory_release_discarded(gpu_device, &gpu_device->gpu_mem_lru);
            clear_device_counter = PARSEC_DEVICE_CLEAR_EVERY;
        }
    }
    return NULL;
}

/* Start the data thread of @p gpu_device if needed. Called by the manager only. */
static parsec_gpu_dthread_t*
parsec_gpu_dthread_get( parsec_device_gpu_module_t* gpu_device )
{
    int idx = gpu_device->super.device_index;
    parsec_gpu_dthread_t *dt = parsec_gpu_dthreads[idx];

    if( NULL != dt )
        return dt;
    dt = (parsec_gpu_dthread_t*)calloc(1, sizeof(parsec_gpu_dthread_t));
    dt->gpu_device = gpu_device;
    parsec_gpu_hq_init(&dt->staged);   parsec_gpu_hq_init(&dt->finished);
    parsec_gpu_hq_init(&dt->withdrawn); parsec_gpu_hq_init(&dt->resched);
    parsec_gpu_hq_init(&dt->executed); parsec_gpu_hq_init(&dt->cleanout);
    parsec_gpu_hq_init(&dt->m_staged); parsec_gpu_hq_init(&dt->m_finished);
    parsec_gpu_hq_init(&dt->m_withdrawn); parsec_gpu_hq_init(&dt->m_resched);
    parsec_gpu_hq_init(&dt->d_executed); parsec_gpu_hq_init(&dt->d_cleanout);
    parsec_mempool_construct(&dt->w2r_mempool, PARSEC_OBJ_CLASS(parsec_task_t), sizeof(parsec_task_t),
                             offsetof(parsec_task_t, mempool_owner), 1);
    dt->es = (parsec_execution_stream_t*)calloc(1, sizeof(parsec_execution_stream_t));
    dt->es->context_mempool = &dt->w2r_mempool.thread_mempools[0];
    if( 0 != pthread_create(&dt->thread, NULL, parsec_gpu_dthread_main, dt) ) {
        parsec_fatal("GPU[%d:%s]: could not start the data thread", idx, gpu_device->super.name);
    }
    parsec_gpu_dthreads[idx] = dt;
    parsec_inform("GPU[%d:%s]: split device manager, data thread started", idx, gpu_device->super.name);
    return dt;
}

static void
parsec_gpu_dthread_stop( parsec_device_gpu_module_t* gpu_device )
{
    int idx = gpu_device->super.device_index;
    parsec_gpu_dthread_t *dt = parsec_gpu_dthreads[idx];

    if( NULL == dt )
        return;
    dt->stop = 1;
    pthread_join(dt->thread, NULL);
    parsec_gpu_dthreads[idx] = NULL;
    /* the queues are empty: the device is idle */
    free(dt->staged.buf); free(dt->finished.buf); free(dt->withdrawn.buf); free(dt->resched.buf);
    free(dt->executed.buf); free(dt->cleanout.buf);
    free(dt->m_staged.buf); free(dt->m_finished.buf); free(dt->m_withdrawn.buf); free(dt->m_resched.buf);
    free(dt->d_executed.buf); free(dt->d_cleanout.buf);
    parsec_mempool_destruct(&dt->w2r_mempool);
    free(dt->es);
    free(dt);
}

/**
 * Manager loop of the split device manager: progress the execution streams, and
 * release and schedule the tasks handed back by the data thread. Returns when the
 * device mutex drops to 0, as the regular manager does.
 */
static parsec_hook_return_t
parsec_device_kernel_scheduler_split( parsec_device_gpu_module_t *gpu_device,
                                      parsec_execution_stream_t *es,
                                      parsec_gpu_task_t *gpu_task )
{
    parsec_gpu_dthread_t *dt = parsec_gpu_dthread_get(gpu_device);
    const int nexec = gpu_device->num_exec_streams - 2;
    parsec_gpu_task_t *progress_task, *iter, *next;
    parsec_task_t *task_ring, *task;
    int rc, cnt, rr = 0;

    /* the data thread stages the task in */
    if( NULL != gpu_task )
        parsec_lifo_push(&gpu_device->pending, (parsec_list_item_t*)gpu_task);

    while( 1 ) {
        cnt = 0;

        if( parsec_gpu_hq_take(&dt->staged, &dt->m_staged) ) {
            for( int i = 0; i < dt->m_staged.n; i++ ) {
                rr = (rr + 1) % nexec;
                parsec_gpu_stream_push_pending(gpu_device, gpu_device->exec_stream[2 + rr], dt->m_staged.buf[i]);
            }
            dt->m_staged.n = 0;
        }

        for( int i = 0; i < nexec; i++ ) {
            parsec_gpu_exec_stream_t *stream = gpu_device->exec_stream[2 + i];
            rc = parsec_device_progress_stream( gpu_device, stream, parsec_device_kernel_exec,
                                                NULL, &progress_task, false );
            if( rc < 0 ) {
                if( (PARSEC_HOOK_RETURN_DISABLE == rc) || (PARSEC_HOOK_RETURN_ERROR == rc) ) {
                    parsec_warning("GPU[%d:%s]: Critical issue related to the GPU discovered. Giving up",
                                   gpu_device->super.device_index, gpu_device->super.name);
                    return PARSEC_HOOK_RETURN_DISABLE;
                }
                if( PARSEC_HOOK_RETURN_ASYNC == rc ) {
                    cnt += parsec_device_release_gpu_tasks(gpu_device, progress_task);
                } else if( NULL != progress_task ) {
                    assert(PARSEC_HOOK_RETURN_NEXT == rc);
                    parsec_gpu_hq_push(&dt->cleanout, progress_task);
                }
                continue;
            }
            if( NULL != progress_task )
                parsec_gpu_hq_push(&dt->executed, progress_task);
        }

        if( parsec_gpu_hq_take(&dt->resched, &dt->m_resched) ) {
            for( int i = 0; i < dt->m_resched.n; i++ ) {
                task = dt->m_resched.buf[i]->ec;
                /* release the GPU task before its parent task, see parsec_device_release_gpu_tasks() */
                cnt += parsec_device_release_gpu_tasks(gpu_device, dt->m_resched.buf[i]);
                __parsec_reschedule(es, task);
            }
            dt->m_resched.n = 0;
        }
        if( parsec_gpu_hq_take(&dt->withdrawn, &dt->m_withdrawn) ) {
            for( int i = 0; i < dt->m_withdrawn.n; i++ )
                cnt += parsec_device_release_gpu_tasks(gpu_device, dt->m_withdrawn.buf[i]);
            dt->m_withdrawn.n = 0;
        }
        if( parsec_gpu_hq_take(&dt->finished, &dt->m_finished) ) {
            task_ring = NULL;
            for( int i = 0; i < dt->m_finished.n; i++ ) {
                iter = dt->m_finished.buf[i];
                do {
                    next = (parsec_gpu_task_t*)parsec_list_item_ring_chop((parsec_list_item_t*)iter);
                    PARSEC_LIST_ITEM_SINGLETON(iter);
                    task = iter->ec;
                    bool d2d_complete = (PARSEC_GPU_TASK_TYPE_D2D_COMPLETE == iter->task_type);
                    if( !d2d_complete ) {
                        parsec_device_set_completed_status(gpu_device, iter, task);
                    }
                    cnt += parsec_device_release_gpu_tasks(gpu_device, iter);
                    if( d2d_complete ) {
                        free(task);
                    } else {
                        PARSEC_LIST_ITEM_SINGLETON(task);
                        if( NULL == task_ring )
                            task_ring = task;
                        else
                            parsec_list_item_ring_push(&task_ring->super, (parsec_list_item_t*)task);
                    }
                    iter = next;
                } while( NULL != iter );
            }
            dt->m_finished.n = 0;
            if( NULL != task_ring )
                __parsec_schedule(es, task_ring, 1);
        }

        if( cnt > 0 ) {
            rc = parsec_atomic_fetch_sub_int32(&gpu_device->mutex, cnt) - cnt;
            if( 0 == rc ) {
                PARSEC_DEBUG_VERBOSE(5, parsec_gpu_output_stream, "GPU[%d:%s]: Leaving GPU management",
                                     gpu_device->super.device_index, gpu_device->super.name);
                return PARSEC_HOOK_RETURN_ASYNC;
            }
        }
    }
}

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
                                void *_gpu_task )
{
    parsec_device_gpu_module_t* gpu_device = (parsec_device_gpu_module_t *)module;
    int rc, exec_stream = 0;
    parsec_gpu_task_t *progress_task = NULL;
    parsec_gpu_task_t *gpu_task = (parsec_gpu_task_t*)_gpu_task;
    parsec_task_t *task_ring = NULL;
    parsec_gpu_task_t *iter = NULL;
    int clear_device_counter = PARSEC_DEVICE_CLEAR_EVERY;
    int cnt = 0;
#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
#endif
    int pop_null = 0;

#if defined(PARSEC_PROF_TRACE)
    PARSEC_PROFILING_TRACE_FLAGS( es->es_profile,
                                  PARSEC_PROF_FUNC_KEY_END(gpu_task->ec->taskpool,
                                                           gpu_task->ec->task_class->task_class_id),
                                  gpu_task->ec->task_class->key_functions->key_hash(gpu_task->ec->task_class->make_key(gpu_task->ec->taskpool, gpu_task->ec->locals), NULL),
                                  gpu_task->ec->taskpool->taskpool_id, NULL,
                                  PARSEC_PROFILING_EVENT_RESCHEDULED );
#endif /* defined(PARSEC_PROF_TRACE) */

    if (gpu_task != NULL && gpu_task->priority < 0) {
        gpu_task->priority = (gpu_task->ec != NULL) ? gpu_task->ec->priority : 0;
    }

    /* Check the GPU status -- three kinds of values for rc:
     *   - rc < 0: somebody is doing a short atomic operation while there is no manager,
     *             so wait.
     *   - rc == 0: there is no manager, and at the exit of the while, this thread
     *             made rc go from 0 to 1, so it is the new manager of the GPU and
     *             needs to deal with gpu_task
     *   - rc > 0: there is a manager, and at the exit of the while, this thread has
     *             committed new work that the manager will need to do, but the work is
     *             not in the queue yet.
     */
    while(1) {
        rc = gpu_device->mutex;
        struct timespec delay;
        if( rc >= 0 ) {
            if( parsec_atomic_cas_int32( &gpu_device->mutex, rc, rc+1 ) ) {
                break;
            }
        } else {
            delay.tv_nsec = 100;
            delay.tv_sec = 0;
            nanosleep(&delay, NULL);
        }
    }
    if( 0 < rc ) {
        parsec_lifo_push( &(gpu_device->pending), (parsec_list_item_t*)gpu_task );
        return PARSEC_HOOK_RETURN_ASYNC;
    }
    PARSEC_DEBUG_VERBOSE(5, parsec_gpu_output_stream, "GPU[%d:%s]: Entering GPU management",
                         gpu_device->super.device_index, gpu_device->super.name);

#if defined(PARSEC_PROF_TRACE)
    if( gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_OWN )
        PARSEC_PROFILING_TRACE( es->es_profile, parsec_gpu_own_GPU_key_start,
                                (unsigned long)es, PROFILE_OBJECT_ID_NULL, NULL );
#endif  /* defined(PARSEC_PROF_TRACE) */

    rc = gpu_device->set_device(gpu_device);
    if(PARSEC_SUCCESS != rc)
        return PARSEC_HOOK_RETURN_DISABLE;

    if( parsec_gpu_data_thread_enabled() )
        return parsec_device_kernel_scheduler_split(gpu_device, es, gpu_task);

 check_in_deps:

    /**
     * Drain the gpu_mem_inbox to reclaim lru elements.
     */
    if (!parsec_lifo_is_empty(&gpu_device->gpu_mem_inbox)) {
        parsec_gpu_data_copy_t *gpu_copy;
        while( NULL != (gpu_copy = (parsec_gpu_data_copy_t*)parsec_lifo_pop(&gpu_device->gpu_mem_inbox)) ) {
            PARSEC_LIST_ITEM_SINGLETON(gpu_copy);
            /* dirty copies (e.g., OWNED copies used as the source of a D2D transfer) must be
             * written back before they are evicted, so they go to the owned LRU */
            bool owned = (NULL != gpu_copy->original &&
                          PARSEC_DATA_COHERENCY_SHARED != gpu_copy->coherency_state);
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:\tPutting inbox copy %p [ref_count %d] attached to %p into the %s LRU",
                                 gpu_device->super.device_index, gpu_device->super.name,
                                 gpu_copy, gpu_copy->super.super.obj_reference_count,
                                 gpu_copy->original, owned ? "owned" : "read-only");
            parsec_list_nolock_push_back(owned ? &gpu_device->gpu_mem_owned_lru : &gpu_device->gpu_mem_lru,
                                         (parsec_list_item_t*)gpu_copy);
        }
    }

    if( NULL != gpu_task ) {
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\tUpload data (if any) for %s",
                             gpu_device->super.device_index, gpu_device->super.name,
                             parsec_device_describe_gpu_task(tmp, MAX_TASK_STRLEN, gpu_task));
    }
    rc = parsec_device_progress_stream( gpu_device,
                                        gpu_device->exec_stream[0],
                                        parsec_device_kernel_push,
                                        gpu_task, &progress_task, true );
    if( rc < 0 ) {  /* In case of error progress_task is the task that raised it */
        if( PARSEC_HOOK_RETURN_ERROR == rc )
            goto disable_gpu;
        /* We are in the early stages, and if there no room on the GPU for a task we need to
         * delay all retries for the same task for a little while. Meanwhile, put the task back
         * trigger a device flush, and keep executing tasks that have their data on the device.
         */
        if( PARSEC_HOOK_RETURN_ASYNC == rc ) {
            gpu_task = progress_task;
            progress_task = NULL;
            goto remove_gpu_task;
        }
        assert(NULL == progress_task);

        /* try to release all discarded copies and try again if succesful */
        if (0 < parsec_device_memory_release_discarded(gpu_device, &gpu_device->gpu_mem_owned_lru)) {
            gpu_task = NULL;
            goto check_in_deps;
        }

        /* If we can extract data go for it, otherwise try to drain the pending tasks.
         * Executing tasks release memory once they complete, so delay the eviction
         * while the next execution stream still has work, and start pushing data out
         * as soon as it runs dry. */
        if ((active_w2r_tasks[gpu_device->super.device_index] == 0) &&
            !parsec_device_stream_has_tasks(gpu_device, gpu_device->exec_stream[2 + (exec_stream + 1) % (gpu_device->num_exec_streams - 2)])) {
            gpu_task = parsec_gpu_create_w2r_task(gpu_device, es);
            if( NULL != gpu_task ) {
                active_w2r_tasks[gpu_device->super.device_index]++;
                goto get_data_out_of_device;
            }
        }
    }
    gpu_task = progress_task;

    /* Stage-in completed for this task: it is ready to be executed */
    exec_stream = (exec_stream + 1) % (gpu_device->num_exec_streams - 2);  /* Choose an exec_stream */
    if( NULL != gpu_task ) {
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,  "GPU[%d:%s]:\tExecute %s", gpu_device->super.device_index, gpu_device->super.name,
                             parsec_task_snprintf(tmp, MAX_TASK_STRLEN, gpu_task->ec));
    }
    rc = parsec_device_progress_stream( gpu_device,
                                        gpu_device->exec_stream[2+exec_stream],
                                        parsec_device_kernel_exec,
                                        gpu_task, &progress_task, false );
    if( rc < 0 ) {
        if( (PARSEC_HOOK_RETURN_DISABLE == rc) || (PARSEC_HOOK_RETURN_ERROR == rc) )
            goto disable_gpu;
        if( PARSEC_HOOK_RETURN_ASYNC != rc ) {
            /* Reschedule the task. As the chore_id has been modified,
               another incarnation of the task will be executed. */
            if( NULL != progress_task ) {
                assert(PARSEC_HOOK_RETURN_NEXT == rc);
                parsec_task_t *task = progress_task->ec;
                parsec_device_kernel_cleanout(gpu_device, progress_task);
                /* release the GPU task before its parent task, see parsec_device_release_gpu_tasks() */
                cnt = parsec_device_release_gpu_tasks(gpu_device, progress_task);
                progress_task = NULL;
                __parsec_reschedule(es, task);
                goto release_gpu_ownership;
            }
            gpu_task = NULL;
            goto fetch_task_from_shared_queue;
        }
        gpu_task = progress_task;
        progress_task = NULL;
        goto remove_gpu_task;
    }
    gpu_task = progress_task;

 get_data_out_of_device:
    if( NULL != gpu_task ) {  /* This task has completed its execution */
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,  "GPU[%d:%s]:\tRetrieve data (if any) for %s", gpu_device->super.device_index, gpu_device->super.name,
                            parsec_task_snprintf(tmp, MAX_TASK_STRLEN, gpu_task->ec));
    } else if (clear_device_counter-- == 0) {
        /* every so often if we are idle release discarded data to clean up the host-side copies */
        parsec_device_memory_release_discarded(gpu_device, &gpu_device->gpu_mem_owned_lru);
        parsec_device_memory_release_discarded(gpu_device, &gpu_device->gpu_mem_lru);
        clear_device_counter = PARSEC_DEVICE_CLEAR_EVERY;
    }
    /* Task is ready to move the data back to main memory */
    rc = parsec_device_progress_stream( gpu_device,
                                        gpu_device->exec_stream[1],
                                        parsec_device_kernel_pop,
                                        gpu_task, &progress_task, true );
    if( rc < 0 ) {
        if( (PARSEC_HOOK_RETURN_ERROR == rc) || (PARSEC_HOOK_RETURN_DISABLE == rc) )
            goto disable_gpu;
    }
    if( NULL != progress_task ) {
        /* We have a successfully completed task. However, it is not gpu_task, as
         * it was just submitted into the data retrieval system. Instead, the task
         * ready to move into the next level is the progress_task.
         */
        gpu_task = progress_task;
        progress_task = NULL;
        goto complete_task;
    }
    gpu_task = progress_task;

 fetch_task_from_shared_queue:
    assert( NULL == gpu_task );
    {
        parsec_list_item_t *chain = parsec_lifo_detach_chain(&gpu_device->pending);
        if (NULL != chain) {
            chain = parsec_gpu_pending_chain_reverse(chain);
            parsec_heap_push_chain(&gpu_device->pending_heap, chain);
        }
    }
    gpu_task = (parsec_gpu_task_t*)parsec_heap_pop(&gpu_device->pending_heap);
    if( NULL != gpu_task ) {
        pop_null = 0;
        /* parsec_heap_pop() singletonizes the returned item before returning it. */
        gpu_task->last_data_check_epoch = gpu_device->data_avail_epoch - 1;  /* force at least one tour */
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,  "GPU[%d:%s]:\tGet from shared queue %s", gpu_device->super.device_index, gpu_device->super.name,
                             parsec_device_describe_gpu_task(tmp, MAX_TASK_STRLEN, gpu_task));
        if( PARSEC_GPU_TASK_TYPE_D2D_COMPLETE == gpu_task->task_type ) {
            goto get_data_out_of_device;
        }
        int chain_len = 1;
        bool can_batch = parsec_gpu_task_selected_chore_allows_batch(gpu_task->ec, (parsec_device_module_t*)gpu_device);
        while (can_batch && chain_len < PARSEC_DEVICE_MAX_BATCH_SIZE) {
            parsec_gpu_task_t *candidate = (parsec_gpu_task_t*)parsec_heap_peek(&gpu_device->pending_heap);
            if (NULL == candidate) {
                break;
            }
            if (!parsec_gpu_task_same_batch(gpu_task, candidate) ||
                !parsec_gpu_task_selected_chore_allows_batch(candidate->ec, (parsec_device_module_t*)gpu_device)) {
                break;
            }
            // remove the item from the heap
            parsec_heap_pop(&gpu_device->pending_heap);
            parsec_list_item_ring_push((parsec_list_item_t*)gpu_task, (parsec_list_item_t*)candidate);
            chain_len++;
        }
    } else {
        pop_null++;
        if( pop_null % 1024 == 1023 ) {
            PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,  "GPU[%d:%s]:\tStill waiting for %d tasks to execute, but poped NULL the last %d times I tried to pop something...",
                                 gpu_device->super.device_index, gpu_device->super.name, gpu_device->mutex, pop_null);
        }
    }
    goto check_in_deps;

 complete_task:
    assert( NULL != gpu_task );
    task_ring = NULL;
    cnt = 0;
    iter = gpu_task;
    do {
        /* Take the first item off the ring and process it */
        parsec_gpu_task_t *next = (parsec_gpu_task_t*)parsec_list_item_ring_chop((parsec_list_item_t*)iter);
        parsec_task_t *task = iter->ec;
        PARSEC_LIST_ITEM_SINGLETON(iter);

        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,  "GPU[%d:%s]:\tComplete %s",
                             gpu_device->super.device_index, gpu_device->super.name,
                             parsec_task_snprintf(tmp, MAX_TASK_STRLEN, task));
        if (iter->task_type == PARSEC_GPU_TASK_TYPE_D2HTRANSFER) {
            parsec_gpu_complete_w2r_task(gpu_device, iter, es);
            active_w2r_tasks[gpu_device->super.device_index]--;
            assert(active_w2r_tasks[gpu_device->super.device_index] >= 0);
            /* d2h transfers are not accounted for in the device mutex */
        } else {
            bool d2d_complete = (iter->task_type == PARSEC_GPU_TASK_TYPE_D2D_COMPLETE);
            if (!d2d_complete) {
                parsec_device_kernel_epilog( gpu_device, iter );
                parsec_device_set_completed_status(gpu_device, iter, task);
            }
            /* release the GPU task before its parent task, see parsec_device_release_gpu_tasks() */
            cnt += parsec_device_release_gpu_tasks(gpu_device, iter);
            if (d2d_complete) {
                free( task );
            } else {
                PARSEC_LIST_ITEM_SINGLETON(task);
                if (NULL == task_ring) {
                    task_ring = task;
                } else {
                    parsec_list_item_ring_push(&task_ring->super, (parsec_list_item_t*)task);
                }
            }
        }
        iter = next;
    } while (iter != NULL);

    if (task_ring != NULL) {
        __parsec_schedule(es, task_ring, 1);
    }
    iter = NULL;
    task_ring = NULL;
    gpu_task = NULL;
    if (0 == cnt) {
        goto fetch_task_from_shared_queue;
    }
    goto release_gpu_ownership;

 remove_gpu_task:
    if (gpu_task == NULL) {
        goto fetch_task_from_shared_queue;
    }
    cnt = parsec_device_release_gpu_tasks(gpu_device, gpu_task);
    gpu_task = NULL;

 release_gpu_ownership:
    rc = parsec_atomic_fetch_sub_int32( &(gpu_device->mutex), cnt ) - cnt;

    if( 0 == rc ) {  /* I was the last one */
#if defined(PARSEC_PROF_TRACE)
        if( gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_OWN )
            PARSEC_PROFILING_TRACE( es->es_profile, parsec_gpu_own_GPU_key_end,
                                    (unsigned long)es, PROFILE_OBJECT_ID_NULL, NULL );
#endif  /* defined(PARSEC_PROF_TRACE) */
        PARSEC_DEBUG_VERBOSE(5, parsec_gpu_output_stream, "GPU[%d:%s]: Leaving GPU management",
                             gpu_device->super.device_index, gpu_device->super.name);
        /* inform the upper layer not to use the task argument, it has been long gone */
        return PARSEC_HOOK_RETURN_ASYNC;
    }
    gpu_task = progress_task;
    goto fetch_task_from_shared_queue;

 disable_gpu:
    /* Something wrong happened. Push all the pending tasks back on the
     * cores, and disable the gpu.
     */
    parsec_warning("GPU[%d:%s]: Critical issue related to the GPU discovered. Giving up",
                   gpu_device->super.device_index, gpu_device->super.name);
    return PARSEC_HOOK_RETURN_DISABLE;
}
