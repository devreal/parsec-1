/*
 * Copyright (c) 2009-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#include <mpi.h>
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <pthread.h>
#include "parsec/parsec_mpi_funnelled.h"
#include "parsec/remote_dep.h"
#include "parsec/class/parsec_hash_table.h"
#include "parsec/class/dequeue.h"
#include "parsec/class/list.h"
#include "parsec/execution_stream.h"
#include "parsec/utils/debug.h"
#include "parsec/utils/mca_param.h"

#ifdef ENABLE_DEBUG
#define DEBUG(...) do { printf(__VA_ARGS__); fflush(stdout); } while(0)
#else
#define DEBUG(...) do { } while(0)
#endif

static int
mpi_no_thread_push_posted_req(parsec_comm_engine_t *ce);

// TODO put all the active ones(for debug) in a table and create a mempool
parsec_mempool_t *mpi_funnelled_mem_reg_handle_mempool = NULL;

/* Memory handles, opaque to upper layers */
typedef struct mpi_funnelled_mem_reg_handle_s {
    parsec_list_item_t        super;
    parsec_thread_mempool_t *mempool_owner;
    void *self;
    void *mem;
    parsec_datatype_t datatype;
    int count;
} mpi_funnelled_mem_reg_handle_t;

PARSEC_DECLSPEC PARSEC_OBJ_CLASS_DECLARATION(mpi_funnelled_mem_reg_handle_t);

/* To create object of class mpi_funnelled_mem_reg_handle_t that inherits
 * parsec_list_item_t class
 */
PARSEC_OBJ_CLASS_INSTANCE(mpi_funnelled_mem_reg_handle_t, parsec_list_item_t,
                   NULL, NULL);

/* Pointers are converted to long to be used as keys to fetch data in the get
 * rdv protocol. Make sure we can carry pointers correctly.
 */
#ifdef PARSEC_HAVE_LIMITS_H
#include <limits.h>
#endif
#if ULONG_MAX < UINTPTR_MAX
#error "unsigned long is not large enough to hold a pointer!"
#endif

/* note: tags are necessary to order communication between pairs. They are used to
 * correctly handle data transfers, as each data provider will provide a tag which
 * combined with the source ensure message matching consistency. As MPI requires the
 * max tag to be positive, initializing it to a negative value allows us to check
 * if the layer has been initialized or not.
 */
static int MAX_MPI_TAG = -1, mca_tag_ub = -1;
static volatile int __VAL_NEXT_TAG = 0;
#if INT_MAX == INT32_MAX
#define next_tag_cas(t, o, n) parsec_atomic_cas_int32(t, o, n)
#elif INT_MAX == INT64_MAX
#define next_tag_cas(t, o, n) parsec_atomic_cas_int64(t, o, n)
#else
#error "next_tag_cas written to support sizeof(int) of 4 or 8"
#endif
static inline int next_tag(int k) {
    int __tag, __tag_o, __next_tag;
reread:
    __tag = __tag_o = __VAL_NEXT_TAG;
    if( __tag > (MAX_MPI_TAG-k) ) {
        PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "rank %d tag rollover: min %d < %d (+%d) < max %d", parsec_debug_rank,
                0, __tag, k, MAX_MPI_TAG);
        __tag = 0;
    }
    __next_tag = __tag+k;

    if( parsec_comm_es.virtual_process->parsec_context->flags & PARSEC_CONTEXT_FLAG_COMM_MT ) {
        if(!next_tag_cas(&__VAL_NEXT_TAG, __tag_o, __next_tag)) {
            goto reread;
        }
    }
    else {
        __VAL_NEXT_TAG = __next_tag;
    }
    return __tag;
}

static int parsec_mpi_isend_start_key, parsec_mpi_isend_end_key;
static int parsec_mpi_irecv_start_key, parsec_mpi_irecv_end_key;
static int parsec_mpi_cb_start_key, parsec_mpi_cb_end_key;
static int parsec_mpi_start_start_key, parsec_mpi_start_end_key;

#ifdef PARSEC_PROF_TRACE
typedef struct mpi_send_recv_info_t {
    int32_t tag;
    int32_t size;
    int32_t remote;
} mpi_send_recv_info_t;
#define TRACE(key) parsec_profiling_ts_trace_flags_info_fn(key, 0, PROFILE_OBJECT_ID_NULL, NULL, NULL, 0);
#define TRACE_SENDRECV_INFO(key, tag, size, remote)                                             \
do {                                                                                            \
    mpi_send_recv_info_t info = {(tag), (size), (remote)};                                            \
    parsec_profiling_ts_trace_flags_info_fn(key, 0, PROFILE_OBJECT_ID_NULL, memcpy, &info, 0);  \
} while (0)
#else
#define TRACE(key) do { (void)key; } while(0)
#define TRACE_SENDRECV_INFO(key, tag, size, remote) do { (void)key; (void)tag; (void)size; (void)remote; } while(0)
#endif // PARSEC_PROF_TRACE

/* Count and protect the internal building of the arrays of AM */
static int parsec_ce_am_design_version = 0;
static int parsec_ce_am_build_version = 0;
static parsec_atomic_lock_t parsec_ce_am_build_lock = PARSEC_ATOMIC_UNLOCKED;
static int mpi_funnelled_tag_unregister_unsafe_internal(parsec_ce_tag_t tag);

/* Range of index allowed for each type of request.
 * For registered tags, each will get EACH_STATIC_REQ_RANGE spots in the array of requests.
 * For dynamic tags, there will be a total of MAX_DYNAMIC_REQ_RANGE
 * spots in the request array.
 */
/* The dynamic requests in flight at a time: receives (GETs into this process) and sends
 * (payloads out of it, PUTs and replies to GETs) each have a cap; active messages fill the
 * slots left. Set with runtime_comm_mpi_max_recv_req / runtime_comm_mpi_max_send_req. */
static int mpi_funnelled_max_recv_req = 15;
static int mpi_funnelled_max_send_req = 15;
#define MAX_DYNAMIC_REQ_RANGE (mpi_funnelled_max_recv_req + mpi_funnelled_max_send_req)
#define MAX_NUM_RECV_REQ_IN_ARRAY mpi_funnelled_max_recv_req
#define EACH_STATIC_REQ_RANGE 512 /* for each registered tag */
#define MAX_NUM_SEND_REQ_IN_ARRAY mpi_funnelled_max_send_req

typedef enum parsec_ce_tag_status_e {
    PARSEC_CE_TAG_STATUS_INACTIVE = 1,
    PARSEC_CE_TAG_STATUS_ENABLE,
    PARSEC_CE_TAG_STATUS_ACTIVE,
    PARSEC_CE_TAG_STATUS_DISABLE
} parsec_ce_tag_status_t;

typedef struct mpi_funnelled_tag_s {
    parsec_ce_tag_t tag; /* tag user wants to register */
    int16_t start_idx; /* Records the starting index for every TAG
                        * to unregister from the array_of_[requests/indices/statuses]
                        */
    parsec_ce_tag_status_t status;  /* The current status of this tag (inactive/active, enable/disable) */
    size_t  msg_length; /* Maximum length allowed to send for this TAG */
    parsec_ce_am_callback_t callback;  /* callback to call upon reception of the
                                          associated AM */
    void*  cb_data;  /* upper-level data to pass back to the callback */
    char*  am_backend_memory; /* Buffer where we will receive msg for each TAG. This area is
                               * allocated to host the number of AM messages for this tag times
                               * the msg_length. It is better if the msg_length is a multiple of the
                               * cache lines size.
                               */
} mpi_funnelled_tag_t;

static struct mpi_funnelled_tag_s parsec_mpi_funnelled_array_of_registered_tags[PARSEC_MAX_REGISTERED_TAGS];

typedef enum mpi_funnelled_callback_type_e {
    MPI_FUNNELLED_TYPE_AM       = 0, /* indicating active message */
    MPI_FUNNELLED_TYPE_SENDAM   = 1, /* indicating sent active message */
    MPI_FUNNELLED_TYPE_ONESIDED = 2,  /* indicating one sided */
    MPI_FUNNELLED_TYPE_ONESIDED_MIMIC_AM = 3  /* indicating one sided with am callback type */
} mpi_funnelled_callback_type_t;

static parsec_list_t worklist;
static int num_workers = 0;
static volatile int worker_active = 1;
static pthread_t *worker_threads = NULL;

/* fwd decl */
typedef struct mpi_funnelled_dynamic_req_s mpi_funnelled_dynamic_req_t;

/* Structure to hold information about callbacks,
 * since we have multiple type of callbacks (active message and one-sided,
 * we store a type to know which to call.
 */
typedef struct mpi_funnelled_callback_s {
    void *cb_data; /* callback data */
    mpi_funnelled_tag_t *tag_reg;
    mpi_funnelled_dynamic_req_t *dynamic_req;
    mpi_funnelled_callback_type_t type;
    bool is_dynamic_recv;
    bool is_dynamic_send;
    bool free_cb_data;

    union {
        /* MPI_FUNNELLED_TYPE_AM */
        struct {
            parsec_ce_am_callback_t fct;
            int idx;   /* index in the array_of_callback */
            int reqid; /* request id of a particular tag */
        } am;
        struct {
            parsec_ce_am_callback_t fct;
            void *msg;
        } onesided_mimic_am;
        struct {
            int remote;
            int tag;
            int size;
        } sendam;
    } cb_type;
    struct {
        parsec_ce_onesided_callback_t fct;
        parsec_ce_mem_reg_handle_t lreg; /* local memory handle */
        ptrdiff_t ldispl; /* displacement for local memory handle */
        parsec_ce_mem_reg_handle_t rreg; /* remote memory handle */
        ptrdiff_t rdispl; /* displacement for remote memory handle */
        size_t size; /* size of data */
        int remote; /* remote process id */
        int tag;
    } onesided;
} mpi_funnelled_callback_t;

/* The internal communicators used by the CE to host its requests and
 * other operations. Some are copies of the context->comm_ctx (which is
 * a duplicate of whatever the user provided upon initialization). We
 * use two communicators one for handling the AM and the other dedicated
 * to moving data around.
 */
static MPI_Comm parsec_ce_mpi_am_comm[PARSEC_MAX_REGISTERED_TAGS] = {MPI_COMM_NULL};  /* Active message communicator */
static MPI_Comm parsec_ce_mpi_comm = MPI_COMM_NULL;     /* Data moving communicator */
/* The internal communicator for all intra-node communications */
static MPI_Comm parsec_ce_mpi_self_comm = MPI_COMM_NULL;

static mpi_funnelled_callback_t **array_of_callbacks;
static mpi_funnelled_callback_t *array_of_callback_objects = NULL; // empty until register a tag
static MPI_Request              *array_of_requests;
static pthread_mutex_t           array_of_requests_mtx;
static int                      *array_of_indices;
static MPI_Status               *array_of_statuses;

/** The expected size of the next version of the arrays of requests */
static int size_of_total_reqs = 0;
/** The current size of the arrays of requests. */
static int current_size_of_total_reqs = 0;
static int mpi_funnelled_last_active_req = 0;
static _Atomic int mpi_funnelled_num_recv_req_in_arr = 0;
static _Atomic int mpi_funnelled_num_send_req_in_arr = 0;
/** The first position of the dynamic requests in the arrays (the static AM requests come first) */
static int mpi_funnelled_first_dynamic_req = 0;
/* the steps of a GET, on the process that issues it and on its source (for hang reports) */
static _Atomic unsigned long mpi_funnelled_gets_queued = 0, mpi_funnelled_gets_posted = 0, mpi_funnelled_gets_done = 0;
static _Atomic unsigned long mpi_funnelled_replies_queued = 0, mpi_funnelled_replies_posted = 0, mpi_funnelled_replies_done = 0;

#if defined(PARSEC_HAVE_MPI_OVERTAKE)
static int parsec_param_enable_mpi_overtake = 1;
#else
static int parsec_param_enable_mpi_overtake = 0;  /* Default to 0 if not supported to avoid complaints about the MCA */
#endif

/* List to hold pending requests */
static parsec_list_t mpi_funnelled_dynamic_sendreq_fifo; /* ordered non threaded fifo */
static parsec_list_t mpi_funnelled_dynamic_sendamreq_fifo; /* ordered non threaded fifo */
static parsec_list_t mpi_funnelled_dynamic_recvreq_fifo; /* ordered non threaded fifo */
static parsec_mempool_t *mpi_funnelled_dynamic_req_mempool = NULL;

/* This structure is used to save all the information necessary to
 * invoke a callback after a MPI_Request is satisfied
 */
typedef struct mpi_funnelled_dynamic_req_s {
    parsec_list_item_t super;
    parsec_thread_mempool_t *mempool_owner;
    MPI_Request request;
    mpi_funnelled_callback_t cb;
    int post_isend;
    /* a GET whose receive is posted (and whose handshake, post_am, is sent) only once
     * the request gets a slot in the array of active requests */
    int post_irecv;
    struct mpi_funnelled_dynamic_req_s *post_am;
    /* fields used for thread-shifting */
    int tag;
    int length;
    int source;
    parsec_comm_engine_t *ce;
} mpi_funnelled_dynamic_req_t;

PARSEC_DECLSPEC PARSEC_OBJ_CLASS_DECLARATION(mpi_funnelled_dynamic_req_t);

/* To create object of class mpi_funnelled_dynamic_req_t that inherits
 * parsec_list_item_t class
 */
PARSEC_OBJ_CLASS_INSTANCE(mpi_funnelled_dynamic_req_t, parsec_list_item_t,
                   NULL, NULL);

/* We allocate a larger size of each dynamic req and use the extra space to store message
 * contents when thread-shifting */
#define MAKE_ALIGNED(x) (((x + 7) & ~(size_t)(7)))
#define DYNAMIC_REQ_SIZE ((size_t)512)
#define DYNAMIC_REQ_PAYLOAD_OFFSET (MAKE_ALIGNED(sizeof(mpi_funnelled_dynamic_req_t)))
#define DYNAMIC_REQ_PAYLOAD_SIZE ((int)(DYNAMIC_REQ_SIZE - DYNAMIC_REQ_PAYLOAD_OFFSET))

static bool static_assert_dynamic_req[DYNAMIC_REQ_PAYLOAD_SIZE] __attribute__((unused)); // check that it's positive

static mpi_funnelled_dynamic_req_t *
mpi_no_thread_prepare_active_message(parsec_comm_engine_t *ce,
                                     parsec_ce_tag_t tag,
                                     int remote,
                                     void *header, size_t header_size,
                                     void *payload, size_t payload_size);

/* The communicators of the engine inherit the error handler of the one they are duplicated
 * from, which may return errors (MADNESS sets MPI_ERRORS_RETURN): a failed call then leaves a
 * null request behind that never completes, and the transfer hangs silently. Report and abort. */
static void mpi_funnelled_check(int rc, const char *what, const void *buf, long count, int peer, int tag)
{
    if (MPI_SUCCESS == rc) return;
    char err[MPI_MAX_ERROR_STRING];
    int len = 0, rank = -1;
    if (MPI_SUCCESS != MPI_Error_string(rc, err, &len)) snprintf(err, sizeof(err), "error %d", rc);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    fprintf(stderr, "PaRSEC comm engine: rank %d: %s failed: %s (buffer %p, count %ld, peer %d, tag %d)\n",
            rank, what, err, buf, count, peer, tag);
    fflush(stderr);
    abort();
}

static int
mpi_no_thread_send_active_message_impl(parsec_comm_engine_t *ce,
                                  parsec_ce_tag_t tag,
                                  int remote,
                                  void *header, size_t header_size,
                                  void *payload, size_t payload_size);


/* Common function to serve callbacks of completed request */
static int
mpi_no_thread_serve_cb(parsec_comm_engine_t *ce, mpi_funnelled_callback_t *cb,
                       int mpi_tag, int mpi_source, int length, void *buf, bool restart_am);

/* Data we pass internally inside GET and PUT for handshake and other
 * synchronizations.
 */
typedef struct get_am_data_s {
    int tag;
    parsec_ce_mem_reg_handle_t lreg;
    parsec_ce_mem_reg_handle_t rreg;
    uintptr_t cb_fn;
    uintptr_t deps;
} get_am_data_t;

typedef struct mpi_funnelled_handshake_info_s {
    int tag;
    parsec_ce_mem_reg_handle_t source_memory_handle;
    parsec_ce_mem_reg_handle_t remote_memory_handle;
    uintptr_t cb_fn;

} mpi_funnelled_handshake_info_t;


#define CHECK_COUNT 16

// enable to allocate dynamic requests using malloc instead of a mempool
//#define PARSEC_DYNAMIC_REQ_MALLOC 1

static inline mpi_funnelled_dynamic_req_t *
allocate_dynamic_req() {
    mpi_funnelled_dynamic_req_t *req;
#ifdef PARSEC_DYNAMIC_REQ_MALLOC
    req = (mpi_funnelled_dynamic_req_t *)malloc(DYNAMIC_REQ_SIZE);
#else
    req = (mpi_funnelled_dynamic_req_t *)parsec_thread_mempool_allocate(mpi_funnelled_dynamic_req_mempool->thread_mempools);
#endif
    assert(req != NULL);
    req->post_irecv = 0;
    req->post_am = NULL;
    return req;
}

static inline void release_dynamic_req(mpi_funnelled_dynamic_req_t* req) {
    assert(req != NULL);
#ifdef PARSEC_DYNAMIC_REQ_MALLOC
    free(req);
#else
    parsec_thread_mempool_free(mpi_funnelled_dynamic_req_mempool->thread_mempools, req);
#endif
}

static void* worker_main(void* arg) {
    int worker_id = *(int*)arg;
    free(arg);

    /* needs to be set */
    parsec_set_my_execution_stream(&parsec_comm_es);

#ifdef PARSEC_PROF_TRACE
    /* set up profiling */
    parsec_profiling_stream_t *es_profile = NULL;
    char *name;
    asprintf(&name, "Comm thread %d", worker_id);
    es_profile = parsec_profiling_stream_init( 2*1024*1024, name);
    parsec_profiling_set_default_thread(es_profile);
    //assert(es_profile != NULL);
    free(name);
#endif // PARSEC_PROF_TRACE

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    while (worker_active) {
        /* pop an item and execute it */
        int check_count = 0;
        mpi_funnelled_dynamic_req_t *items[CHECK_COUNT];
        if (!parsec_list_nolock_is_empty(&worklist)) {

            mpi_funnelled_dynamic_req_t *item;
            parsec_list_lock(&worklist);
            while (check_count < CHECK_COUNT &&
                   NULL != (item = (mpi_funnelled_dynamic_req_t *)parsec_list_nolock_pop_front(&worklist))) {
                PARSEC_LIST_ITEM_SINGLETON(item);
                items[check_count] = item;
                check_count++;
            }
            parsec_list_unlock(&worklist);
            /* process the items we popped */
            for (int i = 0; i < check_count; ++i) {
                mpi_funnelled_dynamic_req_t *item = items[i];
                items[i] = NULL;
                mpi_funnelled_callback_t *cb = &item->cb;
                /* we don't restart the request here, it was done after the test */
                mpi_no_thread_serve_cb(item->ce, cb, item->tag, item->source, item->length,
                                       MPI_FUNNELLED_TYPE_AM == cb->type ? (cb->cb_data) : NULL,
                                       false);
                if (cb->free_cb_data) {
                    free(cb->cb_data);
                }
                cb->cb_data = NULL;
                release_dynamic_req(item);
            }
        } else {
            /* back off */
            struct timespec ts;
            ts.tv_sec = 0; ts.tv_nsec = comm_yield_ns;
            nanosleep(&ts, NULL);
        }
    }
    return NULL;
}

/* This is the callback that is triggered on the sender side for a
 * GET. In this function we get the TAG on which the receiver has
 * posted an Irecv and using which the sender should post an Isend
 */
static int
mpi_funnelled_internal_get_am_callback(parsec_comm_engine_t *ce,
                                       parsec_ce_tag_t tag,
                                       void *msg,
                                       size_t msg_size,
                                       int src,
                                       void *cb_data)
{
    (void) ce; (void) tag; (void) cb_data;

    mpi_funnelled_handshake_info_t *handshake_info = (mpi_funnelled_handshake_info_t *) msg;
    mpi_funnelled_callback_t *cb;

    /* This rank sent it's mem_reg in the activation msg, which is being
     * sent back as rreg of the msg */
    mpi_funnelled_mem_reg_handle_t *remote_memory_handle = (mpi_funnelled_mem_reg_handle_t *) (handshake_info->remote_memory_handle); /* This is the memory handle of the remote(our) side */

    mpi_funnelled_dynamic_req_t *item = NULL;

    DEBUG("GET_AM SEND proc %d tag %d size %d\n", src, handshake_info->tag, remote_memory_handle->count);

    /* The Isend is posted when the request gets a slot in the array of active requests
     * (mpi_no_thread_push_posted_req), so that at most MAX_NUM_SEND_REQ_IN_ARRAY payloads
     * are on the wire from this process at a time. */
    item = allocate_dynamic_req();
    assert(item != NULL);
    item->post_isend = 1;
    item->request = MPI_REQUEST_NULL;
    cb = &item->cb;

    /* we(the remote side) requested the source to forward us callback data that will be passed
     * to the callback function to notify upper level that the data has reached. We are copying
     * the callback data sent from the source.
     */
    void *callback_data = malloc(msg_size - sizeof(mpi_funnelled_handshake_info_t));
    memcpy( callback_data,
            ((char*)msg) + sizeof(mpi_funnelled_handshake_info_t),
            msg_size - sizeof(mpi_funnelled_handshake_info_t) );

    cb->cb_type.onesided_mimic_am.fct = (parsec_ce_am_callback_t) handshake_info->cb_fn;
    cb->cb_type.onesided_mimic_am.msg = callback_data;
    cb->cb_data  = remote_memory_handle;
    cb->dynamic_req = item;
    cb->tag_reg  = NULL;
    cb->type     = MPI_FUNNELLED_TYPE_ONESIDED_MIMIC_AM;
    cb->is_dynamic_recv = false;
    cb->is_dynamic_send = true;
    cb->free_cb_data = false;

    cb->onesided.fct = NULL;
    cb->onesided.lreg = remote_memory_handle;
    cb->onesided.ldispl = 0;
    cb->onesided.remote = src;
    cb->onesided.tag = handshake_info->tag;
    cb->onesided.size = remote_memory_handle->count;


    mpi_funnelled_replies_queued++;
    pthread_mutex_lock(&array_of_requests_mtx);
    parsec_list_nolock_push_back(&mpi_funnelled_dynamic_sendreq_fifo,
                                    (parsec_list_item_t *)item);
    pthread_mutex_unlock(&array_of_requests_mtx);

    return 1;
}

/* This is the callback that is triggered on the receiver side for a
 * PUT. This is where we know the TAG to post the Irecv on.
 */
static int
mpi_funnelled_internal_put_am_callback(parsec_comm_engine_t *ce,
                                       parsec_ce_tag_t tag,
                                       void *msg,
                                       size_t msg_size,
                                       int src,
                                       void *cb_data)
{
    (void) ce; (void) tag; (void)msg_size; (void)cb_data;

    mpi_funnelled_callback_t *cb;

    mpi_funnelled_handshake_info_t *handshake_info = (mpi_funnelled_handshake_info_t *) msg;

    mpi_funnelled_mem_reg_handle_t *remote_memory_handle = (mpi_funnelled_mem_reg_handle_t *) (handshake_info->remote_memory_handle); /* This is the memory handle of the remote(our) side */
    /* we(the remote side) requested the source to forward us callback data that will be passed
     * to the callback function to notify upper level that the data has reached. We are copying
     * the callback data sent from the source.
     */
    void *callback_data = malloc(msg_size - sizeof(mpi_funnelled_handshake_info_t));
    memcpy( callback_data,
            ((char*)msg) + sizeof(mpi_funnelled_handshake_info_t),
            msg_size - sizeof(mpi_funnelled_handshake_info_t) );

    int _size;
    MPI_Type_size(remote_memory_handle->datatype, &_size);

    MPI_Request request;
    DEBUG("PUT_AM RECV proc %d tag %d size %d\n", src, handshake_info->tag, remote_memory_handle->count);
    TRACE_SENDRECV_INFO(parsec_mpi_irecv_start_key, handshake_info->tag, remote_memory_handle->count, src);
    MPI_Irecv(remote_memory_handle->mem, remote_memory_handle->count, remote_memory_handle->datatype,
              src, handshake_info->tag, parsec_ce_mpi_comm, &request);
    TRACE(parsec_mpi_irecv_end_key);

    mpi_funnelled_dynamic_req_t *item;

    /* we are not delaying posting the Irecv as the other side will post the Isend as soon
     * as it get an acknowledgement of the completion of the active message it sent for handshake.
     * This ensures we are not generating MPI unexpected and all the sends and receives are in order.
     */
    item = allocate_dynamic_req();
    assert(item != NULL);
    item->post_isend = 0;
    item->request = request;
    cb = &item->cb;


    /* We sent the pointer to the call back function for PUT over notification.
     * For a TRUE one sided this would be accomplished by an active message at
     * the tag of the integer value of the function pointer we trigger as callback.
     */
    cb->cb_type.onesided_mimic_am.fct = (parsec_ce_am_callback_t) handshake_info->cb_fn;
    cb->cb_type.onesided_mimic_am.msg = callback_data;
    cb->cb_data  = cb_data;
    cb->tag_reg  = NULL;
    cb->type     = MPI_FUNNELLED_TYPE_ONESIDED_MIMIC_AM;
    cb->is_dynamic_recv = true;
    cb->is_dynamic_send = false;
    cb->free_cb_data = false;
    cb->dynamic_req = item;

    /* we don't need to initialize anything in the onesided part, we will never send
     * a message to the peer but instead will only complete the local receive and
     * trigger the local AM callback.
     */
    pthread_mutex_lock(&array_of_requests_mtx);
    parsec_list_nolock_push_back(&mpi_funnelled_dynamic_recvreq_fifo, (parsec_list_item_t *)item);
    pthread_mutex_unlock(&array_of_requests_mtx);

    return 1;
}

int parsec_mpi_sendrecv(parsec_comm_engine_t *ce,
                        parsec_execution_stream_t* es,
                        parsec_data_copy_t *dst,
                        int64_t displ_dst,
                        parsec_datatype_t layout_dst,
                        uint64_t count_dst,
                        parsec_data_copy_t *src,
                        int64_t displ_src,
                        parsec_datatype_t layout_src,
                        uint64_t count_src)
{
    int rc;
    PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream,
                         "COPY LOCAL DATA from %p (%d elements of dtt %p) to %p (%d elements of dtt %p)",
                         PARSEC_DATA_COPY_GET_PTR(src) + displ_src, count_src, layout_src,
                         PARSEC_DATA_COPY_GET_PTR(dst) + displ_dst, count_dst, layout_dst);
    rc = MPI_Sendrecv((char*)PARSEC_DATA_COPY_GET_PTR(src) + displ_src,
                      count_src, layout_src, 0, es->th_id,
                      (char*)PARSEC_DATA_COPY_GET_PTR(dst) + displ_dst,
                      count_dst, layout_dst, 0, es->th_id,
                      parsec_ce_mpi_self_comm, MPI_STATUS_IGNORE);
    (void)ce;
    return (MPI_SUCCESS == rc ? 0 : -1);
}

/**
 * Store the user provided communicator in the PaRSEC context. We need to make a
 * copy to make sure the communicator does not disappear before the communication
 * engine starts up.
 *
 * This function is collective, all processes in the current and the new communicator
 * should call it in same time.
 */
static int parsec_mpi_set_ctx(parsec_comm_engine_t* ce, intptr_t opaque_comm_ctx )
{
    parsec_context_t* context = ce->parsec_context;
    MPI_Comm comm;
    int rc;

    /* We can only change the communicator if the communication engine is not active */
    if( 1 < parsec_communication_engine_up ) {
        parsec_warning("Cannot change PaRSEC's MPI communicator while the engine is running [ignored]");
        return PARSEC_ERROR;
    }

    /* The engine was never yet started, so there is nothing to clean */
    if( NULL != ce->sync ) {
        ce->disable(ce);
        ce->sync(ce);
        assert( -1 != context->comm_ctx );
        MPI_Comm_free((MPI_Comm*)&context->comm_ctx);
    }
    rc = MPI_Comm_dup((MPI_Comm)opaque_comm_ctx, &comm);
    context->comm_ctx = (intptr_t)comm;
    parsec_ce_am_design_version++;  /* signal need for update */
    /* We need to know who we are and how many others are there, in order to
     * correctly initialize the communication engine at the next start. */
    MPI_Comm_size( (MPI_Comm)context->comm_ctx, (int*)&(context->nb_nodes));
    MPI_Comm_rank( (MPI_Comm)context->comm_ctx, (int*)&(context->my_rank));

    /* We might not need a barrier on the new communicator, the communicator
     * creation is a strong enough synchronization.
     */
    parsec_taskpool_sync_ids_context(context->comm_ctx);

    return (MPI_SUCCESS == rc) ? PARSEC_SUCCESS : PARSEC_ERROR;
}

/**
 * The following function take care of all the steps necessary to initialize the
 * invariable part of the communication engine such as the const dependencies
 * to MPI (max tag and other global info), or local objects.
 */
static int mpi_funneled_init_once(parsec_context_t* context)
{
    int mpi_tag_ub_exists, *ub;

    assert(-1 == MAX_MPI_TAG);


    pthread_mutexattr_t mutex_attr;

    pthread_mutexattr_init(&mutex_attr);
    pthread_mutexattr_settype(&mutex_attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&array_of_requests_mtx, &mutex_attr);
    pthread_mutexattr_destroy(&mutex_attr);

    assert(MPI_COMM_NULL == parsec_ce_mpi_self_comm);
    MPI_Comm_dup(MPI_COMM_SELF, &parsec_ce_mpi_self_comm);
    assert(MPI_COMM_NULL == parsec_ce_mpi_comm);
    assert(MPI_COMM_NULL == parsec_ce_mpi_am_comm[0]);

    /*
     * Based on MPI 1.1 the MPI_TAG_UB should only be defined
     * on MPI_COMM_WORLD.
     */
#if defined(PARSEC_HAVE_MPI_20)
    MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &ub, &mpi_tag_ub_exists);
#else
    MPI_Attr_get(MPI_COMM_WORLD, MPI_TAG_UB, &ub, &mpi_tag_ub_exists);
#endif  /* defined(PARSEC_HAVE_MPI_20) */

    parsec_mca_param_reg_int_name("mpi", "tag_ub",
                                  "The upper bound of the TAG used by the MPI communication engine. Bounded by the MPI_TAG_UB attribute on the MPI implementation MPI_COMM_WORLD. (-1 for MPI default)",
                                  false, false, -1, &mca_tag_ub);

    if( !mpi_tag_ub_exists ) {
        MAX_MPI_TAG = (-1 == mca_tag_ub) ? INT_MAX : mca_tag_ub;
        parsec_warning("Your MPI implementation does not define MPI_TAG_UB and thus violates the standard (MPI-2.2, page 29, line 30). The max tag is therefore set using the MCA mpi_tag_ub (current value %d).\n", MAX_MPI_TAG);
    } else {
        MAX_MPI_TAG = ((-1 == mca_tag_ub) || (mca_tag_ub > *ub)) ? *ub : mca_tag_ub;
    }
    if( MAX_MPI_TAG < INT_MAX ) {
        parsec_debug_verbose(3, parsec_comm_output_stream,
                             "MPI:\tYour MPI implementation defines the maximal TAG value to %d (0x%08x),"
                             " which might be too small should you have more than %d pending remote dependencies",
                             MAX_MPI_TAG, (unsigned int)MAX_MPI_TAG, MAX_MPI_TAG / MAX_DEP_OUT_COUNT);
    }

    parsec_mca_param_reg_int_name("runtime", "comm_mpi_overtake",
#if defined(PARSEC_HAVE_MPI_OVERTAKE)
                                  "Enable MPI allow overtaking of messages (if applicable). (0: no, 1: yes)",
#else
                                  "Not supported by the current MPI library (forced to zero)",
#endif  /* defined(PARSEC_HAVE_MPI_OVERTAKE) */
                                  false, false, parsec_param_enable_mpi_overtake, &parsec_param_enable_mpi_overtake);
#if !defined(PARSEC_HAVE_MPI_OVERTAKE)
    parsec_param_enable_mpi_overtake = 0;  /* Don't allow to be changed */
#endif  /* !defined(PARSEC_HAVE_MPI_OVERTAKE) */

    parsec_mca_param_reg_int_name("mpi", "num_workers",
                                  "The number of worker threads dedicated to handling communication callbacks.",
                                  false, false, 0, &num_workers);

    parsec_mca_param_reg_int_name("runtime", "comm_mpi_max_recv_req",
                                  "The number of transfers into this process (GETs) in flight at a time.",
                                  false, false, mpi_funnelled_max_recv_req, &mpi_funnelled_max_recv_req);
    if( mpi_funnelled_max_recv_req < 1 ) mpi_funnelled_max_recv_req = 1;
    parsec_mca_param_reg_int_name("runtime", "comm_mpi_max_send_req",
                                  "The number of payload transfers out of this process in flight at a time.",
                                  false, false, mpi_funnelled_max_send_req, &mpi_funnelled_max_send_req);
    if( mpi_funnelled_max_send_req < 1 ) mpi_funnelled_max_send_req = 1;

    PARSEC_OBJ_CONSTRUCT(&worklist, parsec_list_t);

    worker_threads = malloc(sizeof(pthread_t)*num_workers);

    for (int i = 0; i < num_workers; ++i) {
        int *worker_id = malloc(sizeof(i));
        *worker_id = i;
        pthread_create(&worker_threads[i], NULL, &worker_main, worker_id);
    }

#ifdef PARSEC_PROF_TRACE
    parsec_profiling_add_dictionary_keyword( "MPI_ISEND", "fill:#80B080", sizeof(mpi_send_recv_info_t),
                                             "tag{uint32_t};size{uint32_t};remote{uint32_t}",
                                             &parsec_mpi_isend_start_key, &parsec_mpi_isend_end_key);
    parsec_profiling_add_dictionary_keyword( "MPI_IRECV", "fill:#80B080", sizeof(mpi_send_recv_info_t),
                                             "tag{uint32_t};size{uint32_t};remote{uint32_t}",
                                            &parsec_mpi_irecv_start_key, &parsec_mpi_irecv_end_key);
    parsec_profiling_add_dictionary_keyword( "MPI CB", "fill:#80B080", 0, NULL,
                                            &parsec_mpi_cb_start_key, &parsec_mpi_cb_end_key);
    parsec_profiling_add_dictionary_keyword( "MPI_START", "fill:#80B080", 0, NULL,
                                            &parsec_mpi_start_start_key, &parsec_mpi_start_end_key);
#endif // PARSEC_PROF_TRACE

    /* TODO: fork off work threads */

    (void)context;
    return 0;
}

parsec_comm_engine_t *
mpi_funnelled_init(parsec_context_t *context)
{
    int i, rc;

    if( -1 == MAX_MPI_TAG )
        if( 0 != (rc = mpi_funneled_init_once(context)) ) {
            parsec_debug_verbose(3, parsec_comm_output_stream, "MPI: Failed to correctly retrieve the max TAG."
                                 " PaRSEC cannot continue using MPI\n");
            return NULL;
        }

    PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream, "rank %d ENABLE MPI communication engine",
                         parsec_debug_rank);

    for(i = 0; i < PARSEC_MAX_REGISTERED_TAGS; i++) {
        parsec_mpi_funnelled_array_of_registered_tags[i].am_backend_memory = NULL;
        parsec_mpi_funnelled_array_of_registered_tags[i].callback = NULL;
        parsec_mpi_funnelled_array_of_registered_tags[i].status = PARSEC_CE_TAG_STATUS_INACTIVE;
    }

    size_of_total_reqs = MAX_DYNAMIC_REQ_RANGE;

     /* Make all the fn pointers point to this component's function */
    parsec_ce.enable              = mpi_no_thread_enable;
    parsec_ce.disable             = mpi_no_thread_disable;
    parsec_ce.set_ctx             = parsec_mpi_set_ctx;
    parsec_ce.fini                = mpi_funnelled_fini;
    parsec_ce.tag_register        = mpi_no_thread_tag_register;
    parsec_ce.tag_unregister      = mpi_no_thread_tag_unregister;
    parsec_ce.mem_register        = NULL;
    parsec_ce.mem_unregister      = NULL;
    parsec_ce.get_mem_handle_size = NULL;
    parsec_ce.mem_retrieve        = NULL;
    parsec_ce.put                 = NULL;
    parsec_ce.get                 = NULL;
    parsec_ce.progress            = NULL;
    parsec_ce.pack                = NULL;
    parsec_ce.pack_size           = NULL;
    parsec_ce.unpack              = NULL;
    parsec_ce.sync                = NULL;
    parsec_ce.reshape             = NULL;
    parsec_ce.can_serve           = NULL;
    parsec_ce.send_am             = NULL;

    parsec_ce.parsec_context      = context;
    parsec_ce.capabilites.sided   = 2;
    parsec_ce.capabilites.supports_noncontiguous_datatype = 1;

    int thread_provided;
    MPI_Query_thread(&thread_provided);

    if (MPI_THREAD_MULTIPLE == thread_provided) {
        parsec_ce.capabilites.multithreaded = 1;
    }

    /* Define some sensible values. We assume the application will initialize PaRSEC using
     * the entire MPI_COMM_WORLD, but we need to prepare some decent default values. */
    if( -1 == context->comm_ctx ) {
        MPI_Comm_size( MPI_COMM_WORLD, (int*)&(context->nb_nodes));
        MPI_Comm_rank( MPI_COMM_WORLD, (int*)&(context->my_rank));
        context->comm_ctx = (intptr_t)MPI_COMM_WORLD;
    }
    /* Register for internal GET and PUT AMs */
    parsec_ce.tag_register(PARSEC_CE_MPI_FUNNELLED_GET_TAG_INTERNAL,
                           mpi_funnelled_internal_get_am_callback,
                           context,
                           4096);

    parsec_ce.tag_register(PARSEC_CE_MPI_FUNNELLED_PUT_TAG_INTERNAL,
                           mpi_funnelled_internal_put_am_callback,
                           context,
                           4096);

    return &parsec_ce;
}

/**
 * The communication engine is now completely disabled. All internal resources
 * are released, and no future communications are possible.
 * Anything initialized in init_once must be disposed off here
 */
int
mpi_funnelled_fini(parsec_comm_engine_t *ce)
{
    assert( -1 != MAX_MPI_TAG );

    /* wait for worker threads to complete */
    worker_active = 0;
    if (NULL != worker_threads) {
        for (int i = 0; i < num_workers; ++i) {
            pthread_join(worker_threads[i], NULL);
        }
    }

    /* TODO: GO through all registered tags and unregister them */
    ce->tag_unregister(PARSEC_CE_MPI_FUNNELLED_GET_TAG_INTERNAL);
    ce->tag_unregister(PARSEC_CE_MPI_FUNNELLED_PUT_TAG_INTERNAL);
    parsec_atomic_lock(&parsec_ce_am_build_lock);
    for(int tag = 0; tag < PARSEC_MAX_REGISTERED_TAGS; tag++) {
        mpi_funnelled_tag_t *tag_struct = &parsec_mpi_funnelled_array_of_registered_tags[tag];
        if( tag_struct->status != PARSEC_CE_TAG_STATUS_INACTIVE)
            mpi_funnelled_tag_unregister_unsafe_internal(tag);
    }
    /* By now the entire AM management is clean, reset the design and build versions.*/
    parsec_ce_am_design_version = 0;
    parsec_ce_am_build_version = 0;
    parsec_atomic_unlock(&parsec_ce_am_build_lock);

    free(array_of_callbacks); array_of_callbacks = NULL;
    free(array_of_callback_objects); array_of_callback_objects = NULL;
    free(array_of_requests);  array_of_requests  = NULL;
    free(array_of_indices);   array_of_indices   = NULL;
    free(array_of_statuses);  array_of_statuses  = NULL;

    if( NULL != mpi_funnelled_mem_reg_handle_mempool ) {
        PARSEC_OBJ_DESTRUCT(&mpi_funnelled_dynamic_sendreq_fifo);
        PARSEC_OBJ_DESTRUCT(&mpi_funnelled_dynamic_sendamreq_fifo);
        PARSEC_OBJ_DESTRUCT(&mpi_funnelled_dynamic_recvreq_fifo);

        parsec_mempool_destruct(mpi_funnelled_mem_reg_handle_mempool);
        free(mpi_funnelled_mem_reg_handle_mempool); mpi_funnelled_mem_reg_handle_mempool = NULL;

        DEBUG("mpi_funnelled_dynamic_req_mempool elements %d\n", mpi_funnelled_dynamic_req_mempool->thread_mempools->nb_elt);

        parsec_mempool_destruct(mpi_funnelled_dynamic_req_mempool);
        free(mpi_funnelled_dynamic_req_mempool); mpi_funnelled_dynamic_req_mempool = NULL;
    }
    /* Remove the static handles */
    MPI_Comm_free(&parsec_ce_mpi_self_comm); /* parsec_ce_mpi_self_comm becomes MPI_COMM_NULL */

    /* Release the context communicators if any */
    if( MPI_COMM_NULL != parsec_ce_mpi_comm) {
        MPI_Comm_free(&parsec_ce_mpi_comm);
        for(int i = 0; i < PARSEC_MAX_REGISTERED_TAGS; i++) {
            MPI_Comm_free(&parsec_ce_mpi_am_comm[i]);
        }
        ce->parsec_context->comm_ctx = -1; /* We use -1 for the opaque comm_ctx, rather than the MPI specific MPI_COMM_NULL */
    }
    assert(MPI_COMM_NULL == parsec_ce_mpi_comm );  /* no communicator */
    assert(MPI_COMM_NULL == parsec_ce_mpi_am_comm[0] );  /* no communicator */
    MAX_MPI_TAG = -1;  /* mark the layer as uninitialized */
    size_of_total_reqs = 0;
    mpi_funnelled_last_active_req = 0;

    PARSEC_OBJ_DESTRUCT(&worklist);

    return 1;
}

/**
 * @brief Register AM tags. Classical API, a tag a callback function and a callback data
 *        for the message arrival and a maximum length of the AM message for preallocating
 *        all necessary buffers. The registration can happen at any moment, before or after
 *        the communication engine was started. If the communication engine is inactive,
 *        the tags will be stored but anything related to the communication registration of
 *        such AM will be delayed until the engine starts. If the engine is running, we
 *        notify it that the AM infrastructure needs to be rebuilt, and it will do it at
 *        the next progress cycle.
 */
int
mpi_no_thread_tag_register(parsec_ce_tag_t tag,
                           parsec_ce_am_callback_t callback,
                           void *cb_data,
                           size_t msg_length)
{
    /* All internal tags have been registered */
    if(tag >= PARSEC_MAX_REGISTERED_TAGS) {
        parsec_warning("Tag is out of range, it has to be between %d - %d\n", 0, PARSEC_MAX_REGISTERED_TAGS);
        return PARSEC_ERR_VALUE_OUT_OF_BOUNDS;
    }
    mpi_funnelled_tag_t *tag_struct = &parsec_mpi_funnelled_array_of_registered_tags[tag];
    if(NULL != parsec_mpi_funnelled_array_of_registered_tags[tag].callback ) {
        parsec_warning("Tag: %ld is already registered (callback %p, callback data %p, msg length %d)\n",
                       tag, tag_struct->callback, tag_struct->cb_data, (int)tag_struct->msg_length);
        return PARSEC_ERR_EXISTS;
    }
    parsec_atomic_lock(&parsec_ce_am_build_lock);
    tag_struct->tag = tag;
    tag_struct->msg_length = (msg_length + 15) & ~0xF;  /* align to 16 bytes */
    tag_struct->callback = callback;
    tag_struct->cb_data = cb_data;
    tag_struct->status = PARSEC_CE_TAG_STATUS_ENABLE;

    /* Update the total number of requests we know about */
    size_of_total_reqs += EACH_STATIC_REQ_RANGE;
    /* Make sure the AM infrastructure is rebuilt at the next progress cycle */
    parsec_ce_am_design_version++;
    parsec_atomic_unlock(&parsec_ce_am_build_lock);
    return PARSEC_SUCCESS;
}

static int parsec_ce_rebuild_am_requests(void)
{
    mpi_funnelled_callback_t* cb;

    if(parsec_ce_am_build_version == parsec_ce_am_design_version) {
        /* There is nothing to update, the engine is ready to rock */
        return PARSEC_SUCCESS;
    }

    parsec_atomic_lock(&parsec_ce_am_build_lock);
    parsec_ce_am_build_version = parsec_ce_am_design_version;
    /* Reallocate the management arrays. Indices and statuses can be simply shifted around,
     * while the array of callbacks and statuses need a little extra work.
     */
    array_of_indices = realloc(array_of_indices, size_of_total_reqs * sizeof(int));
    array_of_statuses = realloc(array_of_statuses, size_of_total_reqs * sizeof(MPI_Status));
    mpi_funnelled_callback_t *tmp_array_cb_objs = malloc(sizeof(mpi_funnelled_callback_t) * size_of_total_reqs);
    mpi_funnelled_callback_t **tmp_array_cb = malloc(sizeof(mpi_funnelled_callback_t*)*size_of_total_reqs);
    MPI_Request *tmp_array_req = malloc(sizeof(MPI_Request) * size_of_total_reqs);

    int idx = 0, old_idx = 0;
    for( int tag = 0; tag < PARSEC_MAX_REGISTERED_TAGS; tag++ ) {
        mpi_funnelled_tag_t *tag_struct = &parsec_mpi_funnelled_array_of_registered_tags[tag];
        if( (NULL == tag_struct->callback) ||
            (tag_struct->status == PARSEC_CE_TAG_STATUS_INACTIVE) )  /* No changes for this tag */
            continue;
        if( tag_struct->status == PARSEC_CE_TAG_STATUS_DISABLE ) {
            mpi_funnelled_tag_unregister_unsafe_internal(tag);
            old_idx += EACH_STATIC_REQ_RANGE;
            continue;
        }
        if( tag_struct->status == PARSEC_CE_TAG_STATUS_ACTIVE ) {
            memcpy(&tmp_array_cb_objs[idx], &array_of_callback_objects[old_idx],
                   sizeof(mpi_funnelled_callback_t) * EACH_STATIC_REQ_RANGE);
            /* rebuild callback struct pointers */
            for (int i = 0; i < EACH_STATIC_REQ_RANGE; ++i) {
                tmp_array_cb[idx+i] = &tmp_array_cb_objs[idx+i];
            }
            memcpy(&tmp_array_req[idx], &array_of_requests[old_idx],
                   sizeof(MPI_Request) * EACH_STATIC_REQ_RANGE);
            idx     += EACH_STATIC_REQ_RANGE;
            old_idx += EACH_STATIC_REQ_RANGE;
            continue;
        }
        assert(PARSEC_CE_TAG_STATUS_ENABLE == tag_struct->status);

        char *buf = (char *) calloc(EACH_STATIC_REQ_RANGE, tag_struct->msg_length * sizeof(char));

        tag_struct->am_backend_memory = buf;
        tag_struct->start_idx  = idx;
        tag_struct->status = PARSEC_CE_TAG_STATUS_ACTIVE;

        for(int i = 0; i < EACH_STATIC_REQ_RANGE; i++) {
            buf = tag_struct->am_backend_memory + i * tag_struct->msg_length * sizeof(char);

            /* Even though the address of array_of_requests changes after every
             * new registration of tags, the initialization of the requests will
             * still work as the memory is copied after initialization.
             */
            MPI_Recv_init(buf, tag_struct->msg_length, MPI_BYTE,
                          MPI_ANY_SOURCE, tag, parsec_ce_mpi_am_comm[tag],
                          &tmp_array_req[idx]);

            cb = tmp_array_cb[idx] = &tmp_array_cb_objs[idx];
            cb->cb_type.am.fct = tag_struct->callback;
            cb->cb_data        = tag_struct->cb_data;
            cb->dynamic_req    = NULL;
            cb->cb_type.am.idx = idx;
            cb->cb_type.am.reqid = i;
            cb->tag_reg        = tag_struct;
            cb->type           = MPI_FUNNELLED_TYPE_AM;
            cb->is_dynamic_recv = false;
            cb->is_dynamic_send = false;
            idx++;
        }
        /* Tag ready to receive data, start all persistent receives */
        MPI_Startall(EACH_STATIC_REQ_RANGE, &tmp_array_req[idx - EACH_STATIC_REQ_RANGE]);
    }
    /* Replace the arrays of callbacks and requests with the newly populated ones */
    free(array_of_callbacks);
    free(array_of_callback_objects);
    array_of_callbacks = tmp_array_cb;
    array_of_callback_objects = tmp_array_cb_objs;
    free(array_of_requests);
    array_of_requests = tmp_array_req;

    mpi_funnelled_last_active_req = idx;
    mpi_funnelled_first_dynamic_req = idx;

    current_size_of_total_reqs = size_of_total_reqs;
    assert((idx + MAX_DYNAMIC_REQ_RANGE) == current_size_of_total_reqs);
    parsec_atomic_unlock(&parsec_ce_am_build_lock);
    return PARSEC_SUCCESS;
}

static int
mpi_funnelled_tag_unregister_unsafe_internal(parsec_ce_tag_t tag)
{
    /* remove this tag from the arrays */
    mpi_funnelled_tag_t *tag_struct = &parsec_mpi_funnelled_array_of_registered_tags[tag];

    if( (PARSEC_CE_TAG_STATUS_ACTIVE == tag_struct->status) ||
        (PARSEC_CE_TAG_STATUS_DISABLE == tag_struct->status) ) {
        MPI_Status status;

        for(int flag, i = tag_struct->start_idx; i < tag_struct->start_idx + EACH_STATIC_REQ_RANGE; i++) {
#if !defined(CRAY_MPICH_VERSION)
            // MPI Cancel broken on Cray
            MPI_Cancel(&array_of_requests[i]);
            MPI_Test(&array_of_requests[i], &flag, &status);
#endif
            MPI_Request_free(&array_of_requests[i]);
            assert( MPI_REQUEST_NULL == array_of_requests[i] );
        }
        free(tag_struct->am_backend_memory);
        tag_struct->am_backend_memory = NULL;
    }
    tag_struct->callback = NULL;
    tag_struct->cb_data = NULL;
    tag_struct->start_idx = -1;
    tag_struct->status = PARSEC_CE_TAG_STATUS_INACTIVE;

    return PARSEC_SUCCESS;
}

int
mpi_no_thread_tag_unregister(parsec_ce_tag_t tag)
{
    mpi_funnelled_tag_t *tag_struct = &parsec_mpi_funnelled_array_of_registered_tags[tag];
    if( (PARSEC_CE_TAG_STATUS_INACTIVE == tag_struct->status) ||
        (PARSEC_CE_TAG_STATUS_DISABLE == tag_struct->status) ) {
        if(parsec_ce.parsec_context->nb_nodes > 1) {
            parsec_inform("Tag %ld is not registered\n", tag);
        }
        return PARSEC_SUCCESS;
    }
    parsec_atomic_lock(&parsec_ce_am_build_lock);
    if( PARSEC_CE_TAG_STATUS_ENABLE == tag_struct->status ) {
        /* requests not yet create, change the status and return */
        tag_struct->status = PARSEC_CE_TAG_STATUS_INACTIVE;
        parsec_atomic_unlock(&parsec_ce_am_build_lock);
        return PARSEC_SUCCESS;
    }
    tag_struct->status = PARSEC_CE_TAG_STATUS_DISABLE;
    /* if the engine is active, notify it to rebuild the arrays of requests at the next cycle */
    parsec_ce_am_design_version++;
    parsec_atomic_unlock(&parsec_ce_am_build_lock);

    return PARSEC_SUCCESS;
}

int
mpi_no_thread_mem_register(void *mem, parsec_mem_type_t mem_type,
                           size_t count, parsec_datatype_t datatype,
                           size_t mem_size,
                           parsec_ce_mem_reg_handle_t *lreg,
                           size_t *lreg_size)
{
    /* For now we only expect non-contiguous data or a layout and count */
    assert(mem_type == PARSEC_MEM_TYPE_NONCONTIGUOUS);
    (void) mem_type; (void) mem_size;

    /* This is mpi two_sided, the type can be of noncontiguous */
    *lreg = (void *)parsec_thread_mempool_allocate(mpi_funnelled_mem_reg_handle_mempool->thread_mempools);

    mpi_funnelled_mem_reg_handle_t *handle = (mpi_funnelled_mem_reg_handle_t *) *lreg;
    *lreg_size = sizeof(mpi_funnelled_mem_reg_handle_t);

    handle->self = handle;
    handle->mem  = mem;
    handle->datatype = datatype;
    handle->count = count;

    // Push in a table

    return 1;
}

int
mpi_no_thread_mem_unregister(parsec_ce_mem_reg_handle_t *lreg)
{
    //remove from table

    mpi_funnelled_mem_reg_handle_t *handle = (mpi_funnelled_mem_reg_handle_t *) *lreg;
    parsec_thread_mempool_free(mpi_funnelled_mem_reg_handle_mempool->thread_mempools, handle->self);
    return 1;
}

/* Returns the size of the memory handle that is opaque to the upper level */
int mpi_no_thread_get_mem_reg_handle_size(void)
{
    return sizeof(mpi_funnelled_mem_reg_handle_t);
}

/* Return the address of memory and the size that was registered
 * with a mem_reg_handle
 */
int
mpi_no_thread_mem_retrieve(parsec_ce_mem_reg_handle_t lreg,
                           void **mem, parsec_datatype_t *datatype, int *count)
{
    mpi_funnelled_mem_reg_handle_t *handle = (mpi_funnelled_mem_reg_handle_t *) lreg;
    *mem = handle->mem;
    *datatype = handle->datatype;
    *count = handle->count;

    return 1;
}

int
mpi_no_thread_put(parsec_comm_engine_t *ce,
                  parsec_ce_mem_reg_handle_t lreg,
                  ptrdiff_t ldispl,
                  parsec_ce_mem_reg_handle_t rreg,
                  ptrdiff_t rdispl,
                  size_t size,
                  int remote,
                  parsec_ce_onesided_callback_t l_cb, void *l_cb_data,
                  parsec_ce_tag_t r_tag, void *r_cb_data, size_t r_cb_data_size)
{
    assert(mpi_funnelled_last_active_req < current_size_of_total_reqs);

    (void)r_cb_data; (void) size;

    mpi_funnelled_callback_t *cb;

    int tag = next_tag(1);

    mpi_funnelled_mem_reg_handle_t *source_memory_handle = (mpi_funnelled_mem_reg_handle_t *) lreg;
    mpi_funnelled_mem_reg_handle_t *remote_memory_handle = (mpi_funnelled_mem_reg_handle_t *) rreg;


    mpi_funnelled_handshake_info_t handshake_info;

    handshake_info.tag = tag;
    handshake_info.source_memory_handle = source_memory_handle;
    handshake_info.remote_memory_handle = remote_memory_handle->self; /* pass the actual pointer
                                                                         instead of copying the whole
                                                                         memory_handle */
    handshake_info.cb_fn = (uintptr_t) r_tag;

    /* Send AM to src to post Isend on this tag */
    /* this is blocking, so using data on stack is not a problem */
    mpi_no_thread_send_active_message_impl(ce, PARSEC_CE_MPI_FUNNELLED_PUT_TAG_INTERNAL, remote,
                                           &handshake_info, sizeof(mpi_funnelled_handshake_info_t),
                                           r_cb_data, r_cb_data_size);

    /* Now we can post the Isend on the lreg */
    /*MPI_Isend((char *)ldata->mem + ldispl, ldata->size, MPI_BYTE, remote, tag, comm,
              &array_of_requests[mpi_funnelled_last_active_req]);*/

    mpi_funnelled_dynamic_req_t *item = NULL;

    item = allocate_dynamic_req();
    assert(NULL != item);
    item->post_isend = 1;
    cb = &item->cb;

    cb->cb_data  = l_cb_data;
    cb->dynamic_req = item;
    cb->tag_reg = NULL;
    cb->type = MPI_FUNNELLED_TYPE_ONESIDED;
    cb->is_dynamic_recv = false;
    cb->is_dynamic_send = true;
    cb->free_cb_data = false;

    cb->onesided.fct = l_cb;
    cb->onesided.lreg = source_memory_handle->self;
    cb->onesided.ldispl = ldispl;
    cb->onesided.rreg = remote_memory_handle;
    cb->onesided.rdispl = rdispl;
    cb->onesided.size = source_memory_handle->count;
    cb->onesided.remote = remote;
    cb->onesided.tag = tag;


    pthread_mutex_lock(&array_of_requests_mtx);
    parsec_list_nolock_push_back(&mpi_funnelled_dynamic_sendreq_fifo, (parsec_list_item_t *)item);
    pthread_mutex_unlock(&array_of_requests_mtx);

    return 1;
}

int
mpi_no_thread_get(parsec_comm_engine_t *ce,
                  parsec_ce_mem_reg_handle_t lreg,
                  ptrdiff_t ldispl,
                  parsec_ce_mem_reg_handle_t rreg,
                  ptrdiff_t rdispl,
                  size_t size,
                  int remote,
                  parsec_ce_onesided_callback_t l_cb, void *l_cb_data,
                  parsec_ce_tag_t r_tag, void *r_cb_data, size_t r_cb_data_size)
{
    (void)r_tag; (void)r_cb_data;

    mpi_funnelled_callback_t *cb;

    int tag = next_tag(1);

    mpi_funnelled_mem_reg_handle_t *source_memory_handle = (mpi_funnelled_mem_reg_handle_t *) lreg;
    mpi_funnelled_mem_reg_handle_t *remote_memory_handle = (mpi_funnelled_mem_reg_handle_t *) rreg;

    mpi_funnelled_handshake_info_t handshake_info;

    handshake_info.tag = tag;
    handshake_info.source_memory_handle = source_memory_handle;
    handshake_info.remote_memory_handle = remote_memory_handle->self; /* we store the actual pointer, as we
                                                                         do not pass the while handle */
    handshake_info.cb_fn = r_tag; /* This is what the other side has passed to us to invoke when the GET is done */

    /* The handshake asking the source to post its Isend, and the Irecv the data lands in,
     * are posted only when the request gets a slot in the array of active requests
     * (mpi_no_thread_push_posted_req): at most MAX_NUM_RECV_REQ_IN_ARRAY transfers into
     * this process are in flight at a time, however many GETs the upper layer issues.
     * The handshake copies the data on the stack, so it can be prepared here. */
    mpi_funnelled_dynamic_req_t *item = NULL;
    DEBUG("GET RECV proc %d tag %d size %d\n", remote, tag, source_memory_handle->count);

    item = allocate_dynamic_req();
    assert(NULL != item);
    item->post_isend = 0;
    item->post_irecv = 1;
    item->post_am = mpi_no_thread_prepare_active_message(ce, PARSEC_CE_MPI_FUNNELLED_GET_TAG_INTERNAL, remote,
                                                         &handshake_info, sizeof(mpi_funnelled_handshake_info_t),
                                                         r_cb_data, r_cb_data_size);
    item->request = MPI_REQUEST_NULL;
    cb = &item->cb;

    cb->cb_data  = l_cb_data;
    cb->dynamic_req = item;
    cb->tag_reg = NULL;
    cb->type     = MPI_FUNNELLED_TYPE_ONESIDED;
    cb->is_dynamic_recv = true;
    cb->is_dynamic_send = false;
    cb->free_cb_data = false;

    cb->onesided.fct = l_cb;
    cb->onesided.lreg = source_memory_handle;
    cb->onesided.ldispl = ldispl;
    cb->onesided.rreg = remote_memory_handle;
    cb->onesided.rdispl = rdispl;
    cb->onesided.size = size;
    cb->onesided.remote = remote;
    cb->onesided.tag = tag;

    mpi_funnelled_gets_queued++;
    pthread_mutex_lock(&array_of_requests_mtx);
    parsec_list_nolock_push_back(&mpi_funnelled_dynamic_recvreq_fifo, (parsec_list_item_t *)item);
    pthread_mutex_unlock(&array_of_requests_mtx);

    return 1;
}

int
mpi_no_thread_send_active_message(parsec_comm_engine_t *ce,
                                  parsec_ce_tag_t tag,
                                  int remote,
                                  void *addr, size_t size)
{
    return mpi_no_thread_send_active_message_impl(ce, tag, remote, NULL, 0, addr, size);
}

static mpi_funnelled_dynamic_req_t *
mpi_no_thread_prepare_active_message(parsec_comm_engine_t *ce,
                                     parsec_ce_tag_t tag,
                                     int remote,
                                     void *header, size_t header_size,
                                     void *payload, size_t payload_size)
{
    (void) ce;
    mpi_funnelled_tag_t *tag_struct = &parsec_mpi_funnelled_array_of_registered_tags[tag];
    (void) tag_struct;
    mpi_funnelled_callback_t *cb;
    mpi_funnelled_dynamic_req_t *item;

    /* always allocate a dynamic req and use AMs as backfill */
    item = allocate_dynamic_req();
    assert(NULL != item);

    void *buf;
    bool buf_allocated;
    size_t total_size = header_size + payload_size;
    assert(tag_struct->msg_length >= total_size);
    if (DYNAMIC_REQ_PAYLOAD_SIZE >= total_size) {
        buf = (void*)(((intptr_t)item) + DYNAMIC_REQ_PAYLOAD_OFFSET);
        buf_allocated = false;
    } else {
        //printf("AM total_size %zu > payload size %zu\n", total_size, DYNAMIC_REQ_PAYLOAD_SIZE);
        buf = malloc(total_size);
        buf_allocated = true;
    }

    if (NULL != header) {
        memcpy(buf, header, header_size);
    }
    if (NULL != payload) {
        memcpy(((char*)buf)+header_size, payload, payload_size);
    }

    MPI_Request req = MPI_REQUEST_NULL;
    //parsec_profiling_ts_trace(mpi_isend_enter_key, 0, PROFILE_OBJECT_ID_NULL, NULL);

    //printf("AM MPI_Isend %zu B\n", size);
    //parsec_profiling_ts_trace(mpi_isend_exit_key, 0, PROFILE_OBJECT_ID_NULL, NULL);

    item->post_isend = true;
    item->request = req;
    cb = &item->cb;
    cb->cb_data  = buf;
    cb->dynamic_req = item;
    cb->type     = MPI_FUNNELLED_TYPE_SENDAM;
    cb->is_dynamic_recv = false;
    cb->is_dynamic_send = true;
    cb->free_cb_data = buf_allocated;
    cb->cb_type.sendam.size = total_size;
    cb->cb_type.sendam.tag = tag;
    cb->cb_type.sendam.remote = remote;

    return item;
}

int
mpi_no_thread_send_active_message_impl(parsec_comm_engine_t *ce,
                                       parsec_ce_tag_t tag,
                                       int remote,
                                       void *header, size_t header_size,
                                       void *payload, size_t payload_size)
{
    mpi_funnelled_dynamic_req_t *item =
        mpi_no_thread_prepare_active_message(ce, tag, remote, header, header_size, payload, payload_size);

    /* need to take the lock here */
    pthread_mutex_lock(&array_of_requests_mtx);
    parsec_list_nolock_push_back(&mpi_funnelled_dynamic_sendamreq_fifo, (parsec_list_item_t *)item);
    pthread_mutex_unlock(&array_of_requests_mtx);

    return 1;
}

/* Common function to serve callbacks of completed request */
int
mpi_no_thread_serve_cb(parsec_comm_engine_t *ce, mpi_funnelled_callback_t *cb,
                       int mpi_tag, int mpi_source, int length, void *buf,
                       bool restart_am)
{
    int ret = 0;
    TRACE(parsec_mpi_cb_start_key);
    if(cb->type == MPI_FUNNELLED_TYPE_AM) {
        if(cb->cb_type.am.fct != NULL) {
            DEBUG("SERVE AM tag %d source %d length %d buf %p\n",
                   mpi_tag, mpi_source, length, buf);
            ret = cb->cb_type.am.fct(ce, mpi_tag, buf, length,
                                     mpi_source, cb->cb_data);
        }
        /* this is a persistent request, let's restart it (if not already done) */
        if (restart_am) {
            TRACE(parsec_mpi_start_start_key);
            MPI_Start(&array_of_requests[cb->cb_type.am.idx]);
            TRACE(parsec_mpi_start_end_key);
        }
    } else if(cb->type == MPI_FUNNELLED_TYPE_ONESIDED) {
        assert(NULL != cb->onesided.fct);
        if(NULL != cb->onesided.fct) {
            ret = cb->onesided.fct(ce, cb->onesided.lreg,
                                   cb->onesided.ldispl,
                                   cb->onesided.rreg,
                                   cb->onesided.rdispl,
                                   cb->onesided.size,
                                   cb->onesided.remote,
                                   cb->cb_data);
        }
    } else if (cb->type == MPI_FUNNELLED_TYPE_ONESIDED_MIMIC_AM) {
        assert(NULL != cb->cb_type.onesided_mimic_am.fct);
        if(NULL != cb->cb_type.onesided_mimic_am.fct) {
            ret = cb->cb_type.onesided_mimic_am.fct(ce, mpi_tag, cb->cb_type.onesided_mimic_am.msg,
                                     length, mpi_source, cb->cb_data);
            free(cb->cb_type.onesided_mimic_am.msg);
        }
    } else if (cb->type == MPI_FUNNELLED_TYPE_SENDAM) {
      if (cb->free_cb_data) {
        free(cb->cb_data);
      }
      cb->cb_data = NULL;
    } else {
        /* We only have four types */
        assert(0);
    }

    TRACE(parsec_mpi_cb_end_key);
    return ret;
}

static int
mpi_no_thread_push_posted_req(parsec_comm_engine_t *ce)
{
    (void) ce;

    pthread_mutex_lock(&array_of_requests_mtx);

    /* make sure no one has allocated the slot before we took the lock */
    if (mpi_funnelled_last_active_req >= size_of_total_reqs) {
        pthread_mutex_unlock(&array_of_requests_mtx);
        return 0;
    }

    while (mpi_funnelled_last_active_req < size_of_total_reqs) {

        mpi_funnelled_dynamic_req_t *item = NULL;
        if (MAX_NUM_RECV_REQ_IN_ARRAY > mpi_funnelled_num_recv_req_in_arr) {
            item = (mpi_funnelled_dynamic_req_t *) parsec_list_nolock_pop_front(&mpi_funnelled_dynamic_recvreq_fifo);
            if (NULL != item) {
                mpi_funnelled_num_recv_req_in_arr++;
            }
        }
        if (NULL == item && MAX_NUM_SEND_REQ_IN_ARRAY > mpi_funnelled_num_send_req_in_arr) {
            item = (mpi_funnelled_dynamic_req_t *) parsec_list_nolock_pop_front(&mpi_funnelled_dynamic_sendreq_fifo);
            if (NULL != item) mpi_funnelled_num_send_req_in_arr++;
        }
        if (NULL == item) {
            item = (mpi_funnelled_dynamic_req_t *) parsec_list_nolock_pop_front(&mpi_funnelled_dynamic_sendamreq_fifo);
        }
        if (NULL == item) {
            pthread_mutex_unlock(&array_of_requests_mtx);
            return 0;
        }

        int pos = mpi_funnelled_last_active_req++;
        if(item->post_isend) {
            pthread_mutex_unlock(&array_of_requests_mtx);
            int tag, count, remote;
            void *ptr;
            MPI_Comm comm;
            MPI_Datatype dtype;
            const char *type;
            if (item->cb.type == MPI_FUNNELLED_TYPE_SENDAM) {
                tag = item->cb.cb_type.sendam.tag;
                count = item->cb.cb_type.sendam.size;
                remote = item->cb.cb_type.sendam.remote;
                ptr = item->cb.cb_data;
                comm = parsec_ce_mpi_am_comm[tag];
                dtype = MPI_BYTE;
                type = "AM Isend";
            } else {
                mpi_funnelled_mem_reg_handle_t *ldata = (mpi_funnelled_mem_reg_handle_t *) item->cb.onesided.lreg;
                tag = item->cb.onesided.tag;
                count = ldata->count;
                remote = item->cb.onesided.remote;
                ptr = (char *)ldata->mem + item->cb.onesided.ldispl;
                comm = parsec_ce_mpi_comm;
                dtype = ldata->datatype;
                type = item->cb.type == MPI_FUNNELLED_TYPE_ONESIDED_MIMIC_AM ? "GET reply Isend" : "ONESIDED Isend";
            }
            (void)type; // avoid unused variable warning
            TRACE_SENDRECV_INFO(parsec_mpi_isend_start_key, tag, count, remote);
            mpi_funnelled_check(MPI_Isend(ptr, count, dtype, remote, tag, comm, &item->request),
                                type, ptr, count, remote, tag);
            if (item->cb.type == MPI_FUNNELLED_TYPE_ONESIDED_MIMIC_AM) mpi_funnelled_replies_posted++;
            DEBUG("PUSH SEND %s to %d tag %d size %d pos %d req %p\n", type, remote, tag, count, pos, item->request);
            //MPI_Isend((char *)ldata->mem + item->cb.onesided.ldispl, ldata->count,
            //          ldata->datatype, item->cb.onesided.remote, item->cb.onesided.tag, parsec_ce_mpi_comm,
            //          &item->request);
            TRACE(parsec_mpi_isend_end_key);
            pthread_mutex_lock(&array_of_requests_mtx);
        } else if (item->post_irecv) {
            /* a deferred GET: post the receive, then the handshake that makes the source send */
            pthread_mutex_unlock(&array_of_requests_mtx);
            mpi_funnelled_mem_reg_handle_t *ldata = (mpi_funnelled_mem_reg_handle_t *) item->cb.onesided.lreg;
            TRACE_SENDRECV_INFO(parsec_mpi_irecv_start_key, item->cb.onesided.tag, ldata->count, item->cb.onesided.remote);
            mpi_funnelled_check(MPI_Irecv((char*)ldata->mem + item->cb.onesided.ldispl, ldata->count, ldata->datatype,
                                          item->cb.onesided.remote, item->cb.onesided.tag, parsec_ce_mpi_comm, &item->request),
                                "GET Irecv", (char*)ldata->mem + item->cb.onesided.ldispl, ldata->count,
                                item->cb.onesided.remote, item->cb.onesided.tag);
            TRACE(parsec_mpi_irecv_end_key);
            mpi_funnelled_gets_posted++;
            DEBUG("PUSH GET RECV proc %d tag %d size %d pos %d req %p\n", item->cb.onesided.remote, item->cb.onesided.tag, ldata->count, pos, item->request);
            pthread_mutex_lock(&array_of_requests_mtx);
            item->post_irecv = 0;
            parsec_list_nolock_push_front(&mpi_funnelled_dynamic_sendamreq_fifo, (parsec_list_item_t *)item->post_am);
            item->post_am = NULL;
        } else {
            DEBUG("PUSH %s proc %d tag %d size %zu pos %d req %p\n", (item->cb.is_dynamic_send) ? "SEND" : "RECV", item->cb.onesided.remote, item->cb.onesided.tag, item->cb.onesided.size, pos, item->request);
		}

        assert(item->request != MPI_REQUEST_NULL);
        array_of_requests[pos] = item->request;
        //item->request = MPI_REQUEST_NULL;
        array_of_callbacks[pos] = &item->cb;

        /* only return the item if we don't need to keep it */
        if (NULL == item->cb.dynamic_req) {
            release_dynamic_req(item);
        }
    }

    pthread_mutex_unlock(&array_of_requests_mtx);

    return 1;
}

int
mpi_no_thread_progress(parsec_comm_engine_t *ce)
{
    MPI_Status *status;
    int ret = 0, idx, outcount, pos;
    mpi_funnelled_callback_t *cb;
    int length;

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    do {
        //pthread_mutex_lock(&array_of_requests_mtx);
        int last_active_req = mpi_funnelled_last_active_req;
        MPI_Request *requests = array_of_requests;
        //pthread_mutex_unlock(&array_of_requests_mtx);
        mpi_funnelled_dynamic_req_t *item;
        mpi_funnelled_dynamic_req_t *ring = NULL;

        int trc = MPI_Testsome(last_active_req, requests,
                               &outcount, array_of_indices, array_of_statuses);
        if (MPI_SUCCESS != trc) {
            if (MPI_ERR_IN_STATUS == trc) {
                for (int e = 0; e < outcount; e++) {
                    if (MPI_SUCCESS == array_of_statuses[e].MPI_ERROR) continue;
                    mpi_funnelled_callback_t *ecb = array_of_callbacks[array_of_indices[e]];
                    char what[64];
                    snprintf(what, sizeof(what), "request (type %d) at position %d", (int)ecb->type, array_of_indices[e]);
                    mpi_funnelled_check(array_of_statuses[e].MPI_ERROR, what, NULL, -1,
                                        array_of_statuses[e].MPI_SOURCE, array_of_statuses[e].MPI_TAG);
                }
            }
            mpi_funnelled_check(trc, "MPI_Testsome", NULL, last_active_req, -1, -1);
        }

        if(0 == outcount) {
            goto feed_more_work;  /* can we push some more work? */
        }
        /* Trigger the callbacks */
        for( idx = 0; idx < outcount; idx++ ) {
            pos = array_of_indices[idx];
            cb = array_of_callbacks[pos];
            status = &(array_of_statuses[idx]);

            MPI_Get_count(status, MPI_PACKED, &length);



            int tag = status->MPI_TAG;
            int proc = status->MPI_SOURCE;
            const char *type = "AM";
            if (!cb->is_dynamic_recv) {
                if (cb->type == MPI_FUNNELLED_TYPE_SENDAM) {
                    tag = cb->cb_type.sendam.tag;
                    proc = cb->cb_type.sendam.remote;
                } else if (cb->type == MPI_FUNNELLED_TYPE_ONESIDED_MIMIC_AM) {
                    tag = cb->onesided.tag;
                    proc = cb->onesided.remote;
                }
                type = "SEND";
            } else if (cb->is_dynamic_send) {
                type = "RECV";
            }
            (void)type; // avoid unused variable warning
            assert(tag >= 0 && proc >= 0);
            DEBUG("COMPLETE %s rank %d proc %d tag %d\n", type, rank, proc, tag);
            if (cb->is_dynamic_recv) {
                int cnt = --mpi_funnelled_num_recv_req_in_arr;
                mpi_funnelled_gets_done++;
                DEBUG("COMPLETE DYNAMIC RECV cnt %d\n", cnt);
                assert(cnt >= 0);
            } else if (cb->type == MPI_FUNNELLED_TYPE_ONESIDED_MIMIC_AM) {
                int cnt = --mpi_funnelled_num_send_req_in_arr;
                mpi_funnelled_replies_done++;
                DEBUG("COMPLETE MIMIC AM cnt %d\n", cnt);
                assert(cnt >= 0);
            }


            if (num_workers > 0) {
                if (NULL == cb->dynamic_req) {
                    item = allocate_dynamic_req();
                    assert(NULL != item);
                    item->tag = status->MPI_TAG;
                    item->source = status->MPI_SOURCE;
                    item->length = length;
                    item->ce = ce;
                    item->cb = *cb; /* copy the callback */

                    if(cb->type == MPI_FUNNELLED_TYPE_AM) {
                        // copy out the data so we can restart the AM request
                        if (length < DYNAMIC_REQ_PAYLOAD_SIZE) {
                            item->cb.cb_data = (void*)((intptr_t)item)+DYNAMIC_REQ_PAYLOAD_OFFSET;
                            item->cb.free_cb_data = false;
                        } else {
                            item->cb.cb_data = malloc(length);
                            item->cb.free_cb_data = true;
                        }
                        memcpy(item->cb.cb_data, (cb->tag_reg->am_backend_memory + cb->tag_reg->msg_length * cb->cb_type.am.reqid), length);

                        TRACE(parsec_mpi_start_start_key);
                        MPI_Start(&array_of_requests[cb->cb_type.am.idx]);
                        TRACE(parsec_mpi_start_end_key);
                    }
                } else {
                    /* we have an item already, reuse it */
                    assert(cb->dynamic_req != NULL);
                    item = cb->dynamic_req;
                }
                if (NULL == ring) {
                    ring = item;
                    parsec_list_item_singleton(&ring->super);
                } else {
                    parsec_list_item_ring_push(&ring->super, &item->super);
                }

            } else {
                /* Serve the callback and comeback */
                mpi_no_thread_serve_cb(ce, cb, status->MPI_TAG,
                                       status->MPI_SOURCE, length,
                                       MPI_FUNNELLED_TYPE_AM == cb->type ? (cb->tag_reg->am_backend_memory + cb->tag_reg->msg_length * cb->cb_type.am.reqid) : NULL,
                                       true);
                /* return the dynamic req if necessary  */
                if (NULL != cb->dynamic_req) {
                    release_dynamic_req(cb->dynamic_req);
                }
            }
            ret++;
        }

        if (NULL != ring) {
            /* thread-shift the work */
            parsec_list_chain_back(&worklist, &ring->super);
        }

        pthread_mutex_lock(&array_of_requests_mtx);
        for( idx = outcount-1; idx >= 0; idx-- ) {
            pos = array_of_indices[idx];
            if(MPI_REQUEST_NULL != array_of_requests[pos])
                continue;  /* The callback replaced the completed request, keep going */

            /* Get the last active callback to replace the empty one */
            mpi_funnelled_last_active_req--;
            if(mpi_funnelled_last_active_req > pos) {
                DEBUG("SWAP pos %d with last active %d req %p\n", pos, mpi_funnelled_last_active_req, array_of_requests[mpi_funnelled_last_active_req]);
                array_of_requests[pos]  = array_of_requests[mpi_funnelled_last_active_req];
                array_of_callbacks[pos] = array_of_callbacks[mpi_funnelled_last_active_req];
            }
            array_of_requests[mpi_funnelled_last_active_req] = MPI_REQUEST_NULL;
        }
        pthread_mutex_unlock(&array_of_requests_mtx);

      feed_more_work:
        /* check completion of posted requests */
        mpi_no_thread_push_posted_req(ce);

        if(0 == outcount) {
            /* done here */
            return ret;
        }
    } while(1);
}

/**
 * @brief Check that the binding is correct. However, this operation is extremely expensive
 *        and highly not scalable so we should only do this operation when really necessary.
 *
 * @param context
 * @return int SUCCESS if the global bindings are OK, error otherwise.
 */
static int
parsec_check_overlapping_binding(parsec_context_t *context)
{
#if defined(DISTRIBUTED) && defined(PARSEC_HAVE_MPI) && defined(PARSEC_HAVE_HWLOC) && defined(PARSEC_HAVE_HWLOC_BITMAP)
    if( context->nb_nodes <= parsec_slow_bind_warning ) {
        MPI_Comm comml = MPI_COMM_NULL; int i, nl = 0, rl = MPI_PROC_NULL;
        MPI_Comm commw = (MPI_Comm)context->comm_ctx;
        assert(-1 != context->comm_ctx);
        MPI_Comm_split_type(commw, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &comml);
        MPI_Comm_size(comml, &nl);
        if( 1 < nl ) {
            /* Hu-ho, double check that our binding is not conflicting with other
             * local procs */
            MPI_Comm_rank(comml, &rl);
            char *myset = NULL, *allsets = NULL;

            if( 0 != hwloc_bitmap_list_asprintf(&myset, context->cpuset_allowed_mask) ) {
            }
            int setlen = strlen(myset);
            int *setlens = NULL;
            if( 0 == rl ) {
                setlens = calloc(nl, sizeof(int));
            }
            MPI_Gather(&setlen, 1, MPI_INT, setlens, 1, MPI_INT, 0, comml);

            int *displs = NULL;
            if( 0 == rl ) {
                displs = calloc(nl, sizeof(int));
                displs[0] = 0;
                for( i = 1; i < nl; i++ ) {
                    displs[i] = displs[i-1]+setlens[i-1];
                }
                allsets = calloc(displs[nl-1]+setlens[nl-1], sizeof(char));
            }
            MPI_Gatherv(myset, setlen, MPI_CHAR, allsets, setlens, displs, MPI_CHAR, 0, comml);
            free(myset);

            if( 0 == rl ) {
                int notgood = false;
                for( i = 1; i < nl; i++ ) {
                    hwloc_bitmap_t other = hwloc_bitmap_alloc();
                    hwloc_bitmap_list_sscanf(other, &allsets[displs[i]]);
                    if(hwloc_bitmap_intersects(context->cpuset_allowed_mask, other)) {
                        notgood = true;
                    }
                    hwloc_bitmap_free(other);
                }
                if( notgood ) {
                    parsec_warning("/!\\ PERFORMANCE MIGHT BE REDUCED /!\\: "
                                   "Multiple PaRSEC processes on the same node may share the same physical core(s);\n"
                                    "\tThis is often unintentional, and will perform poorly.\n"
                                   "\tNote that in managed environments (e.g., ALPS, jsrun), the launcher may set `cgroups`\n"
                                   "\tand hide the real binding from PaRSEC; if you verified that the binding is correct,\n"
                                   "\tthis message can be silenced using the MCA argument `runtime_warn_slow_binding`.\n");
                }
                free(setlens);
                free(allsets);
                free(displs);
            }
        }
    }
    return PARSEC_SUCCESS;
#else
    (void)context;
    return PARSEC_ERR_NOT_IMPLEMENTED;
#endif
}

int
mpi_no_thread_enable(parsec_comm_engine_t *ce)
{
    parsec_context_t *context = ce->parsec_context;
    int i;

    /* Did anything changed that would require a reconstruction of the management structures? */
    assert(-1 != context->comm_ctx);
    if(parsec_ce_mpi_comm == (MPI_Comm)context->comm_ctx) {
        return PARSEC_SUCCESS;
    }
    /* Finish the initialization of the communication engine */
    parsec_ce.mem_register        = mpi_no_thread_mem_register;
    parsec_ce.mem_unregister      = mpi_no_thread_mem_unregister;
    parsec_ce.get_mem_handle_size = mpi_no_thread_get_mem_reg_handle_size;
    parsec_ce.mem_retrieve        = mpi_no_thread_mem_retrieve;
    parsec_ce.put                 = mpi_no_thread_put;
    parsec_ce.get                 = mpi_no_thread_get;
    parsec_ce.progress            = mpi_no_thread_progress;
    parsec_ce.pack                = mpi_no_thread_pack;
    parsec_ce.pack_size           = mpi_no_thread_pack_size;
    parsec_ce.unpack              = mpi_no_thread_unpack;
    parsec_ce.sync                = mpi_no_thread_sync;
    parsec_ce.reshape             = parsec_mpi_sendrecv;
    parsec_ce.can_serve           = mpi_no_thread_can_push_more;
    parsec_ce.send_am             = mpi_no_thread_send_active_message;

    /* Initialize the arrays */
    array_of_callbacks = (mpi_funnelled_callback_t **) calloc(MAX_DYNAMIC_REQ_RANGE,
                            sizeof(mpi_funnelled_callback_t*));
    array_of_requests  = (MPI_Request *) calloc(MAX_DYNAMIC_REQ_RANGE, sizeof(MPI_Request));
    array_of_indices   = (int *) calloc(MAX_DYNAMIC_REQ_RANGE, sizeof(int));
    array_of_statuses  = (MPI_Status *) calloc(MAX_DYNAMIC_REQ_RANGE, sizeof(MPI_Status));

    for(i = 0; i < MAX_DYNAMIC_REQ_RANGE; i++) {
        array_of_requests[i] = MPI_REQUEST_NULL;
    }

    PARSEC_OBJ_CONSTRUCT(&mpi_funnelled_dynamic_sendreq_fifo, parsec_list_t);
    PARSEC_OBJ_CONSTRUCT(&mpi_funnelled_dynamic_sendamreq_fifo, parsec_list_t);
    PARSEC_OBJ_CONSTRUCT(&mpi_funnelled_dynamic_recvreq_fifo, parsec_list_t);

    mpi_funnelled_mem_reg_handle_mempool = (parsec_mempool_t*) malloc (sizeof(parsec_mempool_t));
    parsec_mempool_construct(mpi_funnelled_mem_reg_handle_mempool,
                             PARSEC_OBJ_CLASS(mpi_funnelled_mem_reg_handle_t), sizeof(mpi_funnelled_mem_reg_handle_t),
                             offsetof(mpi_funnelled_mem_reg_handle_t, mempool_owner),
                             1);

    mpi_funnelled_dynamic_req_mempool = (parsec_mempool_t*) malloc(sizeof(parsec_mempool_t));
    parsec_mempool_construct(mpi_funnelled_dynamic_req_mempool,
                             PARSEC_OBJ_CLASS(mpi_funnelled_dynamic_req_t), DYNAMIC_REQ_SIZE,
                             offsetof(mpi_funnelled_dynamic_req_t, mempool_owner),
                             1);

    MPI_Info info = MPI_INFO_NULL;
    MPI_Info_create(&info);
#if defined(PARSEC_HAVE_MPI_OVERTAKE)
    if( parsec_param_enable_mpi_overtake ) {
        MPI_Info_set(info, "mpi_assert_allow_overtaking", "true");
    }
#endif /* defined(PARSEC_HAVE_MPI_OVERTAKE) */
    /* There is no need to enable overtake for the AM communicator */
    MPI_Comm_dup_with_info((MPI_Comm) context->comm_ctx, info, &parsec_ce_mpi_comm);
    MPI_Info_free(&info);
    /* Replace the provided communicator with a pointer to the PaRSEC duplicate */
    context->comm_ctx = (uintptr_t)parsec_ce_mpi_comm;

    MPI_Comm_size(parsec_ce_mpi_comm, &(context->nb_nodes));
    MPI_Comm_rank(parsec_ce_mpi_comm, &(context->my_rank));

    for(i = 0; i < PARSEC_MAX_REGISTERED_TAGS; i++) {
        MPI_Comm_dup((MPI_Comm) context->comm_ctx, &parsec_ce_mpi_am_comm[i]);
    }

    parsec_check_overlapping_binding(context);

    parsec_ce_rebuild_am_requests();
    return 1;
}

int
mpi_no_thread_disable(parsec_comm_engine_t *ce)
{
    (void) ce;
    return 1;
}

int
mpi_no_thread_pack(parsec_comm_engine_t *ce,
                   void *inbuf, int incount, parsec_datatype_t type,
                   void *outbuf, int outsize,
                   int *positionA)
{
    (void) ce;
    return MPI_Pack(inbuf, incount, type, outbuf, outsize, positionA, parsec_ce_mpi_comm);

}

int
mpi_no_thread_pack_size(parsec_comm_engine_t *ce,
                        int incount, parsec_datatype_t type,
                        int* size)
{
    (void) ce;
    return MPI_Pack_size(incount, type, parsec_ce_mpi_comm, size);
}
int
mpi_no_thread_unpack(parsec_comm_engine_t *ce,
                     void *inbuf, int insize, int *position,
                     void *outbuf, int outcount, parsec_datatype_t type)
{
    (void) ce;
    return MPI_Unpack(inbuf, insize, position, outbuf, outcount, type, parsec_ce_mpi_comm);
}

/* Mechanism to post global synchronization from upper layer */
int
mpi_no_thread_sync(parsec_comm_engine_t *ce)
{
    (void) ce;
    MPI_Barrier(parsec_ce_mpi_comm);
    return 0;
}

/* The upper layer will query the bottom layer before pushing
 * additional one-sided messages.
 */
int
mpi_no_thread_can_push_more(parsec_comm_engine_t *ce)
{
    (void) ce;
#if 0
    /* Here we first push pending work before we decide and let the
     * upper layer know if they should push more work or not
     */
    /* Push saved requests first */
    while(mpi_funnelled_last_active_req < current_size_of_total_reqs &&
          !parsec_list_nolock_is_empty(&mpi_funnelled_dynamic_req_fifo)) {
        assert(mpi_funnelled_last_active_req < current_size_of_total_reqs);
        mpi_no_thread_progress_saved_req(ce);
    }
#endif

    /* Do we have room to post more requests? */
    return mpi_funnelled_last_active_req < current_size_of_total_reqs;
}

/* the kind of a dynamic request, for parsec_mpi_funnelled_summary */
static const char *mpi_funnelled_req_kind(const mpi_funnelled_callback_t *cb)
{
    switch (cb->type) {
    case MPI_FUNNELLED_TYPE_SENDAM: return "am-send";
    case MPI_FUNNELLED_TYPE_ONESIDED_MIMIC_AM: return "get-reply";
    case MPI_FUNNELLED_TYPE_ONESIDED: return cb->is_dynamic_recv ? "get-recv" : "put-send";
    default: return "other";
    }
}

static size_t mpi_funnelled_req_describe(char *buf, size_t len, const mpi_funnelled_callback_t *cb)
{
    int remote = cb->type == MPI_FUNNELLED_TYPE_SENDAM ? cb->cb_type.sendam.remote : cb->onesided.remote;
    int tag = cb->type == MPI_FUNNELLED_TYPE_SENDAM ? (int)cb->cb_type.sendam.tag : cb->onesided.tag;
    long size = cb->type == MPI_FUNNELLED_TYPE_SENDAM ? (long)cb->cb_type.sendam.size : (long)cb->onesided.size;
    int n = snprintf(buf, len, "%s peer %d tag %d size %ld", mpi_funnelled_req_kind(cb), remote, tag, size);
    return n < 0 ? 0 : ((size_t)n >= len ? len - 1 : (size_t)n);
}

/**
 * A summary of the state of the comm engine into buf (for hang reports): the active dynamic
 * requests, the requests waiting for a slot, and the steps of the GETs so far.
 * Reads the request arrays under their lock; the comm thread may be in MPI meanwhile.
 */
size_t parsec_mpi_funnelled_summary(char *buf, size_t len)
{
    size_t pos = 0;
#define SUMMARY_PRINT(...) do { if (pos < len) { int _n = snprintf(buf + pos, len - pos, __VA_ARGS__); \
                                if (_n > 0) pos += ((size_t)_n < len - pos) ? (size_t)_n : len - pos - 1; } } while (0)
    if (NULL == buf || 0 == len) return 0;
    buf[0] = '\0';
    pthread_mutex_lock(&array_of_requests_mtx);
    int first = mpi_funnelled_first_dynamic_req, last = mpi_funnelled_last_active_req;
    SUMMARY_PRINT("comm: active dynamic requests %d (positions %d..%d of %d), gets in the array %d/%d, payload sends %d/%d\n",
                  last - first, first, last, current_size_of_total_reqs,
                  (int)mpi_funnelled_num_recv_req_in_arr, MAX_NUM_RECV_REQ_IN_ARRAY,
                  (int)mpi_funnelled_num_send_req_in_arr, MAX_NUM_SEND_REQ_IN_ARRAY);
    SUMMARY_PRINT("comm: gets queued %lu posted %lu done %lu; replies to gets queued %lu posted %lu done %lu\n",
                  (unsigned long)mpi_funnelled_gets_queued, (unsigned long)mpi_funnelled_gets_posted,
                  (unsigned long)mpi_funnelled_gets_done, (unsigned long)mpi_funnelled_replies_queued,
                  (unsigned long)mpi_funnelled_replies_posted, (unsigned long)mpi_funnelled_replies_done);
    for (int i = first; i < last; i++) {
        mpi_funnelled_callback_t *cb = array_of_callbacks[i];
        SUMMARY_PRINT("  active [%d] ", i);
        if (pos < len) pos += mpi_funnelled_req_describe(buf + pos, len - pos, cb);
        SUMMARY_PRINT(" request %s\n", MPI_REQUEST_NULL == array_of_requests[i] ? "null" : "set");
    }
    parsec_list_t *fifos[3] = { &mpi_funnelled_dynamic_recvreq_fifo, &mpi_funnelled_dynamic_sendreq_fifo,
                                &mpi_funnelled_dynamic_sendamreq_fifo };
    const char *names[3] = { "gets", "payload sends", "AMs" };
    for (int f = 0; f < 3; f++) {
        int n = 0;
        PARSEC_LIST_NOLOCK_ITERATOR(fifos[f], it, {
            mpi_funnelled_dynamic_req_t *item = (mpi_funnelled_dynamic_req_t *)it;
            if (n < 32) {
                SUMMARY_PRINT("  waiting %s: ", names[f]);
                if (pos < len) pos += mpi_funnelled_req_describe(buf + pos, len - pos, &item->cb);
                SUMMARY_PRINT(" post_isend %d post_irecv %d\n", item->post_isend, item->post_irecv);
            }
            n++;
        });
        if (n > 0) SUMMARY_PRINT("  waiting %s: %d in all\n", names[f], n);
    }
    pthread_mutex_unlock(&array_of_requests_mtx);
#undef SUMMARY_PRINT
    return pos;
}
