// SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
// SPDX-License-Identifier: AGPL-3.0-only
// Maximum-weight closure by lock-free parallel push-relabel on the GPU
// (Hong's algorithm), on Picard's network. Loaded with ctypes by
// bz.GPUMaxClosure; built by bz._load_closure_gpu with nvcc.
//
// Nodes 0..n-1. Requirement arc a = (tail, head): tail in the closure needs
// head in it, capacity infinite. Source and sink arcs aren't stored: they are
// the per-node initial excess (w+, the source arcs saturated at the start)
// and sink residual rt (w-). Only phase 1 is run (a maximum preflow): the
// nodes that can't reach the sink in the residual graph are a minimum cut's
// source side, which is the maximum closure. Closed automatically: a
// requirement arc's residual is infinite, so if its tail can't reach the
// sink then neither can its head.
//
// Residuals: forward along an arc is infinite; backward (head -> tail) is the
// arc's flow f[a]. Only the tail ever increases f[a] and only the head ever
// decreases it, so f[a] never goes negative under concurrent pushes. Excess
// is changed with atomics; a node's own rt and label only by itself.

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

typedef long long i64;

struct Graph {
    int n, m;
    int *out_ptr, *out_adj, *out_arc;  // arcs by tail: neighbour = head
    int *in_ptr, *in_adj, *in_arc;     // arcs by head: neighbour = tail
    i64 *f, *e, *rt;
    i64 *cap_neg;  // sink capacities of the last solve (warm start)
    i64 *tmp;      // new source capacities, during a warm start
    int have_state;
    int *d;
    int *flag;   // device scratch: [0] active count, [1] BFS changed
    int *h_flag;
    i64 *h_buf;
    int cycles;  // push/relabel sweeps per kernel launch
    int relabel_every;
    long long stats[7];  // launches, global relabels, BFS levels, repair launches,
                         // then microseconds in push/relabel, global relabel, repair
    cudaEvent_t ev0, ev1;
};

#define CK(x) do { if ((x) != cudaSuccess) return 0; } while (0)

// Sweeps every node, active or not. Sweeping only a list of the active nodes,
// collected before each launch, was tried: each launch got ~3x cheaper, but
// nodes activated during a launch then wait for the next, so it took about
// twice the launches and relabels and was no faster on zuck_large at any
// setting tried (2-16 sweeps per launch, a relabel every 32-256 launches).
__global__ void k_push_relabel(int n, int cycles, const int *out_ptr, const int *out_adj,
                               const int *out_arc, const int *in_ptr, const int *in_adj,
                               const int *in_arc, i64 *f, i64 *e, i64 *rt, int *d, int *active) {
    int N = n + 2;
    int stride = blockDim.x * gridDim.x;
    for (int c = 0; c < cycles; c++) {
        for (int u = blockIdx.x * blockDim.x + threadIdx.x; u < n; u += stride) {
            int du = d[u];
            i64 eu = e[u];
            if (eu <= 0 || du >= N) continue;
            // Lowest-labelled residual neighbour. -1 = sink (label 0).
            int best = -2, bestArc = -1, dmin = 0x7fffffff;
            bool forward = true;
            if (rt[u] > 0) { best = -1; dmin = 0; }
            if (dmin > 0) {
                for (int k = out_ptr[u]; k < out_ptr[u + 1]; k++) {
                    int v = out_adj[k], dv = d[v];
                    if (dv < dmin) { dmin = dv; best = v; bestArc = out_arc[k]; forward = true; }
                }
                for (int k = in_ptr[u]; k < in_ptr[u + 1]; k++) {
                    int a = in_arc[k];
                    if (f[a] <= 0) continue;
                    int v = in_adj[k], dv = d[v];
                    if (dv < dmin) { dmin = dv; best = v; bestArc = a; forward = false; }
                }
            }
            if (best == -2) { d[u] = N; continue; }
            if (du > dmin) {
                if (best == -1) {
                    i64 delta = eu < rt[u] ? eu : rt[u];
                    rt[u] -= delta;
                    atomicAdd((unsigned long long *)&e[u], (unsigned long long)(-delta));
                } else if (forward) {
                    atomicAdd((unsigned long long *)&f[bestArc], (unsigned long long)eu);
                    atomicAdd((unsigned long long *)&e[u], (unsigned long long)(-eu));
                    atomicAdd((unsigned long long *)&e[best], (unsigned long long)eu);
                } else {
                    i64 fa = f[bestArc];
                    i64 delta = eu < fa ? eu : fa;
                    atomicAdd((unsigned long long *)&f[bestArc], (unsigned long long)(-delta));
                    atomicAdd((unsigned long long *)&e[u], (unsigned long long)(-delta));
                    atomicAdd((unsigned long long *)&e[best], (unsigned long long)delta);
                }
            } else {
                d[u] = dmin + 1 < N ? dmin + 1 : N;
            }
            if (c == cycles - 1) atomicAdd(active, 1);
        }
        __syncthreads();  // only orders a block; correctness doesn't need more
    }
}

__global__ void k_bfs_init(int n, const i64 *rt, int *d) {
    int N = n + 2;
    for (int u = blockIdx.x * blockDim.x + threadIdx.x; u < n; u += blockDim.x * gridDim.x)
        d[u] = rt[u] > 0 ? 1 : N;
}

// Level `level`: every node x at it labels its residual predecessors u
// (u -> x residual: arc u->x, or arc x->u with flow) as level + 1. Scans
// every node each level: a frontier queue was tried and was slower (the
// levels are bound by their arc reads, and the queue adds atomics).
__global__ void k_bfs_step(int n, int level, const int *out_ptr, const int *out_adj,
                           const int *out_arc, const int *in_ptr, const int *in_adj,
                           const i64 *f, int *d, int *changed) {
    int N = n + 2;
    for (int x = blockIdx.x * blockDim.x + threadIdx.x; x < n; x += blockDim.x * gridDim.x) {
        if (d[x] != level) continue;
        for (int k = in_ptr[x]; k < in_ptr[x + 1]; k++) {
            int u = in_adj[k];
            if (d[u] == N) { d[u] = level + 1; *changed = 1; }
        }
        for (int k = out_ptr[x]; k < out_ptr[x + 1]; k++) {
            int v = out_adj[k];
            if (f[out_arc[k]] > 0 && d[v] == N) { d[v] = level + 1; *changed = 1; }
        }
    }
}

__global__ void k_count_active(int n, const i64 *e, const int *d, int *active) {
    int N = n + 2;
    for (int u = blockIdx.x * blockDim.x + threadIdx.x; u < n; u += blockDim.x * gridDim.x)
        if (e[u] > 0 && d[u] < N) atomicAdd(active, 1);
}

// Warm start. Keeps the arc flows; clips each node's sink flow to its new
// sink capacity, saturates the new source arcs, and sets excess = inflow -
// outflow, which may be negative (a deficit).
__global__ void k_warm_init(int n, const int *out_ptr, const int *out_arc, const int *in_ptr,
                            const int *in_arc, const i64 *f, const i64 *pos, const i64 *neg,
                            i64 *cap_neg, i64 *rt, i64 *e) {
    for (int u = blockIdx.x * blockDim.x + threadIdx.x; u < n; u += blockDim.x * gridDim.x) {
        i64 t = cap_neg[u] - rt[u];
        if (t > neg[u]) t = neg[u];
        rt[u] = neg[u] - t;
        cap_neg[u] = neg[u];
        i64 x = pos[u] - t;
        for (int k = in_ptr[u]; k < in_ptr[u + 1]; k++) x += f[in_arc[k]];
        for (int k = out_ptr[u]; k < out_ptr[u + 1]; k++) x -= f[out_arc[k]];
        e[u] = x;
    }
}

// Deficit repair: a node with negative excess sends less to the sink, then
// cancels flow on its out-arcs, moving the deficit to their heads. Only the
// tail decreases an arc's flow here (no pushes run meanwhile), so flows stay
// nonnegative. Every flow path ends at the sink, so the deficits end there.
__global__ void k_repair(int n, const int *out_ptr, const int *out_arc, const int *out_adj,
                         i64 *f, i64 *cap_neg, i64 *rt, i64 *e, int *count) {
    for (int u = blockIdx.x * blockDim.x + threadIdx.x; u < n; u += blockDim.x * gridDim.x) {
        i64 need = -e[u];
        if (need <= 0) continue;
        i64 t = cap_neg[u] - rt[u];
        i64 got = need < t ? need : t;
        rt[u] += got;
        i64 left = need - got;
        for (int k = out_ptr[u]; k < out_ptr[u + 1] && left > 0; k++) {
            int a = out_arc[k];
            i64 fa = f[a];
            if (fa <= 0) continue;
            i64 delta = left < fa ? left : fa;
            f[a] = fa - delta;
            left -= delta;
            atomicAdd((unsigned long long *)&e[out_adj[k]], (unsigned long long)(-delta));
        }
        atomicAdd((unsigned long long *)&e[u], (unsigned long long)(need - left));
        atomicAdd(count, 1);
    }
}

static int grid_for(int n) {
    int g = (n + 255) / 256;
    return g < 4096 ? (g > 0 ? g : 1) : 4096;
}

static float elapsed_ms(Graph *g) {
    float ms = 0;
    cudaEventRecord(g->ev1);
    cudaEventSynchronize(g->ev1);
    cudaEventElapsedTime(&ms, g->ev0, g->ev1);
    return ms;
}

static int global_relabel(Graph *g) {
    int n = g->n, G = grid_for(n);
    cudaEventRecord(g->ev0);
    k_bfs_init<<<G, 256>>>(n, g->rt, g->d);
    for (int level = 1;; level++) {
        CK(cudaMemsetAsync(g->flag + 1, 0, sizeof(int)));
        k_bfs_step<<<G, 256>>>(n, level, g->out_ptr, g->out_adj, g->out_arc, g->in_ptr,
                               g->in_adj, g->f, g->d, g->flag + 1);
        g->stats[2]++;
        // Check for an empty frontier only every 16 levels: each check syncs.
        if (level % 16 == 0) {
            CK(cudaMemcpy(g->h_flag, g->flag + 1, sizeof(int), cudaMemcpyDeviceToHost));
            if (!*g->h_flag) break;
        }
        if (level > n + 2) break;
    }
    g->stats[1]++;
    g->stats[5] += (long long)(1000 * elapsed_ms(g));
    return 1;
}

extern "C" {

// arcs: tails[m], heads[m] (host). Returns NULL on failure.
void *gpu_create(int n, long long m, const int *tails, const int *heads) {
    Graph *g = (Graph *)calloc(1, sizeof(Graph));
    g->n = n; g->m = (int)m;
    g->cycles = 16; g->relabel_every = 32;
    int *cnt = (int *)calloc(n + 1, sizeof(int));
    int *out_ptr = (int *)malloc((n + 1) * sizeof(int)), *in_ptr = (int *)malloc((n + 1) * sizeof(int));
    int *out_adj = (int *)malloc(m * sizeof(int)), *out_arc = (int *)malloc(m * sizeof(int));
    int *in_adj = (int *)malloc(m * sizeof(int)), *in_arc = (int *)malloc(m * sizeof(int));
    for (long long a = 0; a < m; a++) cnt[tails[a] + 1]++;
    for (int u = 0; u < n; u++) cnt[u + 1] += cnt[u];
    for (int u = 0; u <= n; u++) out_ptr[u] = cnt[u];
    for (long long a = 0; a < m; a++) { int p = cnt[tails[a]]++; out_adj[p] = heads[a]; out_arc[p] = (int)a; }
    for (int u = 0; u <= n; u++) cnt[u] = 0;
    for (long long a = 0; a < m; a++) cnt[heads[a] + 1]++;
    for (int u = 0; u < n; u++) cnt[u + 1] += cnt[u];
    for (int u = 0; u <= n; u++) in_ptr[u] = cnt[u];
    for (long long a = 0; a < m; a++) { int p = cnt[heads[a]]++; in_adj[p] = tails[a]; in_arc[p] = (int)a; }
    free(cnt);
    int ok = 1;
#define AL(p, bytes) ok = ok && cudaMalloc((void **)&(p), (bytes)) == cudaSuccess
    AL(g->out_ptr, (n + 1) * sizeof(int)); AL(g->in_ptr, (n + 1) * sizeof(int));
    AL(g->out_adj, m * sizeof(int) + 4); AL(g->out_arc, m * sizeof(int) + 4);
    AL(g->in_adj, m * sizeof(int) + 4); AL(g->in_arc, m * sizeof(int) + 4);
    AL(g->f, m * sizeof(i64) + 8); AL(g->e, n * sizeof(i64)); AL(g->rt, n * sizeof(i64));
    AL(g->d, n * sizeof(int)); AL(g->cap_neg, n * sizeof(i64)); AL(g->tmp, n * sizeof(i64)); AL(g->flag, 2 * sizeof(int));
    ok = ok && cudaMallocHost((void **)&g->h_flag, sizeof(int)) == cudaSuccess;
    ok = ok && cudaMallocHost((void **)&g->h_buf, (size_t)n * sizeof(i64)) == cudaSuccess;
    if (ok) {
        cudaMemcpy(g->out_ptr, out_ptr, (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(g->in_ptr, in_ptr, (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(g->out_adj, out_adj, m * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(g->out_arc, out_arc, m * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(g->in_adj, in_adj, m * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(g->in_arc, in_arc, m * sizeof(int), cudaMemcpyHostToDevice);
        ok = cudaDeviceSynchronize() == cudaSuccess;
        ok = ok && cudaEventCreate(&g->ev0) == cudaSuccess && cudaEventCreate(&g->ev1) == cudaSuccess;
    }
    free(out_ptr); free(in_ptr); free(out_adj); free(out_arc); free(in_adj); free(in_arc);
    if (!ok) return NULL;  // leaks device memory on failure; the process is expected to give up
    return g;
}

void gpu_set_params(void *h, int cycles, int relabel_every) {
    Graph *g = (Graph *)h;
    g->cycles = cycles; g->relabel_every = relabel_every;
}

// w_pos[n], w_neg[n]: source and sink capacities (host, int64). Writes
// closure[n] (1 = in the closure) and returns the cut (max preflow value),
// or -1 on a CUDA error.
// warm: start from the last solve's flows (same capacity scale assumed).
long long gpu_solve(void *h, const long long *w_pos, const long long *w_neg, int warm,
                    char *closure, long long *stats) {
    Graph *g = (Graph *)h;
    int n = g->n, G = grid_for(n), N = n + 2;
    for (int i = 0; i < 7; i++) g->stats[i] = 0;
    if (warm && g->have_state) {
        CK(cudaMemcpy(g->tmp, w_pos, n * sizeof(i64), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g->e, w_neg, n * sizeof(i64), cudaMemcpyHostToDevice));  // e as scratch
        k_warm_init<<<G, 256>>>(n, g->out_ptr, g->out_arc, g->in_ptr, g->in_arc, g->f, g->tmp,
                                g->e, g->cap_neg, g->rt, g->e);
        // k_warm_init reads neg[u] (= e[u]) before writing e[u]: same thread, fine.
        cudaEventRecord(g->ev0);
        for (;;) {
            CK(cudaMemsetAsync(g->flag, 0, sizeof(int)));
            k_repair<<<G, 256>>>(n, g->out_ptr, g->out_arc, g->out_adj, g->f, g->cap_neg, g->rt,
                                 g->e, g->flag);
            g->stats[3]++;
            CK(cudaMemcpy(g->h_flag, g->flag, sizeof(int), cudaMemcpyDeviceToHost));
            if (*g->h_flag == 0) break;
        }
        g->stats[6] += (long long)(1000 * elapsed_ms(g));
    } else {
        CK(cudaMemcpy(g->e, w_pos, n * sizeof(i64), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g->rt, w_neg, n * sizeof(i64), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g->cap_neg, w_neg, n * sizeof(i64), cudaMemcpyHostToDevice));
        CK(cudaMemset(g->f, 0, (size_t)g->m * sizeof(i64)));
    }
    g->have_state = 1;
    if (!global_relabel(g)) return -1;
    for (int round = 0;; round++) {
        cudaEventRecord(g->ev0);
        for (int r = 0; r < g->relabel_every; r++) {
            CK(cudaMemsetAsync(g->flag, 0, sizeof(int)));
            k_push_relabel<<<G, 256>>>(n, g->cycles, g->out_ptr, g->out_adj, g->out_arc,
                                       g->in_ptr, g->in_adj, g->in_arc, g->f, g->e, g->rt, g->d,
                                       g->flag);
            g->stats[0]++;
        }
        g->stats[4] += (long long)(1000 * elapsed_ms(g));
        if (!global_relabel(g)) return -1;
        CK(cudaMemsetAsync(g->flag, 0, sizeof(int)));
        k_count_active<<<G, 256>>>(n, g->e, g->d, g->flag);
        CK(cudaMemcpy(g->h_flag, g->flag, sizeof(int), cudaMemcpyDeviceToHost));
        if (*g->h_flag == 0) break;
    }
    // Closure: nodes the final global relabel couldn't reach (label N).
    int *hd = (int *)g->h_buf;
    CK(cudaMemcpy(hd, g->d, n * sizeof(int), cudaMemcpyDeviceToHost));
    for (int u = 0; u < n; u++) closure[u] = hd[u] >= N;
    CK(cudaMemcpy(g->h_buf, g->rt, n * sizeof(i64), cudaMemcpyDeviceToHost));
    long long cut = 0;
    for (int u = 0; u < n; u++) cut += w_neg[u] - g->h_buf[u];
    for (int i = 0; i < 7; i++) stats[i] = g->stats[i];
    return cut;
}

// Free and total device memory in bytes; returns 0 on a CUDA error.
int gpu_mem_info(long long *free_bytes, long long *total_bytes) {
    size_t f, t;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) return 0;
    *free_bytes = (long long)f; *total_bytes = (long long)t;
    return 1;
}

void gpu_free(void *h) {
    Graph *g = (Graph *)h;
    if (!g) return;
    cudaFree(g->out_ptr); cudaFree(g->in_ptr); cudaFree(g->out_adj); cudaFree(g->out_arc);
    cudaFree(g->in_adj); cudaFree(g->in_arc); cudaFree(g->f); cudaFree(g->e); cudaFree(g->rt);
    cudaFree(g->d); cudaFree(g->cap_neg); cudaFree(g->tmp);
    cudaEventDestroy(g->ev0); cudaEventDestroy(g->ev1); cudaFree(g->flag); cudaFreeHost(g->h_flag); cudaFreeHost(g->h_buf);
    free(g);
}

}  // extern "C"
