// SPDX-License-Identifier: MIT

#pragma once

// The Metalium graph compiler recognises graph nodes so we can dispatch to custom implementations
// or mess with the graph that GGML won't allow us to per the programming contract. This also **should**
// as in I haven't wrote it, use to decide which tensors should live on SRAM and how sharding is applied
#include <any>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ggml.h"
#include "admission.hpp"
#include "config.hpp"

struct ggml_cgraph;
struct ggml_backend_metalium_context;
struct ggml_metalium_moe_ffn;

// Why the device does not run a matched MoE FFN as moe_compute (moe_compute.hpp), or nullptr; unset, every site keeps
// its per-op nodes.
using ggml_metalium_moe_compute_device_check = std::function<const char *(const ggml_metalium_moe_ffn &)>;

// The MoE switches the compiler and the backend's support predicates both read, each read once: unset takes the device's
// verdict of the path, 1 runs it whatever the verdict, 0 keeps the per-op nodes.
ggml_metalium_arch_switch metalium_topk_moe_switch();         // GGML_METALIUM_TOPK_MOE: the router as one program
ggml_metalium_arch_switch metalium_moe_glu_groups_switch();   // GGML_METALIUM_MOE_GLU_GROUPS: the GLU on the groups' tiles
ggml_metalium_arch_switch metalium_moe_combine_switch();      // GGML_METALIUM_MOE_COMBINE: the weighted slot sum
ggml_metalium_arch_switch metalium_moe_combine_rows_switch(); // GGML_METALIUM_MOE_COMBINE_ROWS: the sum over rows in pair order
// GGML_METALIUM_ATTN_HEADS_KV, read by the compiler and the KV cache writer: unset takes the device's verdict of the
// attn_heads_kv path, 1 holds a K RoPE written into a KV cache head-major for the paired writer, 0 keeps it token-major.
ggml_metalium_arch_switch metalium_attn_heads_kv_switch();

class MetaliumLowering;

// What the fused SSM_SCAN pattern reads of the device (compute-policy.hpp, ggml_metalium_plan_ssm_scan_fused): whether
// GGML_METALIUM_SSM_SCAN_FUSED and GGML_METALIUM_SSM_SCAN run the fused lowering there, whether
// GGML_METALIUM_SSM_SCAN_FUSED_LOOP runs its token loop, the L1 one core may take, the cores of the compute grid, and
// whether a recurrent store's root is held there as its row fold, given its uses in the split (adopted, or adopted at
// the split's graph entry). A compiler built without them never plans it.
struct MetaliumSsmScanFusedFacts {
    bool switched_on = false;
    bool loop_on = false;
    uint64_t l1_budget_bytes = 0;
    uint32_t cores = 0;
    std::function<bool(const ggml_tensor *, const std::vector<const ggml_tensor *> &)> store_resident;
    // Whether GGML_METALIUM_SSM_CONV_STEP and the device's ssm_conv_step verdict run the one-token conv window as one
    // program (ssm_conv_step.hpp) over a store held so.
    bool conv_step_on = false;
    // Whether GGML_METALIUM_SSM_SCAN_GATE and the device's ssm_scan_gate verdict take the D skip and the SiLU(z) gate into
    // the one-token fused scan (the gate form) where it runs.
    bool gate_on = false;
};

// What the fused GDN step and layer patterns read of the device (compute-policy.hpp, ggml_metalium_plan_gdn_step_fused
// and ggml_metalium_plan_gdn_layer_fused): whether GGML_METALIUM_GDN_FUSED and GGML_METALIUM_GDN run the fused step
// there, the L1 one core may take, the cores of the compute grid, whether a recurrent store's root is held there as its
// FLOAT32 row fold given its uses in the split (as for the SSM_SCAN), whether GGML_METALIUM_GDN_FUSED_LAYER runs the
// fused layer over it, the kernel config buffer of one core and the bytes of it the layer program takes at a geometry
// and output gate (head width, value heads, key heads, the unary op on z; asked once a layer has matched, unchecked where
// unset), and the most tokens the layer runs one at a time. A compiler built without them never plans either.
struct MetaliumGdnStepFusedFacts {
    bool switched_on = false;
    uint64_t l1_budget_bytes = 0;
    uint32_t cores = 0;
    std::function<bool(const ggml_tensor *, const std::vector<const ggml_tensor *> &)> store_resident;
    bool layer_switched_on = false;
    uint64_t kernel_config_bytes = UINT64_MAX;
    std::function<uint64_t(uint32_t, uint32_t, uint32_t, ggml_unary_op)> layer_program_bytes = {};
    int64_t layer_tokens = 1;
    bool layer_loop = false;   // GGML_METALIUM_GDN_FUSED_LAYER_LOOP
    // the gdn_snapshot_rows path (GGML_METALIUM_GDN_SNAPSHOT_ROWS) where a snapshot-form layer runs, marking it taken; unset, never
    std::function<bool()> snapshot_rows = {};
    // the gdn_slot_copies path (GGML_METALIUM_GDN_SLOT_COPIES): whether the snapshot form also takes conv windows written as
    // one CPY per rollback slot, marking it taken when `take`; unset, never
    std::function<bool(bool take)> slot_copies = {};
    // Whether GGML_METALIUM_GDN_PREFILL_ROWS and the device's gdn_prefill_rows verdict run the multi-token conv and GDN
    // core token-major (ssm_conv_rows, gdn_chunk_rows), and the cores one chunked call spreads its heads over.
    bool prefill_rows_on = false;
    uint32_t head_cores = 0;
    // Whether GGML_METALIUM_GDN_HEADS_NORM and the device's gdn_heads_norm verdict keep that core's output head-major into
    // its gated norm.
    bool heads_norm_on = false;
    // Whether GGML_METALIUM_GDN_HEADS_SIGMOID_GATE and the device's gdn_heads_sigmoid_gate verdict also take a gated norm
    // whose gate is SIGMOID or whose z is a contiguous VIEW of the same elements.
    bool heads_gate_forms_on = false;
    // Whether GGML_METALIUM_GDN_KDA_STEP and the device's gdn_kda_step verdict let the one-token fused step take the
    // per-key-column (KDA) gate.
    bool kda_step_on = false;
};

// The lowerings a device runs, in registration order: chosen once at device open from its admission and device facts.
// supports_op asks it which nodes have a custom lowering; every backend's MetaliumGraphCompiler on the device plans and
// lowers with it. It holds no per-graph state.
class MetaliumLoweringSet {
public:
    // null admission: every gated fusion is refused (fusion_lowerings_extended)
    explicit MetaliumLoweringSet(const ggml_metalium_admission * admission = nullptr,
                                 MetaliumSsmScanFusedFacts ssm_scan_fused = {},
                                 MetaliumGdnStepFusedFacts gdn_step_fused = {},
                                 ggml_metalium_moe_compute_device_check moe_compute_device = {});
    ~MetaliumLoweringSet();
    MetaliumLoweringSet(const MetaliumLoweringSet &) = delete;
    MetaliumLoweringSet & operator=(const MetaliumLoweringSet &) = delete;

    const MetaliumLowering * findLowering(const ggml_tensor * node) const;
    bool hasLowering(const ggml_tensor * node) const;
    const char * loweringName(const ggml_tensor * node) const;

    const std::vector<std::unique_ptr<MetaliumLowering>> & lowerings() const { return lowerings_; }
    const ggml_metalium_admission * admission() const { return admission_; }
    // The device's moe_compute check the planner consults for a matched MoE FFN (moe_compute.hpp); empty refuses every site.
    const ggml_metalium_moe_compute_device_check & moeComputeDevice() const { return moe_compute_device_; }

private:
    std::vector<std::unique_ptr<MetaliumLowering>> lowerings_;
    const ggml_metalium_admission * admission_ = nullptr;
    ggml_metalium_moe_compute_device_check moe_compute_device_;
};

// What a compiler bound for one fusion lowering in the current graph: each planned root's matched site, and the
// messages the lowering already printed.
class MetaliumFusionSites {
public:
    template <typename Site> void bind(const ggml_tensor * root, Site site) { sites_[root] = std::move(site); }
    template <typename Site> const Site * find(const ggml_tensor * root) const {
        const auto it = sites_.find(root);
        return it == sites_.end() ? nullptr : std::any_cast<Site>(&it->second);
    }
    bool contains(const ggml_tensor * root) const { return sites_.find(root) != sites_.end(); }
    // a node the lowering's binds marked for another lowering of the same graph to read (moe_compute's router ids)
    void mark(const ggml_tensor * node) { marked_.insert(node); }
    bool marked(const ggml_tensor * node) const { return marked_.count(node) != 0; }
    void clear() {
        sites_.clear();
        marked_.clear();
    }
    // true the first time `message` is seen
    bool firstReport(const std::string & message) { return reported_.insert(message).second; }

private:
    std::unordered_map<const ggml_tensor *, std::any> sites_;
    std::unordered_set<const ggml_tensor *> marked_;
    std::unordered_set<std::string> reported_;
};

// The per-backend planner: finds the fusions of each graph with the device's lowering set, caches the plan per graph
// key and lowers nodes. One per backend context.
class MetaliumGraphCompiler {
public:
    explicit MetaliumGraphCompiler(const MetaliumLoweringSet & lowerings);
    ~MetaliumGraphCompiler();

    // Recognise multi-node fusions on this graph and record a plan (which node is a fusion root,
    // which nodes become inert) ONCE per graph, cached on metalium_graph_key, which covers the
    // readers the plan is built from (a split with one more reader outside it is another key and
    // another plan). Cheap on cache hit: it only re-binds the plan's node indices to this pass's node
    // pointers. Call before the graph_compute node loop (the loop only runs on eager / trace-capture
    // passes, not replay).
    // `refresh_stale`: a cached plan made on other stored forms of the weights is built again (true when it was).
    bool analyzeGraph(const ggml_cgraph * cgraph, bool refresh_stale = false);
    double lastBuildPlanUs() const { return last_build_plan_us_; }   // the last analyzeGraph's buildPlan (0: a cached plan)
    // diagnosis: binds `cgraph` anew and aborts if its inert set or planned roots differ from the binding the compiler holds
    void verifyBinding(const ggml_cgraph * cgraph);

    // Reordering invalidates the node indices stored in a cached fusion plan.
    // The caller supplies the key computed before mutation because UID-less
    // graph signatures depend on node order.
    void rebuildAfterNodeReorder(const ggml_cgraph * cgraph, uint64_t previous_key);

    // True for nodes the active plan folded into a fusion root: the compute loop must SKIP them
    // (their work is subsumed by the root and they must not be executed or baked into a trace).
    bool isInert(const ggml_tensor * node) const;

    // The planned fusion root whose lowering writes a folded node's result (topk_moe's weights), or null: the node holds
    // a tensor from the root's run on, so the release schedule and the reorder read it, not through it.
    const ggml_tensor * rootWriter(const ggml_tensor * node) const;
    // The nodes a planned fusion root's lowering reads that no node it folded leads to (the fused GDN layer's snapshot
    // form reads the projection behind the CONCAT it keeps), or null: the release schedule holds them to the root.
    const std::vector<const ggml_tensor *> * rootReads(const ggml_tensor * root) const;

    // True for a MUL_MAT_ID a planned fusion reads as its rows in pair order (moe_combine_rows): the node runs in its
    // place and hands the root those rows instead of its ggml-shaped result (ggml_tensor_extra_metalium::slot_rows).
    bool producesSlotRows(const ggml_tensor * node) const;

    // True for a MUL_MAT_ID a planned moe_glu_groups GLU reads in the groups' order: the node runs in its place and, where
    // it takes the expert-groups form, hands the GLU each call's product tiles (ggml_tensor_extra_metalium::group_rows).
    bool producesGroupRows(const ggml_tensor * node) const;

    // True for a one-token MUL_MAT_ID or ADD_ID a planned moe_slab_decode GLU reads in slab form: the node runs in its place
    // and, where its program writes the slab, holds its product as [1, k, 1, N] (ggml_tensor_extra_metalium::expert_slab).
    bool producesExpertSlab(const ggml_tensor * node) const;

    // The ADD_ID through which a planned moe_glu_groups GLU or moe_combine_rows sum reads a MUL_MAT_ID (moe_groups_bias,
    // moe-groups-bias.hpp), or null: the MUL_MAT_ID adds that bias inside the groups' matmul where it hands its rows on.
    const ggml_tensor * groupsBias(const ggml_tensor * matmul) const;

    // The ADD_ID that alone reads a one-token MUL_MAT_ID as its per-expert bias (moe_decode_bias, moe-decode-bias.hpp), or
    // null: the MUL_MAT_ID may add that bias inside its sparse matmul and the ADD_ID then hands the product on.
    const ggml_tensor * decodeBias(const ggml_tensor * matmul) const;

    // Readers of `tensor` in the whole graph of the analyzed split (the use counts the plan is built from).
    int uses(const ggml_tensor * tensor) const;

    // Readers of `tensor` in the analyzed split, or null.
    const std::vector<ggml_tensor *> * readersOf(const ggml_tensor * tensor) const;

    // Return the production fusion recognizer selected for a planned root.
    // The pointer remains valid for the lifetime of this compiler.
    const char * plannedLoweringName(const ggml_tensor * node) const;

    // The path marks a planned root's bind collected: whether any root of the plan carries `path`, and recording a
    // root's marks (taken only inside a node dispatch, admission.hpp), which tryLowerNode does once the root's lowering ran.
    bool plannedTakes(ggml_metalium_arch_path path) const;
    void recordPlannedTaken(const ggml_tensor * root) const;

    // The sites the named fusion lowering bound in the current graph, or null (a lowering reading another's marks).
    const MetaliumFusionSites * plannedSites(std::string_view lowering_name) const;

    // Lowers a planned fusion root or a node with a single-node lowering; false if neither ran.
    bool tryLowerNode(ggml_backend_metalium_context * ctx, ggml_tensor * node);


private:
    const MetaliumLoweringSet & lowerings_;
    std::unordered_map<const MetaliumLowering *, MetaliumFusionSites> sites_;   // by lowering, for the current graph

    // Structural decision cached per graph key: positions in cgraph->nodes (stable per key).
    struct FusionPlan {
        struct PlannedRoot {
            int root_idx = -1;
            const MetaliumLowering * lowering = nullptr;
        };
        std::vector<PlannedRoot> roots;   // fusion roots, in lowering registration order
        std::vector<int> inert_idx;       // intermediate nodes made dead by a fusion
        std::vector<int> slot_rows_idx;   // MUL_MAT_IDs a fusion reads as rows in pair order
        std::vector<int> group_rows_idx;  // MUL_MAT_IDs a fusion reads in the groups' order
        std::vector<int> expert_slab_idx; // MUL_MAT_IDs and ADD_IDs a fusion reads in slab form
        std::vector<std::pair<int, int>> groups_bias_idx;  // (MUL_MAT_ID, its ADD_ID) a fusion reads through (moe_groups_bias)
        std::vector<std::pair<int, int>> root_writes_idx;  // (root, node) a fusion root writes among its folded nodes
        std::vector<std::pair<int, int>> root_reads_idx;   // (root, node) a fusion root reads past its folded nodes
        uint64_t store_generation = 0;    // the weights' stored forms the claims were made on
    };

    // Scan the graph once and record which nodes fuse (roots) and which die (inert), by index.
    FusionPlan buildPlan(const ggml_cgraph * cgraph);
    // Rebind a cached plan's node indices to this pass's live node pointers.
    void bindPlan(const ggml_cgraph * cgraph, const FusionPlan & plan);

    static constexpr size_t MAX_CACHED_PLANS = 256;
    std::unordered_map<uint64_t, FusionPlan> plan_cache_;        // built once per graph key, cleared past the bound
    double last_build_plan_us_ = 0.0;
    // Transient, rebuilt each analyzeGraph for the current graph's live node pointers.
    std::unordered_set<const ggml_tensor *>                 inert_;
    std::unordered_set<const ggml_tensor *>                 slot_rows_;
    std::unordered_set<const ggml_tensor *>                 group_rows_;
    std::unordered_set<const ggml_tensor *>                 expert_slab_;
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> groups_bias_;  // MUL_MAT_ID -> its ADD_ID
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> root_writes_;   // folded node -> the root writing it
    std::unordered_map<const ggml_tensor *, std::vector<const ggml_tensor *>> root_reads_;
    std::unordered_map<const ggml_tensor *, int>            uses_; // graph use-counts (view-chain privacy)
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> readers_; // this split's readers per tensor
    std::unordered_map<const ggml_tensor *, const MetaliumLowering *> planned_roots_;
    // the path marks a root's bind collected, recorded when the root is lowered (admission.hpp ggml_metalium_taken_context)
    std::unordered_map<const ggml_tensor *, std::vector<ggml_metalium_arch_path>> planned_taken_;
};
