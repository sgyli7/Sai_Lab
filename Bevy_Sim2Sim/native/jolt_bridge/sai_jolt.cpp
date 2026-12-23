// Sai_Labs C++ Jolt 5.6.0 Multi-World Physics Bridge
// Zero global physics singletons — all worlds, shapes, and articulations are independent handles.
#define SAI_JOLT_BUILDING_DLL

#include "sai_jolt.h"

#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Body/BodyLockInterface.h>
#include <Jolt/Physics/Body/BodyLockMulti.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/GroupFilterTable.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/EmptyShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/PointConstraint.h>
#include <Jolt/Physics/Constraints/FixedConstraint.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

using namespace JPH;

namespace {

#ifdef JPH_ENABLE_ASSERTS
bool sai_jolt_assert_failed(const char *inExpression, const char *inMessage, const char *inFile, uint inLine) {
    std::fprintf(stderr, "[JPH_ASSERT] %s:%u: (%s) %s\n",
                 inFile ? inFile : "?", inLine,
                 inExpression ? inExpression : "?",
                 inMessage ? inMessage : "");
    std::fflush(stderr);
    return true;
}
#endif

// One-time process-level Jolt RTTI/allocator initialization (no global PhysicsSystem!)
std::once_flag g_jolt_rtti_once;

void ensure_jolt_rtti() {
    std::call_once(g_jolt_rtti_once, []() {
        RegisterDefaultAllocator();
#ifdef JPH_ENABLE_ASSERTS
        AssertFailed = sai_jolt_assert_failed;
#endif
        if (Factory::sInstance == nullptr) {
            Factory::sInstance = new Factory();
        }
        RegisterTypes();
    });
}

constexpr float kPi = 3.14159265358979323846f;

inline float wrap_pi(float a) {
    while (a > kPi) a -= 2.0f * kPi;
    while (a < -kPi) a += 2.0f * kPi;
    return a;
}

inline Vec3 to_vec3(const float v[3]) {
    return Vec3(v[0], v[1], v[2]);
}

inline RVec3 to_rvec3(const double v[3]) {
    return RVec3(Real(v[0]), Real(v[1]), Real(v[2]));
}

inline Quat to_quat(const float q[4]) {
    Quat out(q[0], q[1], q[2], q[3]);
    float len_sq = out.LengthSq();
    if (len_sq < 1.0e-12f || !std::isfinite(len_sq)) {
        return Quat::sIdentity();
    }
    return out.Normalized();
}

inline void store_rvec3(RVec3Arg v, double out[3]) {
    out[0] = double(v.GetX());
    out[1] = double(v.GetY());
    out[2] = double(v.GetZ());
}

inline void store_vec3(Vec3Arg v, float out[3]) {
    out[0] = v.GetX();
    out[1] = v.GetY();
    out[2] = v.GetZ();
}

inline void store_quat(QuatArg q, float out[4]) {
    out[0] = q.GetX();
    out[1] = q.GetY();
    out[2] = q.GetZ();
    out[3] = q.GetW();
}

// Compute a unit vector perpendicular to a normalized axis (deterministic across calls)
inline Vec3 normalized_perpendicular(Vec3Arg axis) {
    Vec3 ref = (std::abs(axis.GetX()) < 0.9f) ? Vec3::sAxisX() : Vec3::sAxisY();
    return axis.Cross(ref).Normalized();
}

// High-precision Jacobi 3x3 symmetric eigendecomposition for inertia flooring & exact MassProperties.
// Ensures no tiny link (e.g. beak_coupler_link ~1e-7) triggers Jolt's Vec3::IsNearZero() 1m-sphere fallback.
void build_floored_inertia_mass_properties(
    float mass_kg,
    const float inertia_3x3[9],
    float min_principal,
    MassProperties &out_mp)
{
    double a[3][3] = {
        { inertia_3x3[0], 0.5 * (double(inertia_3x3[1]) + double(inertia_3x3[3])), 0.5 * (double(inertia_3x3[2]) + double(inertia_3x3[6])) },
        { 0.5 * (double(inertia_3x3[1]) + double(inertia_3x3[3])), inertia_3x3[4], 0.5 * (double(inertia_3x3[5]) + double(inertia_3x3[7])) },
        { 0.5 * (double(inertia_3x3[2]) + double(inertia_3x3[6])), 0.5 * (double(inertia_3x3[5]) + double(inertia_3x3[7])), inertia_3x3[8] }
    };
    double v[3][3] = {
        { 1.0, 0.0, 0.0 },
        { 0.0, 1.0, 0.0 },
        { 0.0, 0.0, 1.0 }
    };

    const int pairs[3][2] = { {0, 1}, {0, 2}, {1, 2} };
    for (int sweep = 0; sweep < 32; ++sweep) {
        double max_off = std::max({ std::abs(a[0][1]), std::abs(a[0][2]), std::abs(a[1][2]) });
        if (max_off < 1.0e-18) break;
        for (int idx = 0; idx < 3; ++idx) {
            int p = pairs[idx][0];
            int q = pairs[idx][1];
            double apq = a[p][q];
            if (std::abs(apq) < 1.0e-20) continue;
            double tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
            double c = 1.0 / std::sqrt(1.0 + t * t);
            double s = t * c;

            double app = a[p][p] - t * apq;
            double aqq = a[q][q] + t * apq;
            a[p][p] = app;
            a[q][q] = aqq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            for (int k = 0; k < 3; ++k) {
                if (k != p && k != q) {
                    double akp = a[k][p];
                    double akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[p][k] = a[k][p];
                    a[k][q] = s * akp + c * akq;
                    a[q][k] = a[k][q];
                }
            }
            for (int k = 0; k < 3; ++k) {
                double vkp = v[k][p];
                double vkq = v[k][q];
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }

    double floor_val = std::max(double(min_principal), 1.0e-6);
    double d[3] = {
        std::max(a[0][0], floor_val),
        std::max(a[1][1], floor_val),
        std::max(a[2][2], floor_val)
    };

    // Reconstruct symmetric floored inertia tensor I = V * diag(d) * V^T
    double recon[3][3] = {};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            recon[r][c] = v[r][0] * d[0] * v[c][0]
                        + v[r][1] * d[1] * v[c][1]
                        + v[r][2] * d[2] * v[c][2];
        }
    }

    out_mp.mMass = mass_kg;
    // Jolt Mat44 constructor takes column vectors (col0, col1, col2, col3)
    out_mp.mInertia = Mat44(
        Vec4(float(recon[0][0]), float(recon[1][0]), float(recon[2][0]), 0.0f),
        Vec4(float(recon[0][1]), float(recon[1][1]), float(recon[2][1]), 0.0f),
        Vec4(float(recon[0][2]), float(recon[1][2]), float(recon[2][2]), 0.0f),
        Vec4(0.0f, 0.0f, 0.0f, 1.0f));
}

// =========================================================================
// BroadPhaseLayer & ObjectLayer Filtering (Strict 7-Layer Separation)
// =========================================================================

namespace BPLayers {
    static constexpr BroadPhaseLayer NON_MOVING(0);
    static constexpr BroadPhaseLayer MOVING(1);
    static constexpr uint NUM_LAYERS = 2;
}

class SaiBroadPhaseLayerInterface final : public BroadPhaseLayerInterface {
public:
    SaiBroadPhaseLayerInterface() {
        mMap[SAI_JOLT_LAYER_STATIC_FLOOR]    = BPLayers::NON_MOVING;
        mMap[SAI_JOLT_LAYER_DYNAMIC_TERRAIN] = BPLayers::NON_MOVING;
        mMap[SAI_JOLT_LAYER_OVERHANG]        = BPLayers::NON_MOVING;
        mMap[SAI_JOLT_LAYER_MACRO_VEHICLE]   = BPLayers::MOVING;
        mMap[SAI_JOLT_LAYER_ROBOT]           = BPLayers::MOVING;
        mMap[SAI_JOLT_LAYER_CARGO_PROP]      = BPLayers::MOVING;
        mMap[SAI_JOLT_LAYER_KINEMATIC_PROXY] = BPLayers::MOVING;
    }

    uint GetNumBroadPhaseLayers() const override { return BPLayers::NUM_LAYERS; }

    BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer inLayer) const override {
        if (inLayer < SAI_JOLT_LAYER_COUNT) return mMap[inLayer];
        return BPLayers::MOVING;
    }

#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char *GetBroadPhaseLayerName(BroadPhaseLayer inLayer) const override {
        switch ((BroadPhaseLayer::Type)inLayer) {
        case 0: return "NON_MOVING";
        case 1: return "MOVING";
        default: return "UNKNOWN";
        }
    }
#endif

private:
    BroadPhaseLayer mMap[SAI_JOLT_LAYER_COUNT];
};

class SaiObjectVsBroadPhaseLayerFilter final : public ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(ObjectLayer inLayer1, BroadPhaseLayer inLayer2) const override {
        switch (inLayer1) {
        case SAI_JOLT_LAYER_STATIC_FLOOR:
        case SAI_JOLT_LAYER_DYNAMIC_TERRAIN:
        case SAI_JOLT_LAYER_OVERHANG:
            return inLayer2 == BPLayers::MOVING;
        case SAI_JOLT_LAYER_KINEMATIC_PROXY:
            // Kinematic proxies only collide with moving robot/cargo bodies in World_Micro
            return inLayer2 == BPLayers::MOVING;
        default:
            return true;
        }
    }
};

class SaiObjectLayerPairFilter final : public ObjectLayerPairFilter {
public:
    bool ShouldCollide(ObjectLayer inA, ObjectLayer inB) const override {
        if (inA > inB) std::swap(inA, inB);
        // Non-moving layers (0, 1, 2) never collide with each other
        if (inA <= SAI_JOLT_LAYER_OVERHANG && inB <= SAI_JOLT_LAYER_OVERHANG) {
            return false;
        }
        // Kinematic proxies only interact with ROBOT (4) and CARGO_PROP (5)
        if (inB == SAI_JOLT_LAYER_KINEMATIC_PROXY) {
            return inA == SAI_JOLT_LAYER_ROBOT || inA == SAI_JOLT_LAYER_CARGO_PROP;
        }
        return true;
    }
};

class LayerMaskObjectFilter final : public ObjectLayerFilter {
public:
    explicit LayerMaskObjectFilter(uint32_t mask) : mMask(mask) {}
    bool ShouldCollide(ObjectLayer inLayer) const override {
        return inLayer < 32 && ((mMask & (1u << inLayer)) != 0u);
    }
private:
    uint32_t mMask;
};

class LayerMaskBroadPhaseFilter final : public BroadPhaseLayerFilter {
public:
    explicit LayerMaskBroadPhaseFilter(uint32_t mask) : mMask(mask) {}
    bool ShouldCollide(BroadPhaseLayer inLayer) const override {
        if (inLayer == BPLayers::NON_MOVING) {
            constexpr uint32_t kNonMoving =
                (1u << SAI_JOLT_LAYER_STATIC_FLOOR) |
                (1u << SAI_JOLT_LAYER_DYNAMIC_TERRAIN) |
                (1u << SAI_JOLT_LAYER_OVERHANG);
            return (mMask & kNonMoving) != 0u;
        }
        constexpr uint32_t kMoving =
            (1u << SAI_JOLT_LAYER_MACRO_VEHICLE) |
            (1u << SAI_JOLT_LAYER_ROBOT) |
            (1u << SAI_JOLT_LAYER_CARGO_PROP) |
            (1u << SAI_JOLT_LAYER_KINEMATIC_PROXY);
        return (mMask & kMoving) != 0u;
    }
private:
    uint32_t mMask;
};

// =========================================================================
// Soil Grid Storage (P2-P4)
// =========================================================================

struct SoilGridState {
    bool enabled = false;
    BodyID terrain_body_id = BodyID(); // Invalid => all LAYER_DYNAMIC_TERRAIN bodies
    double origin_x = 0.0;
    double origin_z = 0.0;
    float cell_size = 0.125f;
    uint32_t cells_x = 0;
    uint32_t cells_z = 0;
    std::vector<float> max_pressure_pa;
    std::vector<float> stiffness_pa_per_m;
    std::vector<float> damping_pa_s_per_m;
    float default_max_pressure_pa = FLT_MAX;
    float default_stiffness_pa_per_m = 0.0f;
    float default_damping_pa_s_per_m = 0.0f;
    float default_footprint_area_m2 = 0.0f;

    bool matches_terrain_body(const Body &b) const {
        if (!terrain_body_id.IsInvalid()) {
            return b.GetID() == terrain_body_id;
        }
        return b.GetObjectLayer() == SAI_JOLT_LAYER_DYNAMIC_TERRAIN;
    }

    void sample(double wx, double wz, float &out_pmax, float &out_ks, float &out_cs) const {
        out_pmax = default_max_pressure_pa;
        out_ks = default_stiffness_pa_per_m;
        out_cs = default_damping_pa_s_per_m;
        if (cells_x == 0 || cells_z == 0 || cell_size <= 0.0f) return;

        int64_t ix = static_cast<int64_t>(std::floor((wx - origin_x) / double(cell_size)));
        int64_t iz = static_cast<int64_t>(std::floor((wz - origin_z) / double(cell_size)));
        ix = std::clamp<int64_t>(ix, 0, int64_t(cells_x) - 1);
        iz = std::clamp<int64_t>(iz, 0, int64_t(cells_z) - 1);
        size_t idx = size_t(iz) * size_t(cells_x) + size_t(ix);

        if (idx < max_pressure_pa.size()) out_pmax = max_pressure_pa[idx];
        if (idx < stiffness_pa_per_m.size()) out_ks = stiffness_pa_per_m[idx];
        if (idx < damping_pa_s_per_m.size()) out_cs = damping_pa_s_per_m[idx];
    }
};

// =========================================================================
// Per-Body Force / Proxy Impulse Accumulators
// =========================================================================

struct BodyContactAccum {
    Vec3 linear_impulse = Vec3::sZero();
    Vec3 angular_impulse = Vec3::sZero();
    float normal_impulse = 0.0f;
    float total_impulse_mag = 0.0f;
    uint32_t contact_points = 0;
    uint32_t manifold_count = 0;
};

} // anonymous namespace

// =========================================================================
// Opaque Struct Definitions
// =========================================================================

struct SaiJoltShape {
    std::atomic<uint32_t> ref_count { 1 };
    Ref<Shape> shape;
};

struct SaiJoltArticulation {
    SaiJoltWorld* world = nullptr;
    uint32_t root_body_idx = 0;
    float velocity_ema_alpha = 0.5f;
    float max_positive_mech_power_w = 0.0f;
    float torque_scale = 1.0f;
    bool has_prev_pose = false;
    bool has_dynamic_torque_limits = false;

    std::vector<BodyID> body_ids;
    std::vector<Vec3> body_com_locals;
    std::vector<uint8_t> body_flags; // bit0=left_sole, bit1=right_sole, bit2=head_beak

    std::vector<Ref<HingeConstraint>> all_hinges;
    std::vector<Ref<HingeConstraint>> driven_hinges;
    std::vector<float> driven_limit_min;
    std::vector<float> driven_limit_max;
    std::vector<float> driven_max_torque;
    std::vector<float> driven_kp;
    std::vector<float> driven_target;
    std::vector<uint32_t> driven_ts_count;
    std::vector<std::array<float, SAI_JOLT_MAX_TORQUE_SPEED_PTS>> driven_ts_speed;
    std::vector<std::array<float, SAI_JOLT_MAX_TORQUE_SPEED_PTS>> driven_ts_torque;
    std::vector<Vec3> driven_axis_parent;
    std::vector<uint32_t> driven_parent_idx;
    std::vector<uint32_t> driven_child_idx;

    std::vector<Ref<PointConstraint>> point_loops;
    Ref<GroupFilterTable> group_filter;
    uint32_t group_filter_subgroups = 0;

    // Micro-substep pose finite-difference filter state (zero Baumgarte noise)
    RVec3 prev_root_pos = RVec3::sZero();
    Quat prev_root_rot = Quat::sIdentity();
    Vec3 filt_root_linvel_world = Vec3::sZero();
    Vec3 filt_root_angvel_body = Vec3::sZero();

    std::vector<float> prev_q;
    std::vector<float> filt_qvel;

    // Per-substep exact solved contact forces (updated at end of each micro-substep)
    float last_left_sole_force_n = 0.0f;
    float last_right_sole_force_n = 0.0f;
    float last_head_beak_force_n = 0.0f;
    uint32_t last_left_sole_contacts = 0;
    uint32_t last_right_sole_contacts = 0;
};

struct SaiJoltWorld {
    // Contact listener integrated per world instance (zero globals!)
    class WorldContactListener final : public ContactListener {
    public:
        explicit WorldContactListener(SaiJoltWorld* owner) : mOwner(owner) {}

#if SAI_JOLT_PATCH_PAIR_MANIFOLD_PREVIEW
        bool WantsBodyPairManifoldPreview() const override;
        void OnBodyPairManifoldsCollected(
            const Body &inBody1,
            const Body &inBody2,
            const ContactManifold *inManifolds,
            uint inNumManifolds,
            float inDeltaTime,
            ContactManifoldOverrides *ioOverrides) override;

        bool WantsContactSolvedCallback() const override;
        void OnContactSolved(
            const Body &inBody1,
            const Body &inBody2,
            const ContactSolvedImpulse &inImpulse) override;
#endif
    private:
        SaiJoltWorld* mOwner;
    };

    SaiBroadPhaseLayerInterface bp_interface;
    SaiObjectVsBroadPhaseLayerFilter obj_vs_bp_filter;
    SaiObjectLayerPairFilter obj_pair_filter;

    std::unique_ptr<TempAllocatorImpl> temp_allocator;
    std::unique_ptr<JobSystem> job_system;
    std::unique_ptr<WorldContactListener> contact_listener;
    PhysicsSystem physics_system;

    // Optional soil grid (disabled by default until attached)
    SoilGridState soil_grid;

    // Explicit per-body soil bearing footprint areas (keyed by BodyID::GetIndexAndSequenceNumber())
    std::unordered_map<uint32_t, float> body_footprints;

    // General constraint registry
    uint32_t next_constraint_id = 1;
    std::unordered_map<uint32_t, Ref<Constraint>> constraints;

    // Registered articulations (for automatic per-micro-substep FD velocity & contact force tracking)
    std::vector<SaiJoltArticulation*> articulations;

    // Contact-solved tracking flags & thread-safe accumulator map
    bool track_solved_impulses = false;
    std::mutex solved_mutex;
    std::unordered_map<uint32_t, BodyContactAccum> substep_accum;      // cleared every micro-substep
    std::unordered_map<uint32_t, BodyContactAccum> nested_proxy_accum; // accumulated across N substeps in step_nested
    std::unordered_map<uint32_t, uint8_t> watched_proxy_ids;           // active proxy IDs during step_nested
    bool nested_recording = false;

    // Track whether any watched articulation or proxy needs OnContactSolved
    void refresh_solved_tracking() {
        track_solved_impulses = nested_recording || !articulations.empty();
    }

    int32_t step_single_substep(float dt) {
        if (dt <= 0.0f || !std::isfinite(dt)) return -1;

        refresh_solved_tracking();
        if (track_solved_impulses) {
            std::lock_guard<std::mutex> lock(solved_mutex);
            substep_accum.clear();
        }

        // Update real motor speed-torque envelopes & optional positive mechanical power cap prior to substep
        const BodyLockInterfaceNoLock &lock_if = physics_system.GetBodyLockInterfaceNoLock();
        for (SaiJoltArticulation* art : articulations) {
            update_articulation_pre_substep(art, lock_if);
        }

        EPhysicsUpdateError err = physics_system.Update(dt, 1, temp_allocator.get(), job_system.get());
        if (err != EPhysicsUpdateError::None) {
            return int32_t(err);
        }

        // Update finite-difference kinematic velocities & exact contact forces for all articulations
        for (SaiJoltArticulation* art : articulations) {
            update_articulation_post_substep(art, dt, lock_if);
        }
        return 0;
    }

    static float eval_torque_speed(uint32_t n, const std::array<float, SAI_JOLT_MAX_TORQUE_SPEED_PTS> &spd, const std::array<float, SAI_JOLT_MAX_TORQUE_SPEED_PTS> &trq, float abs_w) {
        if (n == 0) return FLT_MAX;
        if (abs_w <= spd[0]) return trq[0];
        for (uint32_t k = 1; k < n; ++k) {
            if (abs_w <= spd[k]) {
                float denom = spd[k] - spd[k - 1];
                float t = denom > 1.0e-7f ? (abs_w - spd[k - 1]) / denom : 1.0f;
                return trq[k - 1] + t * (trq[k] - trq[k - 1]);
            }
        }
        return trq[n - 1];
    }

    void update_articulation_pre_substep(SaiJoltArticulation* art, const BodyLockInterfaceNoLock &lock_if) {
        if (!art || !art->has_dynamic_torque_limits) return;
        const size_t nj = art->driven_hinges.size();
        if (nj == 0) return;

        float caps[SAI_JOLT_MAX_ART_JOINTS];
        float pos_power = 0.0f;
        const float tscale = art->torque_scale;
        for (size_t j = 0; j < nj; ++j) {
            const Body* pb = lock_if.TryGetBody(art->body_ids[art->driven_parent_idx[j]]);
            const Body* cb = lock_if.TryGetBody(art->body_ids[art->driven_child_idx[j]]);
            float qd = 0.0f;
            if (pb && cb) {
                Vec3 axis_w = pb->GetRotation() * art->driven_axis_parent[j];
                qd = (cb->GetAngularVelocity() - pb->GetAngularVelocity()).Dot(axis_w);
            }
            float base_cap = art->driven_max_torque[j];
            if (art->driven_ts_count[j] >= 2) {
                base_cap = std::min(base_cap, eval_torque_speed(art->driven_ts_count[j], art->driven_ts_speed[j], art->driven_ts_torque[j], std::abs(qd)));
            }
            float cap = std::max(0.0f, base_cap * tscale);
            caps[j] = cap;
            if (art->max_positive_mech_power_w > 0.0f && cap < FLT_MAX * 0.5f) {
                float q_cur = art->driven_hinges[j]->GetCurrentAngle();
                float tau_req = std::clamp(art->driven_kp[j] * (art->driven_target[j] - q_cur), -cap, cap);
                float p = tau_req * qd;
                if (p > 0.0f) pos_power += p;
            }
        }
        float power_scale = 1.0f;
        if (art->max_positive_mech_power_w > 0.0f && pos_power > art->max_positive_mech_power_w) {
            power_scale = art->max_positive_mech_power_w / pos_power;
        }
        for (size_t j = 0; j < nj; ++j) {
            float final_cap = caps[j] < FLT_MAX * 0.5f ? (caps[j] * power_scale) : FLT_MAX;
            art->driven_hinges[j]->GetMotorSettings().SetTorqueLimit(final_cap);
        }
    }

    void update_articulation_post_substep(SaiJoltArticulation* art, float dt, const BodyLockInterfaceNoLock &lock_if) {
        if (!art || art->body_ids.empty()) return;

        // 1. Root pose finite difference -> world linvel & body-frame angvel (zero Baumgarte noise)
        const Body* root_body = lock_if.TryGetBody(art->body_ids[art->root_body_idx]);
        if (root_body != nullptr) {
            RVec3 pos_now = root_body->GetPosition();
            Quat rot_now = root_body->GetRotation().Normalized();

            if (!art->has_prev_pose) {
                art->filt_root_linvel_world = Vec3::sZero();
                art->filt_root_angvel_body = Vec3::sZero();
            } else {
                Vec3 lin_fd = Vec3(pos_now - art->prev_root_pos) / dt;
                Quat dq = art->prev_root_rot.Conjugated() * rot_now;
                if (dq.GetW() < 0.0f) dq = -dq;
                Vec3 qv(dq.GetX(), dq.GetY(), dq.GetZ());
                float vnorm = qv.Length();
                Vec3 rot_vec = (vnorm > 1.0e-6f)
                    ? (qv * (2.0f * std::atan2(vnorm, dq.GetW()) / vnorm))
                    : (2.0f * qv);
                Vec3 ang_body_fd = rot_vec / dt;

                float a = art->velocity_ema_alpha;
                art->filt_root_linvel_world = a * lin_fd + (1.0f - a) * art->filt_root_linvel_world;
                art->filt_root_angvel_body = a * ang_body_fd + (1.0f - a) * art->filt_root_angvel_body;
            }
            art->prev_root_pos = pos_now;
            art->prev_root_rot = rot_now;
        }

        // 2. Driven hinge finite-difference qvel
        const size_t n_driven = art->driven_hinges.size();
        for (size_t j = 0; j < n_driven; ++j) {
            float q_now = art->driven_hinges[j]->GetCurrentAngle();
            if (!art->has_prev_pose) {
                art->filt_qvel[j] = 0.0f;
            } else {
#if SAI_JOLT_PATCH_UNWRAPPED_LIMITED_HINGE
                float dq = art->driven_hinges[j]->HasLimits()
                    ? (q_now - art->prev_q[j])
                    : wrap_pi(q_now - art->prev_q[j]);
#else
                float dq = wrap_pi(q_now - art->prev_q[j]);
#endif
                float qvel_fd = dq / dt;
                float a = art->velocity_ema_alpha;
                art->filt_qvel[j] = a * qvel_fd + (1.0f - a) * art->filt_qvel[j];
            }
            art->prev_q[j] = q_now;
        }
        art->has_prev_pose = true;

        // 3. Aggregate exact solved contact forces for left sole, right sole, and head/beak links
        float left_n = 0.0f;
        float right_n = 0.0f;
        float hb_n = 0.0f;
        uint32_t left_pts = 0;
        uint32_t right_pts = 0;
        {
            std::lock_guard<std::mutex> lock(solved_mutex);
            for (size_t i = 0; i < art->body_ids.size(); ++i) {
                uint8_t flg = art->body_flags[i];
                if (flg == 0) continue;
                auto it = substep_accum.find(art->body_ids[i].GetIndexAndSequenceNumber());
                if (it == substep_accum.end()) continue;
                const BodyContactAccum &acc = it->second;
                if (flg & 1u) {
                    left_n += acc.normal_impulse / dt;
                    left_pts += acc.contact_points;
                }
                if (flg & 2u) {
                    right_n += acc.normal_impulse / dt;
                    right_pts += acc.contact_points;
                }
                if (flg & 4u) {
                    hb_n += acc.total_impulse_mag / dt;
                }
            }
        }
        art->last_left_sole_force_n = left_n;
        art->last_right_sole_force_n = right_n;
        art->last_head_beak_force_n = hb_n;
        art->last_left_sole_contacts = left_pts;
        art->last_right_sole_contacts = right_pts;
    }
};

#if SAI_JOLT_PATCH_PAIR_MANIFOLD_PREVIEW
bool SaiJoltWorld::WorldContactListener::WantsBodyPairManifoldPreview() const {
    return mOwner->soil_grid.enabled;
}

void SaiJoltWorld::WorldContactListener::OnBodyPairManifoldsCollected(
    const Body &inBody1,
    const Body &inBody2,
    const ContactManifold *inManifolds,
    uint inNumManifolds,
    float inDeltaTime,
    ContactManifoldOverrides *ioOverrides)
{
    const SoilGridState &sg = mOwner->soil_grid;
    if (!sg.enabled || inNumManifolds == 0 || inDeltaTime <= 0.0f) return;

    const bool b1_soil = sg.matches_terrain_body(inBody1);
    const bool b2_soil = sg.matches_terrain_body(inBody2);
    if (b1_soil == b2_soil) return; // Only apply to dynamic body vs soil terrain pair

    const Body &soil_body = b1_soil ? inBody1 : inBody2;
    const Body &dyn_body = b1_soil ? inBody2 : inBody1;
    if (!dyn_body.IsDynamic()) return;

    // Partition total footprint area across genuine surface-aligned bearing contacts (P2 triangulation invariance!).
    // 1. Filter out phantom thin-sheet internal triangle-edge contacts (where pushout normal is nearly orthogonal
    //    to the terrain's true surface normal: n_push . n_surf <= 0.1) so sunken bodies don't get pinched in a
    //    phantom horizontal vise by flat heightfield triangle edges.
    // 2. Across all genuine active bearing points, share total_area via smooth co-directional weights
    //    w_i = sum_j max(0, n_i . n_j)^2 so multi-triangle patches (flat ground OR sloped berms) never multiply force.
    constexpr uint kStackPairPoints = 32u * 4u;
    struct PairPtInfo {
        Vec3 normal;
        bool active;
        bool surface_aligned;
    };
    uint total_pair_pts = 0;
    for (uint m = 0; m < inNumManifolds; ++m) {
        total_pair_pts += std::min<uint>(uint(inManifolds[m].mRelativeContactPointsOn1.size()), 4u);
    }
    if (total_pair_pts == 0) return;

    PairPtInfo stack_pts[kStackPairPoints];
    std::vector<PairPtInfo> heap_pts;
    PairPtInfo* pts = stack_pts;
    if (total_pair_pts > kStackPairPoints) {
        heap_pts.resize(total_pair_pts);
        pts = heap_pts.data();
    }
    uint pt_count = 0;
    uint active_count = 0;

    for (uint m = 0; m < inNumManifolds; ++m) {
        const ContactManifold &mf = inManifolds[m];
        const SubShapeID soil_sub_id = b1_soil ? mf.mSubShapeID1 : mf.mSubShapeID2;
        const Vec3 n_push = b1_soil ? mf.mWorldSpaceNormal : -mf.mWorldSpaceNormal;
        const uint npts = std::min<uint>(uint(mf.mRelativeContactPointsOn1.size()), 4u);
        for (uint p = 0; p < npts; ++p) {
            RVec3 p_soil = b1_soil ? mf.GetWorldSpaceContactPointOn1(p) : mf.GetWorldSpaceContactPointOn2(p);
            Vec3 n_surf = soil_body.GetWorldSpaceSurfaceNormal(soil_sub_id, p_soil);
            bool aligned = true;
            if (n_surf.LengthSq() > 0.25f) {
                aligned = (n_push.Dot(n_surf.Normalized()) > 0.15f);
            }
            float pen = (mf.mRelativeContactPointsOn1[p] - mf.mRelativeContactPointsOn2[p]).Dot(mf.mWorldSpaceNormal);
            bool act = aligned && (pen > 1.0e-5f);
            pts[pt_count++] = { mf.mWorldSpaceNormal, act, aligned };
            if (act) ++active_count;
        }
    }

    // Determine total contact footprint area for the dynamic body
    float total_area = 0.0f;
    auto it = mOwner->body_footprints.find(dyn_body.GetID().GetIndexAndSequenceNumber());
    if (it != mOwner->body_footprints.end() && it->second > 0.0f) {
        total_area = it->second;
    } else if (sg.default_footprint_area_m2 > 0.0f) {
        total_area = sg.default_footprint_area_m2;
    } else {
        // Estimate horizontal footprint from world-space AABB (X * Z)
        AABox world_box = dyn_body.GetWorldSpaceBounds();
        Vec3 size = world_box.GetSize();
        total_area = std::max(size.GetX() * size.GetZ(), 1.0e-4f);
    }

    uint cur_idx = 0;
    for (uint m = 0; m < inNumManifolds; ++m) {
        const ContactManifold &mf = inManifolds[m];
        const uint npts = std::min<uint>(uint(mf.mRelativeContactPointsOn1.size()), 4u);
        for (uint p = 0; p < npts; ++p) {
            const uint my_idx = cur_idx++;
            ContactPointOverride &ov = ioOverrides[m].mPoints[p];

            // Phantom thin-sheet internal edge contact: suppress normal impulse & spring so it never pinches sinking bodies
            if (my_idx < pt_count && !pts[my_idx].surface_aligned) {
#if SAI_JOLT_PATCH_PER_CONTACT_SPRING
                ov.mUseSoftSpring = false;
#endif
#if SAI_JOLT_PATCH_PER_CONTACT_MAX_IMPULSE
                ov.mMaxNormalImpulse = 0.0f;
#endif
                continue;
            }

            const Vec3 n_i = mf.mWorldSpaceNormal;
            float co_weight = 0.0f;
            if (active_count > 0) {
                for (uint j = 0; j < pt_count; ++j) {
                    if (!pts[j].active) continue;
                    float d = n_i.Dot(pts[j].normal);
                    if (d > 0.0f) co_weight += d * d;
                }
                if (my_idx < pt_count && !pts[my_idx].active) {
                    co_weight += 1.0f;
                }
            } else {
                for (uint j = 0; j < pt_count; ++j) {
                    if (!pts[j].surface_aligned) continue;
                    float d = n_i.Dot(pts[j].normal);
                    if (d > 0.0f) co_weight += d * d;
                }
            }
            const float area_per_point = total_area / std::max(co_weight, 1.0f);

            RVec3 p_ws = Real(0.5) * (mf.GetWorldSpaceContactPointOn1(p) + mf.GetWorldSpaceContactPointOn2(p));
            float p_max = FLT_MAX;
            float k_s = 0.0f;
            float c_s = 0.0f;
            sg.sample(double(p_ws.GetX()), double(p_ws.GetZ()), p_max, k_s, c_s);

#if SAI_JOLT_PATCH_PER_CONTACT_SPRING
            if (k_s > 0.0f || c_s > 0.0f) {
                ov.mUseSoftSpring = true;
                ov.mNormalSpringSettings = SpringSettings(
                    ESpringMode::StiffnessAndDamping,
                    k_s * area_per_point,
                    c_s * area_per_point);
            }
#endif
#if SAI_JOLT_PATCH_PER_CONTACT_MAX_IMPULSE
            if (p_max > 0.0f && p_max < FLT_MAX * 0.5f) {
                ov.mMaxNormalImpulse = p_max * area_per_point * inDeltaTime;
            }
#endif
        }
    }
}

bool SaiJoltWorld::WorldContactListener::WantsContactSolvedCallback() const {
    return mOwner->track_solved_impulses;
}

void SaiJoltWorld::WorldContactListener::OnContactSolved(
    const Body &inBody1,
    const Body &inBody2,
    const ContactSolvedImpulse &inImpulse)
{
    if (!mOwner->track_solved_impulses) return;

    const uint32_t id1 = inBody1.GetID().GetIndexAndSequenceNumber();
    const uint32_t id2 = inBody2.GetID().GetIndexAndSequenceNumber();
    const float lin_mag = inImpulse.mLinearImpulseOnBody2.Length();

    std::lock_guard<std::mutex> lock(mOwner->solved_mutex);

    auto add_to = [&](std::unordered_map<uint32_t, BodyContactAccum> &map, uint32_t id, Vec3Arg lin, Vec3Arg ang) {
        BodyContactAccum &a = map[id];
        a.linear_impulse += lin;
        a.angular_impulse += ang;
        a.normal_impulse += inImpulse.mTotalNormalImpulse;
        a.total_impulse_mag += lin_mag;
        a.contact_points += inImpulse.mNumContactPoints;
        a.manifold_count += 1;
    };

    // Body 1 receives -mLinearImpulseOnBody2 and +mAngularImpulseOnBody1
    // Body 2 receives +mLinearImpulseOnBody2 and +mAngularImpulseOnBody2
    if (inBody1.GetObjectLayer() == SAI_JOLT_LAYER_ROBOT) {
        add_to(mOwner->substep_accum, id1, -inImpulse.mLinearImpulseOnBody2, inImpulse.mAngularImpulseOnBody1);
    }
    if (inBody2.GetObjectLayer() == SAI_JOLT_LAYER_ROBOT) {
        add_to(mOwner->substep_accum, id2, inImpulse.mLinearImpulseOnBody2, inImpulse.mAngularImpulseOnBody2);
    }

    if (mOwner->nested_recording) {
        if (mOwner->watched_proxy_ids.find(id1) != mOwner->watched_proxy_ids.end()) {
            add_to(mOwner->nested_proxy_accum, id1, -inImpulse.mLinearImpulseOnBody2, inImpulse.mAngularImpulseOnBody1);
        }
        if (mOwner->watched_proxy_ids.find(id2) != mOwner->watched_proxy_ids.end()) {
            add_to(mOwner->nested_proxy_accum, id2, inImpulse.mLinearImpulseOnBody2, inImpulse.mAngularImpulseOnBody2);
        }
    }
}
#endif

// =========================================================================
// C ABI Implementation
// =========================================================================

extern "C" {

SAI_JOLT_API uint32_t sai_jolt_abi_version(void) {
    return SAI_JOLT_ABI_VERSION;
}

SAI_JOLT_API uint32_t sai_jolt_patch_flags(void) {
    uint32_t flags = 0;
#if SAI_JOLT_PATCH_MOTOR_ARMATURE
    flags |= (1u << 0);
#endif
#if SAI_JOLT_PATCH_PAIR_MANIFOLD_PREVIEW
    flags |= (1u << 1);
#endif
#if SAI_JOLT_PATCH_PER_CONTACT_SPRING
    flags |= (1u << 2);
#endif
#if SAI_JOLT_PATCH_PER_CONTACT_MAX_IMPULSE
    flags |= (1u << 3);
#endif
#if SAI_JOLT_PATCH_HEIGHTFIELD_NON_POT
    flags |= (1u << 4);
#endif
#ifdef JPH_DOUBLE_PRECISION
    flags |= (1u << 5);
#endif
#if SAI_JOLT_PATCH_UNWRAPPED_LIMITED_HINGE
    flags |= (1u << 6);
#endif
    return flags;
}

// ---------- Shapes ----------

static SaiJoltShape* wrap_shape(const ShapeSettings::ShapeResult &res) {
    if (res.HasError()) return nullptr;
    auto* handle = new SaiJoltShape();
    handle->shape = res.Get();
    return handle;
}

SAI_JOLT_API SaiJoltShape* sai_jolt_shape_box_create(const float half_extents[3], float convex_radius) {
    if (!half_extents) return nullptr;
    ensure_jolt_rtti();
    float r = (convex_radius >= 0.0f) ? convex_radius : cDefaultConvexRadius;
    float min_half = std::min({ half_extents[0], half_extents[1], half_extents[2] });
    if (min_half <= 0.0f) return nullptr;
    r = std::min(r, 0.5f * min_half);
    BoxShapeSettings settings(to_vec3(half_extents), r);
    return wrap_shape(settings.Create());
}

SAI_JOLT_API SaiJoltShape* sai_jolt_shape_sphere_create(float radius) {
    if (radius <= 0.0f) return nullptr;
    ensure_jolt_rtti();
    SphereShapeSettings settings(radius);
    return wrap_shape(settings.Create());
}

SAI_JOLT_API SaiJoltShape* sai_jolt_shape_capsule_create(float half_height, float radius) {
    if (half_height < 0.0f || radius <= 0.0f) return nullptr;
    ensure_jolt_rtti();
    CapsuleShapeSettings settings(half_height, radius);
    return wrap_shape(settings.Create());
}

SAI_JOLT_API SaiJoltShape* sai_jolt_shape_convex_hull_create(const float* points_xyz, uint32_t num_points, float max_convex_radius) {
    if (!points_xyz || num_points < 4) return nullptr;
    ensure_jolt_rtti();
    Array<Vec3> pts;
    pts.reserve(num_points);
    for (uint32_t i = 0; i < num_points; ++i) {
        pts.emplace_back(points_xyz[3 * i + 0], points_xyz[3 * i + 1], points_xyz[3 * i + 2]);
    }
    float r = (max_convex_radius >= 0.0f) ? max_convex_radius : cDefaultConvexRadius;
    ConvexHullShapeSettings settings(pts.data(), int(pts.size()), r);
    return wrap_shape(settings.Create());
}

SAI_JOLT_API SaiJoltShape* sai_jolt_shape_mesh_create(
    const float* vertices_xyz,
    uint32_t num_vertices,
    const uint32_t* indices,
    uint32_t num_indices)
{
    if (!vertices_xyz || !indices || num_vertices < 3 || num_indices < 3 || (num_indices % 3) != 0) return nullptr;
    ensure_jolt_rtti();
    VertexList verts;
    verts.reserve(num_vertices);
    for (uint32_t i = 0; i < num_vertices; ++i) {
        verts.emplace_back(vertices_xyz[3 * i + 0], vertices_xyz[3 * i + 1], vertices_xyz[3 * i + 2]);
    }
    IndexedTriangleList tris;
    tris.reserve(num_indices / 3);
    for (uint32_t i = 0; i < num_indices; i += 3) {
        if (indices[i] >= num_vertices || indices[i + 1] >= num_vertices || indices[i + 2] >= num_vertices) {
            return nullptr;
        }
        tris.emplace_back(indices[i], indices[i + 1], indices[i + 2]);
    }
    MeshShapeSettings settings(verts, tris);
    return wrap_shape(settings.Create());
}

SAI_JOLT_API SaiJoltShape* sai_jolt_shape_compound_create(const SaiJoltSubShapeDesc* sub_shapes, uint32_t num_sub_shapes) {
    if (!sub_shapes || num_sub_shapes == 0) return nullptr;
    ensure_jolt_rtti();
    StaticCompoundShapeSettings settings;
    for (uint32_t i = 0; i < num_sub_shapes; ++i) {
        if (!sub_shapes[i].shape || !sub_shapes[i].shape->shape) return nullptr;
        settings.AddShape(to_vec3(sub_shapes[i].pos), to_quat(sub_shapes[i].rot), sub_shapes[i].shape->shape.GetPtr());
    }
    return wrap_shape(settings.Create());
}

SAI_JOLT_API SaiJoltShape* sai_jolt_shape_heightfield_create(const SaiJoltHeightFieldDesc* desc) {
    if (!desc || !desc->samples || desc->sample_count < 4) return nullptr;
    ensure_jolt_rtti();
    uint32_t block_size = (desc->block_size >= 2 && desc->block_size <= 8) ? desc->block_size : 4u;
    uint32_t bits = (desc->bits_per_sample >= 1 && desc->bits_per_sample <= 16) ? desc->bits_per_sample : 8u;
    HeightFieldShapeSettings settings(
        desc->samples,
        to_vec3(desc->offset),
        to_vec3(desc->scale),
        desc->sample_count);
    settings.mBlockSize = block_size;
    settings.mBitsPerSample = bits;
    if (desc->min_height_value < desc->max_height_value) {
        settings.mMinHeightValue = desc->min_height_value;
        settings.mMaxHeightValue = desc->max_height_value;
    }
    if (desc->active_edge_cos_angle > 0.0f && desc->active_edge_cos_angle <= 1.0f) {
        settings.mActiveEdgeCosThresholdAngle = desc->active_edge_cos_angle;
    }
    return wrap_shape(settings.Create());
}

SAI_JOLT_API int32_t sai_jolt_shape_heightfield_set_heights(
    SaiJoltShape* hf_shape,
    uint32_t x,
    uint32_t y,
    uint32_t size_x,
    uint32_t size_y,
    const float* heights,
    int32_t stride)
{
    if (!hf_shape || !hf_shape->shape || !heights) return -1;
    if (hf_shape->shape->GetSubType() != EShapeSubType::HeightField) return -2;
    auto* hf = static_cast<HeightFieldShape*>(hf_shape->shape.GetPtr());
    const uint32_t n = hf->GetSampleCount();
    const uint32_t bs = hf->GetBlockSize();
    if (size_x == 0 || size_y == 0) return 0;
    if ((x % bs) != 0 || (y % bs) != 0 || (size_x % bs) != 0 || (size_y % bs) != 0) return -3;
    if (x + size_x > n || y + size_y > n) return -4;
    TempAllocatorMalloc alloc;
    hf->SetHeights(x, y, size_x, size_y, heights, intptr_t(stride), alloc);
    return 0;
}

SAI_JOLT_API int32_t sai_jolt_shape_heightfield_get_height_at(
    const SaiJoltShape* hf_shape,
    float local_x,
    float local_z,
    float* out_y)
{
    if (!hf_shape || !hf_shape->shape || !out_y) return 0;
    if (hf_shape->shape->GetSubType() != EShapeSubType::HeightField) return 0;
    const auto* hf = static_cast<const HeightFieldShape*>(hf_shape->shape.GetPtr());
    Vec3 hit;
    SubShapeID sub_id;
    if (hf->ProjectOntoSurface(Vec3(local_x, 0.0f, local_z), hit, sub_id)) {
        *out_y = hit.GetY();
        return 1;
    }
    return 0;
}

SAI_JOLT_API void sai_jolt_shape_retain(SaiJoltShape* shape) {
    if (shape) shape->ref_count.fetch_add(1, std::memory_order_relaxed);
}

SAI_JOLT_API void sai_jolt_shape_release(SaiJoltShape* shape) {
    if (shape && shape->ref_count.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        delete shape;
    }
}

// ---------- Worlds ----------

SAI_JOLT_API void sai_jolt_world_config_default(SaiJoltWorldConfig* out_cfg) {
    if (!out_cfg) return;
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->max_bodies = 16384;
    out_cfg->max_body_pairs = 16384;
    out_cfg->max_contact_constraints = 8192;
    out_cfg->temp_allocator_bytes = 16u * 1024u * 1024u;
    out_cfg->num_worker_threads = 4;
    out_cfg->gravity[0] = 0.0f;
    out_cfg->gravity[1] = -9.81f;
    out_cfg->gravity[2] = 0.0f;
    out_cfg->num_velocity_steps = 10;
    out_cfg->num_position_steps = 2;
    out_cfg->baumgarte = 0.2f;
    out_cfg->penetration_slop = 0.002f;
    out_cfg->speculative_contact_dist = 0.004f;
    out_cfg->deterministic_simulation = 1;
    out_cfg->use_large_island_splitter = 1;
    out_cfg->allow_sleeping = 1;
}

SAI_JOLT_API SaiJoltWorld* sai_jolt_world_create(const SaiJoltWorldConfig* cfg) {
    ensure_jolt_rtti();
    SaiJoltWorldConfig local_cfg;
    if (cfg) {
        local_cfg = *cfg;
    } else {
        sai_jolt_world_config_default(&local_cfg);
    }

    auto world = std::make_unique<SaiJoltWorld>();
    uint32_t temp_bytes = std::max(local_cfg.temp_allocator_bytes, 1024u * 1024u);
    world->temp_allocator = std::make_unique<TempAllocatorImpl>(temp_bytes);

    if (local_cfg.num_worker_threads == 0) {
        world->job_system = std::make_unique<JobSystemSingleThreaded>(cMaxPhysicsJobs);
    } else {
        world->job_system = std::make_unique<JobSystemThreadPool>(
            cMaxPhysicsJobs, cMaxPhysicsBarriers, int(local_cfg.num_worker_threads));
    }

    uint32_t max_bodies = std::max(local_cfg.max_bodies, 64u);
    uint32_t max_pairs = std::max(local_cfg.max_body_pairs, 128u);
    uint32_t max_contacts = std::max(local_cfg.max_contact_constraints, 128u);

    world->physics_system.Init(
        max_bodies,
        0,
        max_pairs,
        max_contacts,
        world->bp_interface,
        world->obj_vs_bp_filter,
        world->obj_pair_filter);

    PhysicsSettings ps = world->physics_system.GetPhysicsSettings();
    ps.mNumVelocitySteps = std::max(local_cfg.num_velocity_steps, 1u);
    ps.mNumPositionSteps = local_cfg.num_position_steps;
    ps.mBaumgarte = local_cfg.baumgarte > 0.0f ? local_cfg.baumgarte : ps.mBaumgarte;
    if (local_cfg.penetration_slop > 0.0f) ps.mPenetrationSlop = local_cfg.penetration_slop;
    if (local_cfg.speculative_contact_dist > 0.0f) ps.mSpeculativeContactDistance = local_cfg.speculative_contact_dist;
    ps.mDeterministicSimulation = (local_cfg.deterministic_simulation != 0);
    ps.mUseLargeIslandSplitter = (local_cfg.use_large_island_splitter != 0);
    ps.mAllowSleeping = (local_cfg.allow_sleeping != 0);
    world->physics_system.SetPhysicsSettings(ps);
    world->physics_system.SetGravity(to_vec3(local_cfg.gravity));

    world->contact_listener = std::make_unique<SaiJoltWorld::WorldContactListener>(world.get());
    world->physics_system.SetContactListener(world->contact_listener.get());

    return world.release();
}

SAI_JOLT_API void sai_jolt_world_destroy(SaiJoltWorld* world) {
    if (!world) return;
    // Clean up any lingering articulations safely
    auto arts = world->articulations;
    for (SaiJoltArticulation* art : arts) {
        sai_jolt_articulation_destroy(world, art);
    }
    // Remove general constraints
    for (auto &kv : world->constraints) {
        world->physics_system.RemoveConstraint(kv.second.GetPtr());
    }
    world->constraints.clear();
    world->physics_system.SetContactListener(nullptr);
    delete world;
}

SAI_JOLT_API void sai_jolt_world_optimize_broadphase(SaiJoltWorld* world) {
    if (!world) return;
    world->physics_system.OptimizeBroadPhase();
}

SAI_JOLT_API int32_t sai_jolt_world_step(SaiJoltWorld* world, float dt, uint32_t collision_steps) {
    if (!world || dt <= 0.0f || !std::isfinite(dt)) return -1;
    uint32_t steps = std::max(collision_steps, 1u);
    float sub_dt = dt / float(steps);
    for (uint32_t s = 0; s < steps; ++s) {
        int32_t rc = world->step_single_substep(sub_dt);
        if (rc != 0) return rc;
    }
    return 0;
}

// ---------- General Bodies ----------

SAI_JOLT_API void sai_jolt_body_desc_default(SaiJoltBodyDesc* out_desc) {
    if (!out_desc) return;
    std::memset(out_desc, 0, sizeof(*out_desc));
    out_desc->rot[3] = 1.0f;
    out_desc->motion_type = SAI_JOLT_MOTION_STATIC;
    out_desc->object_layer = SAI_JOLT_LAYER_STATIC_FLOOR;
    out_desc->mass_override_mode = SAI_JOLT_MASS_CALCULATE_FROM_SHAPE;
    out_desc->mass_kg = 1.0f;
    out_desc->min_principal_inertia = 1.0e-6f;
    out_desc->friction = 0.65f;
    out_desc->restitution = 0.0f;
    out_desc->max_linear_velocity = 500.0f;
    out_desc->max_angular_velocity = 0.25f * kPi * 60.0f;
    out_desc->gravity_factor = 1.0f;
    out_desc->allow_sleeping = 1;
}

static RefConst<Shape> make_com_aligned_shape(const Shape* inner, Vec3Arg com_local, bool use_custom_com) {
    if (!use_custom_com) {
        return RefConst<Shape>(inner);
    }
    if (!inner) {
        return new EmptyShape(com_local);
    }
    Vec3 delta = com_local - inner->GetCenterOfMass();
    if (delta.LengthSq() > 1.0e-12f) {
        return new OffsetCenterOfMassShape(inner, delta);
    }
    return RefConst<Shape>(inner);
}

SAI_JOLT_API SaiJoltBodyId sai_jolt_body_create(SaiJoltWorld* world, const SaiJoltBodyDesc* desc) {
    if (!world || !desc) return SAI_JOLT_INVALID_BODY;

    const bool provide_inertia = (desc->mass_override_mode == SAI_JOLT_MASS_PROVIDE_MASS_AND_INERTIA);
    const Shape* raw_shape = (desc->shape && desc->shape->shape) ? desc->shape->shape.GetPtr() : nullptr;
    if (!raw_shape && !provide_inertia) return SAI_JOLT_INVALID_BODY;

    RefConst<Shape> final_shape = make_com_aligned_shape(raw_shape, to_vec3(desc->com_local), provide_inertia);

    EMotionType mt = EMotionType::Static;
    if (desc->motion_type == SAI_JOLT_MOTION_KINEMATIC) mt = EMotionType::Kinematic;
    else if (desc->motion_type == SAI_JOLT_MOTION_DYNAMIC) mt = EMotionType::Dynamic;

    ObjectLayer layer = (desc->object_layer < SAI_JOLT_LAYER_COUNT) ? ObjectLayer(desc->object_layer) : ObjectLayer(SAI_JOLT_LAYER_STATIC_FLOOR);

    BodyCreationSettings bcs(final_shape, to_rvec3(desc->pos), to_quat(desc->rot), mt, layer);
    bcs.mFriction = desc->friction;
    bcs.mRestitution = desc->restitution;
    bcs.mLinearDamping = desc->linear_damping;
    bcs.mAngularDamping = desc->angular_damping;
    bcs.mMaxLinearVelocity = desc->max_linear_velocity > 0.0f ? desc->max_linear_velocity : 500.0f;
    bcs.mMaxAngularVelocity = desc->max_angular_velocity > 0.0f ? desc->max_angular_velocity : (0.25f * kPi * 60.0f);
    bcs.mGravityFactor = desc->gravity_factor;
    bcs.mAllowSleeping = (desc->allow_sleeping != 0);
    bcs.mMotionQuality = (desc->use_linear_cast_ccd != 0) ? EMotionQuality::LinearCast : EMotionQuality::Discrete;
    bcs.mNumVelocityStepsOverride = desc->num_velocity_steps_override;
    bcs.mNumPositionStepsOverride = desc->num_position_steps_override;
    bcs.mUserData = desc->user_data;

    if (mt == EMotionType::Dynamic) {
        if (desc->mass_override_mode == SAI_JOLT_MASS_PROVIDE_MASS_ONLY) {
            bcs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
            bcs.mMassPropertiesOverride.mMass = std::max(desc->mass_kg, 1.0e-5f);
        } else if (desc->mass_override_mode == SAI_JOLT_MASS_PROVIDE_MASS_AND_INERTIA) {
            bcs.mOverrideMassProperties = EOverrideMassProperties::MassAndInertiaProvided;
            build_floored_inertia_mass_properties(
                std::max(desc->mass_kg, 1.0e-5f),
                desc->inertia_com_3x3,
                desc->min_principal_inertia > 0.0f ? desc->min_principal_inertia : 1.0e-6f,
                bcs.mMassPropertiesOverride);
        }
    }

    if (desc->collision_group_id != 0) {
        bcs.mCollisionGroup = CollisionGroup(nullptr, desc->collision_group_id, 0);
    }

    EActivation act = (mt == EMotionType::Static) ? EActivation::DontActivate : EActivation::Activate;
    BodyID id = world->physics_system.GetBodyInterface().CreateAndAddBody(bcs, act);
    if (id.IsInvalid()) return SAI_JOLT_INVALID_BODY;

    if (desc->soil_footprint_area_m2 > 0.0f) {
        world->body_footprints[id.GetIndexAndSequenceNumber()] = desc->soil_footprint_area_m2;
    }
    return id.GetIndexAndSequenceNumber();
}

SAI_JOLT_API void sai_jolt_body_destroy(SaiJoltWorld* world, SaiJoltBodyId body_id) {
    if (!world || body_id == SAI_JOLT_INVALID_BODY) return;
    BodyID bid(body_id);
    world->body_footprints.erase(body_id);
    BodyInterface &bi = world->physics_system.GetBodyInterface();
    if (bi.IsAdded(bid)) {
        bi.RemoveBody(bid);
    }
    bi.DestroyBody(bid);
}

SAI_JOLT_API int32_t sai_jolt_body_get_pose(const SaiJoltWorld* world, SaiJoltBodyId body_id, double out_pos[3], float out_rot[4]) {
    if (!world || body_id == SAI_JOLT_INVALID_BODY) return -1;
    BodyID bid(body_id);
    RVec3 pos;
    Quat rot;
    world->physics_system.GetBodyInterface().GetPositionAndRotation(bid, pos, rot);
    if (out_pos) store_rvec3(pos, out_pos);
    if (out_rot) store_quat(rot, out_rot);
    return 0;
}

SAI_JOLT_API int32_t sai_jolt_body_get_com_pose(const SaiJoltWorld* world, SaiJoltBodyId body_id, double out_com_pos[3], float out_rot[4]) {
    if (!world || body_id == SAI_JOLT_INVALID_BODY) return -1;
    BodyID bid(body_id);
    const BodyInterface &bi = world->physics_system.GetBodyInterface();
    RVec3 pos = bi.GetCenterOfMassPosition(bid);
    Quat rot = bi.GetRotation(bid);
    if (out_com_pos) store_rvec3(pos, out_com_pos);
    if (out_rot) store_quat(rot, out_rot);
    return 0;
}

SAI_JOLT_API int32_t sai_jolt_body_get_velocity(const SaiJoltWorld* world, SaiJoltBodyId body_id, float out_linvel[3], float out_angvel[3]) {
    if (!world || body_id == SAI_JOLT_INVALID_BODY) return -1;
    BodyID bid(body_id);
    Vec3 lv, av;
    world->physics_system.GetBodyInterface().GetLinearAndAngularVelocity(bid, lv, av);
    if (out_linvel) store_vec3(lv, out_linvel);
    if (out_angvel) store_vec3(av, out_angvel);
    return 0;
}

SAI_JOLT_API int32_t sai_jolt_body_set_pose(SaiJoltWorld* world, SaiJoltBodyId body_id, const double pos[3], const float rot[4], uint8_t activate) {
    if (!world || body_id == SAI_JOLT_INVALID_BODY || !pos || !rot) return -1;
    world->physics_system.GetBodyInterface().SetPositionAndRotation(
        BodyID(body_id), to_rvec3(pos), to_quat(rot),
        activate ? EActivation::Activate : EActivation::DontActivate);
    return 0;
}

SAI_JOLT_API int32_t sai_jolt_body_set_velocity(SaiJoltWorld* world, SaiJoltBodyId body_id, const float linvel[3], const float angvel[3]) {
    if (!world || body_id == SAI_JOLT_INVALID_BODY || !linvel || !angvel) return -1;
    world->physics_system.GetBodyInterface().SetLinearAndAngularVelocity(
        BodyID(body_id), to_vec3(linvel), to_vec3(angvel));
    return 0;
}

SAI_JOLT_API void sai_jolt_body_add_force(SaiJoltWorld* world, SaiJoltBodyId body_id, const float force[3]) {
    if (!world || body_id == SAI_JOLT_INVALID_BODY || !force) return;
    world->physics_system.GetBodyInterface().AddForce(BodyID(body_id), to_vec3(force));
}

SAI_JOLT_API void sai_jolt_body_add_torque(SaiJoltWorld* world, SaiJoltBodyId body_id, const float torque[3]) {
    if (!world || body_id == SAI_JOLT_INVALID_BODY || !torque) return;
    world->physics_system.GetBodyInterface().AddTorque(BodyID(body_id), to_vec3(torque));
}

SAI_JOLT_API void sai_jolt_body_add_impulse(SaiJoltWorld* world, SaiJoltBodyId body_id, const float impulse[3]) {
    if (!world || body_id == SAI_JOLT_INVALID_BODY || !impulse) return;
    world->physics_system.GetBodyInterface().AddImpulse(BodyID(body_id), to_vec3(impulse));
}

SAI_JOLT_API void sai_jolt_body_add_angular_impulse(SaiJoltWorld* world, SaiJoltBodyId body_id, const float ang_impulse[3]) {
    if (!world || body_id == SAI_JOLT_INVALID_BODY || !ang_impulse) return;
    world->physics_system.GetBodyInterface().AddAngularImpulse(BodyID(body_id), to_vec3(ang_impulse));
}

SAI_JOLT_API void sai_jolt_body_move_kinematic(SaiJoltWorld* world, SaiJoltBodyId body_id, const double target_pos[3], const float target_rot[4], float dt) {
    if (!world || body_id == SAI_JOLT_INVALID_BODY || !target_pos || !target_rot || dt <= 0.0f) return;
    world->physics_system.GetBodyInterface().MoveKinematic(BodyID(body_id), to_rvec3(target_pos), to_quat(target_rot), dt);
}

SAI_JOLT_API void sai_jolt_body_notify_shape_changed(SaiJoltWorld* world, SaiJoltBodyId body_id, uint8_t update_mass_properties, uint8_t activate) {
    if (!world || body_id == SAI_JOLT_INVALID_BODY) return;
    BodyID bid(body_id);
    BodyInterface &bi = world->physics_system.GetBodyInterface();
    bi.NotifyShapeChanged(bid, Vec3::sZero(), update_mass_properties != 0, activate ? EActivation::Activate : EActivation::DontActivate);
    bi.InvalidateContactCache(bid);
}

SAI_JOLT_API void sai_jolt_body_set_soil_footprint(SaiJoltWorld* world, SaiJoltBodyId body_id, float area_m2) {
    if (!world || body_id == SAI_JOLT_INVALID_BODY) return;
    if (area_m2 > 0.0f) {
        world->body_footprints[body_id] = area_m2;
    } else {
        world->body_footprints.erase(body_id);
    }
}

// ---------- General Constraints ----------

SAI_JOLT_API SaiJoltConstraintId sai_jolt_constraint_hinge_create(SaiJoltWorld* world, const SaiJoltHingeDesc* desc) {
    if (!world || !desc) return SAI_JOLT_INVALID_CONSTRAINT;
    BodyID ids[2] = { BodyID(desc->body1), BodyID(desc->body2) };
    BodyLockMultiWrite lock(world->physics_system.GetBodyLockInterface(), ids, 2);
    Body* b1_ptr = lock.GetBody(0);
    Body* b2_ptr = lock.GetBody(1);
    if (!b1_ptr || !b2_ptr) return SAI_JOLT_INVALID_CONSTRAINT;

    Body &b1 = *b1_ptr;
    Body &b2 = *b2_ptr;

    Vec3 com1 = b1.GetShape()->GetCenterOfMass();
    Vec3 com2 = b2.GetShape()->GetCenterOfMass();

    Vec3 a1 = to_vec3(desc->axis1).Normalized();
    Vec3 a2 = to_vec3(desc->axis2).Normalized();
    Vec3 n1 = normalized_perpendicular(a1);
    Vec3 n2 = normalized_perpendicular(a2);

    HingeConstraintSettings hcs;
    hcs.mSpace = EConstraintSpace::LocalToBodyCOM;
    hcs.mPoint1 = RVec3(to_vec3(desc->pivot1) - com1);
    hcs.mPoint2 = RVec3(to_vec3(desc->pivot2) - com2);
    hcs.mHingeAxis1 = a1;
    hcs.mHingeAxis2 = a2;
    hcs.mNormalAxis1 = n1;
    hcs.mNormalAxis2 = n2;
    hcs.mLimitsMin = std::clamp(desc->limit_min, -JPH_PI, 0.0f);
    hcs.mLimitsMax = std::clamp(desc->limit_max, 0.0f, JPH_PI);
    hcs.mMaxFrictionTorque = desc->max_friction_torque;
    hcs.mNumVelocityStepsOverride = desc->num_velocity_steps_override;
    hcs.mNumPositionStepsOverride = desc->num_position_steps_override;

    hcs.mMotorSettings.mSpringSettings = SpringSettings(ESpringMode::StiffnessAndDamping, desc->kp, desc->kd);
    if (desc->max_torque > 0.0f) {
        hcs.mMotorSettings.SetTorqueLimit(desc->max_torque);
    }
#if SAI_JOLT_PATCH_MOTOR_ARMATURE
    hcs.mMotorArmature = desc->armature > 0.0f ? desc->armature : 0.0f;
#endif

    auto* hinge = static_cast<HingeConstraint*>(hcs.Create(b1, b2));
    if (desc->enable_position_motor) {
        hinge->SetMotorState(EMotorState::PositionAndVelocity);
        hinge->SetTargetAngle(desc->init_target_angle);
        hinge->SetTargetAngularVelocity(0.0f);
    } else {
        hinge->SetMotorState(EMotorState::Off);
    }

    world->physics_system.AddConstraint(hinge);
    uint32_t cid = world->next_constraint_id++;
    world->constraints[cid] = hinge;
    return cid;
}

SAI_JOLT_API int32_t sai_jolt_constraint_hinge_set_motor_target(SaiJoltWorld* world, SaiJoltConstraintId cid, float target_angle, float target_vel) {
    if (!world) return -1;
    auto it = world->constraints.find(cid);
    if (it == world->constraints.end() || it->second->GetSubType() != EConstraintSubType::Hinge) return -2;
    auto* hinge = static_cast<HingeConstraint*>(it->second.GetPtr());
    hinge->SetTargetAngle(target_angle);
    hinge->SetTargetAngularVelocity(target_vel);
    return 0;
}

SAI_JOLT_API int32_t sai_jolt_constraint_hinge_get_angle(const SaiJoltWorld* world, SaiJoltConstraintId cid, float* out_angle) {
    if (!world || !out_angle) return -1;
    auto it = world->constraints.find(cid);
    if (it == world->constraints.end() || it->second->GetSubType() != EConstraintSubType::Hinge) return -2;
    const auto* hinge = static_cast<const HingeConstraint*>(it->second.GetPtr());
    *out_angle = hinge->GetCurrentAngle();
    return 0;
}

SAI_JOLT_API SaiJoltConstraintId sai_jolt_constraint_point_create(SaiJoltWorld* world, const SaiJoltPointConstraintDesc* desc) {
    if (!world || !desc) return SAI_JOLT_INVALID_CONSTRAINT;
    BodyID ids[2] = { BodyID(desc->body1), BodyID(desc->body2) };
    BodyLockMultiWrite lock(world->physics_system.GetBodyLockInterface(), ids, 2);
    Body* b1_ptr = lock.GetBody(0);
    Body* b2_ptr = lock.GetBody(1);
    if (!b1_ptr || !b2_ptr) return SAI_JOLT_INVALID_CONSTRAINT;

    Body &b1 = *b1_ptr;
    Body &b2 = *b2_ptr;
    PointConstraintSettings pcs;
    pcs.mSpace = EConstraintSpace::LocalToBodyCOM;
    pcs.mPoint1 = RVec3(to_vec3(desc->anchor1) - b1.GetShape()->GetCenterOfMass());
    pcs.mPoint2 = RVec3(to_vec3(desc->anchor2) - b2.GetShape()->GetCenterOfMass());
    pcs.mNumVelocityStepsOverride = desc->num_velocity_steps_override;
    pcs.mNumPositionStepsOverride = desc->num_position_steps_override;

    TwoBodyConstraint* c = pcs.Create(b1, b2);
    world->physics_system.AddConstraint(c);
    uint32_t cid = world->next_constraint_id++;
    world->constraints[cid] = c;
    return cid;
}

SAI_JOLT_API SaiJoltConstraintId sai_jolt_constraint_fixed_create(SaiJoltWorld* world, SaiJoltBodyId body1, SaiJoltBodyId body2) {
    if (!world) return SAI_JOLT_INVALID_CONSTRAINT;
    BodyID ids[2] = { BodyID(body1), BodyID(body2) };
    BodyLockMultiWrite lock(world->physics_system.GetBodyLockInterface(), ids, 2);
    Body* b1_ptr = lock.GetBody(0);
    Body* b2_ptr = lock.GetBody(1);
    if (!b1_ptr || !b2_ptr) return SAI_JOLT_INVALID_CONSTRAINT;

    FixedConstraintSettings fcs;
    fcs.mSpace = EConstraintSpace::WorldSpace;
    fcs.mAutoDetectPoint = true;
    TwoBodyConstraint* c = fcs.Create(*b1_ptr, *b2_ptr);
    world->physics_system.AddConstraint(c);
    uint32_t cid = world->next_constraint_id++;
    world->constraints[cid] = c;
    return cid;
}

SAI_JOLT_API void sai_jolt_constraint_destroy(SaiJoltWorld* world, SaiJoltConstraintId cid) {
    if (!world) return;
    auto it = world->constraints.find(cid);
    if (it == world->constraints.end()) return;
    world->physics_system.RemoveConstraint(it->second.GetPtr());
    world->constraints.erase(it);
}

// ---------- Articulation (Goose) API ----------

SAI_JOLT_API SaiJoltArticulation* sai_jolt_articulation_create(SaiJoltWorld* world, const SaiJoltArticulationDesc* desc) {
    if (!world || !desc || !desc->bodies || desc->num_bodies == 0 || desc->num_bodies > SAI_JOLT_MAX_ART_BODIES) {
        return nullptr;
    }
    if (desc->root_body_idx >= desc->num_bodies) return nullptr;

    auto art = std::make_unique<SaiJoltArticulation>();
    art->world = world;
    art->root_body_idx = desc->root_body_idx;
    art->velocity_ema_alpha = (desc->velocity_ema_alpha > 0.0f && desc->velocity_ema_alpha <= 1.0f)
        ? desc->velocity_ema_alpha : 0.5f;
    art->max_positive_mech_power_w = desc->max_positive_mech_power_w > 0.0f ? desc->max_positive_mech_power_w : 0.0f;
    art->has_dynamic_torque_limits = (art->max_positive_mech_power_w > 0.0f);

    const float min_inertia = desc->min_principal_inertia > 0.0f ? desc->min_principal_inertia : 1.0e-6f;
    const uint32_t group_id = desc->collision_group_id != 0 ? desc->collision_group_id : 1u;

    if (desc->disable_self_collision) {
        // Single subgroup 0: same group & same subgroup never collide; collides with all other groups/layers!
        art->group_filter = new GroupFilterTable(1);
        art->group_filter_subgroups = 1;
    } else {
        art->group_filter = new GroupFilterTable(desc->num_bodies);
        art->group_filter_subgroups = desc->num_bodies;
        for (uint32_t h = 0; h < desc->num_hinges; ++h) {
            if (desc->hinges[h].parent_body_idx < desc->num_bodies && desc->hinges[h].child_body_idx < desc->num_bodies) {
                art->group_filter->DisableCollision(desc->hinges[h].parent_body_idx, desc->hinges[h].child_body_idx);
            }
        }
        for (uint32_t p = 0; p < desc->num_point_loops; ++p) {
            if (desc->point_loops[p].body1_idx < desc->num_bodies && desc->point_loops[p].body2_idx < desc->num_bodies) {
                art->group_filter->DisableCollision(desc->point_loops[p].body1_idx, desc->point_loops[p].body2_idx);
            }
        }
    }

    BodyInterface &bi = world->physics_system.GetBodyInterface();
    art->body_ids.reserve(desc->num_bodies);
    art->body_com_locals.reserve(desc->num_bodies);
    art->body_flags.reserve(desc->num_bodies);

    // 1. Spawn all bodies with exact CAD principal inertia & COM alignment
    for (uint32_t i = 0; i < desc->num_bodies; ++i) {
        const SaiJoltArticulationBodyDesc &bd = desc->bodies[i];
        const Shape* raw_shape = (bd.shape && bd.shape->shape) ? bd.shape->shape.GetPtr() : nullptr;
        Vec3 com_local = to_vec3(bd.com_local);
        RefConst<Shape> body_shape = make_com_aligned_shape(raw_shape, com_local, true);

        EMotionType mt = bd.is_fixed ? EMotionType::Static : EMotionType::Dynamic;
        BodyCreationSettings bcs(body_shape, to_rvec3(bd.init_pos), to_quat(bd.init_rot), mt, SAI_JOLT_LAYER_ROBOT);
        bcs.mFriction = bd.friction;
        bcs.mRestitution = bd.restitution;
        bcs.mLinearDamping = 0.0f;
        bcs.mAngularDamping = 0.0f;
        bcs.mAllowSleeping = false;
        bcs.mCollisionGroup = CollisionGroup(art->group_filter, group_id, desc->disable_self_collision ? 0u : i);

        if (mt == EMotionType::Dynamic) {
            bcs.mOverrideMassProperties = EOverrideMassProperties::MassAndInertiaProvided;
            build_floored_inertia_mass_properties(
                std::max(bd.mass_kg, 1.0e-5f),
                bd.inertia_com_3x3,
                min_inertia,
                bcs.mMassPropertiesOverride);
        }

        BodyID id = bi.CreateAndAddBody(bcs, bd.is_fixed ? EActivation::DontActivate : EActivation::Activate);
        if (id.IsInvalid()) {
            // Rollback previously added bodies
            for (const BodyID &prev : art->body_ids) {
                bi.RemoveBody(prev);
                bi.DestroyBody(prev);
            }
            return nullptr;
        }
        art->body_ids.push_back(id);
        art->body_com_locals.push_back(com_local);

        uint8_t flg = 0;
        if (bd.is_left_sole) flg |= 1u;
        if (bd.is_right_sole) flg |= 2u;
        if (bd.is_head_beak) flg |= 4u;
        art->body_flags.push_back(flg);

        if (bd.soil_footprint_area_m2 > 0.0f) {
            world->body_footprints[id.GetIndexAndSequenceNumber()] = bd.soil_footprint_area_m2;
        }
    }

    // 2. Spawn all hinge constraints (18 driven + passive hinges such as beak_hinge / beak_coupler_link)
    const BodyLockInterface &lock_if = world->physics_system.GetBodyLockInterface();
    for (uint32_t h = 0; h < desc->num_hinges; ++h) {
        const SaiJoltArticulationHingeDesc &hd = desc->hinges[h];
        if (hd.parent_body_idx >= desc->num_bodies || hd.child_body_idx >= desc->num_bodies) {
            sai_jolt_articulation_destroy(world, art.release());
            return nullptr;
        }
        BodyID ids[2] = { art->body_ids[hd.parent_body_idx], art->body_ids[hd.child_body_idx] };
        BodyLockMultiWrite lock(lock_if, ids, 2);
        Body* parent_body = lock.GetBody(0);
        Body* child_body = lock.GetBody(1);
        if (!parent_body || !child_body) {
            lock.ReleaseLocks();
            sai_jolt_articulation_destroy(world, art.release());
            return nullptr;
        }

        Vec3 a1 = to_vec3(hd.axis_parent).Normalized();
        Vec3 a2 = to_vec3(hd.axis_child).Normalized();
        Vec3 n1 = normalized_perpendicular(a1);
        Vec3 n2 = normalized_perpendicular(a2);

        HingeConstraintSettings hcs;
        hcs.mSpace = EConstraintSpace::LocalToBodyCOM;
        hcs.mPoint1 = RVec3(to_vec3(hd.pivot_parent) - art->body_com_locals[hd.parent_body_idx]);
        hcs.mPoint2 = RVec3(to_vec3(hd.pivot_child) - art->body_com_locals[hd.child_body_idx]);
        hcs.mHingeAxis1 = a1;
        hcs.mHingeAxis2 = a2;
        hcs.mNormalAxis1 = n1;
        hcs.mNormalAxis2 = n2;
        hcs.mLimitsMin = std::clamp(hd.limit_min, -JPH_PI, 0.0f);
        hcs.mLimitsMax = std::clamp(hd.limit_max, 0.0f, JPH_PI);
        hcs.mNumVelocityStepsOverride = hd.num_velocity_steps_override;
        hcs.mNumPositionStepsOverride = hd.num_position_steps_override;

#if SAI_JOLT_PATCH_MOTOR_ARMATURE
        hcs.mMotorArmature = hd.armature > 0.0f ? hd.armature : 0.0f;
        hcs.mMotorExplicitStiffness = (hd.use_explicit_stiffness != 0);
        hcs.mMotorFrictionLoss = hd.frictionloss > 0.0f ? hd.frictionloss : 0.0f;
#endif

        float total_kd = std::max(hd.kd, 0.0f) + std::max(hd.passive_damping, 0.0f);
        if (hd.is_driven) {
            hcs.mMotorSettings.mSpringSettings = SpringSettings(
                ESpringMode::StiffnessAndDamping,
                std::max(hd.kp, 0.0f),
                total_kd);
            if (hd.max_torque > 0.0f) {
                hcs.mMotorSettings.SetTorqueLimit(hd.max_torque);
            }
        } else if (total_kd > 0.0f) {
            // Passive viscous damping modeled implicitly via damping-only PositionAndVelocity motor
            hcs.mMotorSettings.mSpringSettings = SpringSettings(ESpringMode::StiffnessAndDamping, 0.0f, total_kd);
            hcs.mMotorSettings.SetTorqueLimit(FLT_MAX);
        }

        auto* hinge = static_cast<HingeConstraint*>(hcs.Create(*parent_body, *child_body));
        if (hd.is_driven) {
            hinge->SetMotorState(EMotorState::PositionAndVelocity);
            hinge->SetTargetAngle(std::clamp(hd.init_target, hcs.mLimitsMin, hcs.mLimitsMax));
            hinge->SetTargetAngularVelocity(0.0f);
        } else if (total_kd > 0.0f) {
            hinge->SetMotorState(EMotorState::PositionAndVelocity);
            hinge->SetTargetAngle(0.0f);
            hinge->SetTargetAngularVelocity(0.0f);
        } else {
            hinge->SetMotorState(EMotorState::Off);
        }

        world->physics_system.AddConstraint(hinge);
        art->all_hinges.emplace_back(hinge);

        if (hd.is_driven && art->driven_hinges.size() < SAI_JOLT_MAX_ART_JOINTS) {
            art->driven_hinges.emplace_back(hinge);
            art->driven_limit_min.push_back(hcs.mLimitsMin);
            art->driven_limit_max.push_back(hcs.mLimitsMax);
            art->driven_max_torque.push_back(hd.max_torque > 0.0f ? hd.max_torque : FLT_MAX);
            art->driven_kp.push_back(std::max(hd.kp, 0.0f));
            art->driven_target.push_back(std::clamp(hd.init_target, hcs.mLimitsMin, hcs.mLimitsMax));
            uint32_t ts_n = std::min<uint32_t>(hd.torque_speed_count, SAI_JOLT_MAX_TORQUE_SPEED_PTS);
            art->driven_ts_count.push_back(ts_n);
            std::array<float, SAI_JOLT_MAX_TORQUE_SPEED_PTS> ts_s{};
            std::array<float, SAI_JOLT_MAX_TORQUE_SPEED_PTS> ts_t{};
            for (uint32_t k = 0; k < ts_n; ++k) {
                ts_s[k] = hd.torque_speed_rad_s[k];
                ts_t[k] = hd.torque_speed_nm[k];
            }
            art->driven_ts_speed.push_back(ts_s);
            art->driven_ts_torque.push_back(ts_t);
            if (ts_n >= 2) {
                art->has_dynamic_torque_limits = true;
            }
            art->driven_axis_parent.push_back(a1);
            art->driven_parent_idx.push_back(hd.parent_body_idx);
            art->driven_child_idx.push_back(hd.child_body_idx);
        }
    }

    // 3. Spawn closed-loop PointConstraints (e.g. beak_distal_pin)
    for (uint32_t p = 0; p < desc->num_point_loops; ++p) {
        const SaiJoltArticulationPointLoopDesc &pd = desc->point_loops[p];
        if (pd.body1_idx >= desc->num_bodies || pd.body2_idx >= desc->num_bodies) {
            sai_jolt_articulation_destroy(world, art.release());
            return nullptr;
        }
        BodyID ids[2] = { art->body_ids[pd.body1_idx], art->body_ids[pd.body2_idx] };
        BodyLockMultiWrite lock(lock_if, ids, 2);
        Body* b1_ptr = lock.GetBody(0);
        Body* b2_ptr = lock.GetBody(1);
        if (!b1_ptr || !b2_ptr) {
            lock.ReleaseLocks();
            sai_jolt_articulation_destroy(world, art.release());
            return nullptr;
        }
        PointConstraintSettings pcs;
        pcs.mSpace = EConstraintSpace::LocalToBodyCOM;
        pcs.mPoint1 = RVec3(to_vec3(pd.anchor1) - art->body_com_locals[pd.body1_idx]);
        pcs.mPoint2 = RVec3(to_vec3(pd.anchor2) - art->body_com_locals[pd.body2_idx]);
        pcs.mNumVelocityStepsOverride = pd.num_velocity_steps_override;
        pcs.mNumPositionStepsOverride = pd.num_position_steps_override;

        auto* pc = static_cast<PointConstraint*>(pcs.Create(*b1_ptr, *b2_ptr));
        world->physics_system.AddConstraint(pc);
        art->point_loops.emplace_back(pc);
    }

    // 4. Initialize finite-difference history from spawn state
    art->prev_q.assign(art->driven_hinges.size(), 0.0f);
    art->filt_qvel.assign(art->driven_hinges.size(), 0.0f);
    for (size_t j = 0; j < art->driven_hinges.size(); ++j) {
        art->prev_q[j] = art->driven_hinges[j]->GetCurrentAngle();
    }
    const BodyLockInterfaceNoLock &nolock = world->physics_system.GetBodyLockInterfaceNoLock();
    if (const Body* rb = nolock.TryGetBody(art->body_ids[art->root_body_idx])) {
        art->prev_root_pos = rb->GetPosition();
        art->prev_root_rot = rb->GetRotation().Normalized();
        art->has_prev_pose = true;
    }

    SaiJoltArticulation* raw = art.release();
    world->articulations.push_back(raw);
    world->refresh_solved_tracking();
    return raw;
}

SAI_JOLT_API void sai_jolt_articulation_destroy(SaiJoltWorld* world, SaiJoltArticulation* art) {
    if (!art) return;
    if (world) {
        auto &v = world->articulations;
        v.erase(std::remove(v.begin(), v.end(), art), v.end());

        for (auto &pc : art->point_loops) {
            world->physics_system.RemoveConstraint(pc.GetPtr());
        }
        for (auto &h : art->all_hinges) {
            world->physics_system.RemoveConstraint(h.GetPtr());
        }
        BodyInterface &bi = world->physics_system.GetBodyInterface();
        for (const BodyID &bid : art->body_ids) {
            world->body_footprints.erase(bid.GetIndexAndSequenceNumber());
            if (bi.IsAdded(bid)) bi.RemoveBody(bid);
            bi.DestroyBody(bid);
        }
        world->refresh_solved_tracking();
    }
    delete art;
}

SAI_JOLT_API int32_t sai_jolt_articulation_set_joint_targets(SaiJoltArticulation* art, const float* targets, uint32_t count) {
    return sai_jolt_articulation_set_joint_targets_with_torque_scale(art, targets, count, 1.0f);
}

SAI_JOLT_API int32_t sai_jolt_articulation_set_joint_targets_with_torque_scale(
    SaiJoltArticulation* art,
    const float* targets,
    uint32_t count,
    float torque_scale)
{
    if (!art || !targets) return -1;
    const uint32_t n = std::min<uint32_t>(count, uint32_t(art->driven_hinges.size()));
    const float scale = std::clamp(torque_scale, 0.0f, 1.0f);
    art->torque_scale = scale;
    for (uint32_t j = 0; j < n; ++j) {
        HingeConstraint* h = art->driven_hinges[j].GetPtr();
        float clamped = std::clamp(targets[j], art->driven_limit_min[j], art->driven_limit_max[j]);
        art->driven_target[j] = clamped;
        h->SetTargetAngle(clamped);
        h->SetTargetAngularVelocity(0.0f);
        if (!art->has_dynamic_torque_limits && art->driven_max_torque[j] < FLT_MAX * 0.5f) {
            h->GetMotorSettings().SetTorqueLimit(art->driven_max_torque[j] * scale);
        }
    }
    return 0;
}

SAI_JOLT_API int32_t sai_jolt_articulation_read_state(const SaiJoltArticulation* art, SaiJoltArticulationState* out_state) {
    if (!art || !art->world || !out_state) return -1;
    std::memset(out_state, 0, sizeof(*out_state));

    const BodyLockInterfaceNoLock &lock_if = art->world->physics_system.GetBodyLockInterfaceNoLock();
    const uint32_t nb = uint32_t(art->body_ids.size());
    const uint32_t nj = uint32_t(art->driven_hinges.size());
    out_state->num_bodies = nb;
    out_state->num_driven_joints = nj;

    for (uint32_t i = 0; i < nb; ++i) {
        out_state->body_ids[i] = art->body_ids[i].GetIndexAndSequenceNumber();
        if (const Body* b = lock_if.TryGetBody(art->body_ids[i])) {
            store_rvec3(b->GetPosition(), out_state->body_poses[i].pos);
            store_quat(b->GetRotation().Normalized(), out_state->body_poses[i].rot);
        }
    }

    if (const Body* root = lock_if.TryGetBody(art->body_ids[art->root_body_idx])) {
        RVec3 rpos = root->GetPosition();
        Quat rrot = root->GetRotation().Normalized();
        store_rvec3(rpos, out_state->root_pos);
        store_quat(rrot, out_state->root_rot);

        Vec3 raw_ang_body = rrot.Conjugated() * root->GetAngularVelocity();
        store_vec3(raw_ang_body, out_state->root_angvel_raw_body);
    }

    store_vec3(art->filt_root_linvel_world, out_state->root_linvel_world);
    store_vec3(art->filt_root_angvel_body, out_state->root_angvel_body);

    for (uint32_t j = 0; j < nj; ++j) {
        out_state->qpos[j] = art->driven_hinges[j]->GetCurrentAngle();
        out_state->qvel[j] = art->filt_qvel[j];

        const Body* pb = lock_if.TryGetBody(art->body_ids[art->driven_parent_idx[j]]);
        const Body* cb = lock_if.TryGetBody(art->body_ids[art->driven_child_idx[j]]);
        if (pb && cb) {
            Vec3 axis_w = pb->GetRotation() * art->driven_axis_parent[j];
            out_state->qvel_raw[j] = (cb->GetAngularVelocity() - pb->GetAngularVelocity()).Dot(axis_w);
        }
    }

    out_state->left_sole_force_n = art->last_left_sole_force_n;
    out_state->right_sole_force_n = art->last_right_sole_force_n;
    out_state->head_beak_force_n = art->last_head_beak_force_n;
    out_state->left_sole_contacts = art->last_left_sole_contacts;
    out_state->right_sole_contacts = art->last_right_sole_contacts;
    return 0;
}

SAI_JOLT_API int32_t sai_jolt_articulation_disable_self_pair(
    SaiJoltArticulation* art,
    uint32_t body_idx_a,
    uint32_t body_idx_b)
{
    if (!art) return -1;
    const uint32_t nb = uint32_t(art->body_ids.size());
    if (body_idx_a >= nb || body_idx_b >= nb) return -2;
    if (body_idx_a == body_idx_b) return 0;
    if (art->group_filter != nullptr && art->group_filter_subgroups > std::max(body_idx_a, body_idx_b)) {
        art->group_filter->DisableCollision(body_idx_a, body_idx_b);
        if (art->world != nullptr) {
            BodyInterface &bi = art->world->physics_system.GetBodyInterface();
            bi.InvalidateContactCache(art->body_ids[body_idx_a]);
            bi.InvalidateContactCache(art->body_ids[body_idx_b]);
        }
    }
    return 0;
}

// ---------- Nested Multi-Rate Proxy API ----------

SAI_JOLT_API SaiJoltBodyId sai_jolt_proxy_create(
    SaiJoltWorld* micro_world,
    const SaiJoltShape* shared_shape,
    const double init_pos[3],
    const float init_rot[4],
    float friction,
    float restitution)
{
    if (!micro_world || !shared_shape || !shared_shape->shape || !init_pos || !init_rot) {
        return SAI_JOLT_INVALID_BODY;
    }
    // Zero-copy share RefConst<Shape> directly from World_Macro into World_Micro!
    BodyCreationSettings bcs(
        shared_shape->shape.GetPtr(),
        to_rvec3(init_pos),
        to_quat(init_rot),
        EMotionType::Kinematic,
        SAI_JOLT_LAYER_KINEMATIC_PROXY);
    bcs.mFriction = friction;
    bcs.mRestitution = restitution;
    bcs.mAllowSleeping = false;
    BodyID id = micro_world->physics_system.GetBodyInterface().CreateAndAddBody(bcs, EActivation::Activate);
    return id.IsInvalid() ? SAI_JOLT_INVALID_BODY : id.GetIndexAndSequenceNumber();
}

SAI_JOLT_API int32_t sai_jolt_world_step_nested(
    SaiJoltWorld* micro_world,
    const SaiJoltBodyId* proxy_ids,
    const SaiJoltBodyPose* t0_poses,
    const SaiJoltBodyPose* t1_poses,
    uint32_t num_proxies,
    uint32_t substeps,
    float dt_macro,
    SaiJoltProxyImpulse* out_proxy_impulses)
{
    if (!micro_world || substeps == 0 || dt_macro <= 0.0f || !std::isfinite(dt_macro)) return -1;
    if (num_proxies > 0 && (!proxy_ids || !t0_poses || !t1_poses)) return -2;

    const float dt_micro = dt_macro / float(substeps);
    BodyInterface &bi = micro_world->physics_system.GetBodyInterface();

    // Prepare nested proxy impulse accumulators
    {
        std::lock_guard<std::mutex> lock(micro_world->solved_mutex);
        micro_world->nested_proxy_accum.clear();
        micro_world->watched_proxy_ids.clear();
        for (uint32_t i = 0; i < num_proxies; ++i) {
            if (proxy_ids[i] != SAI_JOLT_INVALID_BODY) {
                micro_world->watched_proxy_ids[proxy_ids[i]] = 1;
            }
        }
        micro_world->nested_recording = (num_proxies > 0);
    }
    micro_world->refresh_solved_tracking();

    // Ensure proxies start at t0_poses (handles step 0 or external reset cleanly without breaking warm contacts when already aligned)
    std::vector<RVec3> p0s(num_proxies), p1s(num_proxies);
    std::vector<Quat> q0s(num_proxies), q1s(num_proxies);
    for (uint32_t i = 0; i < num_proxies; ++i) {
        p0s[i] = to_rvec3(t0_poses[i].pos);
        p1s[i] = to_rvec3(t1_poses[i].pos);
        q0s[i] = to_quat(t0_poses[i].rot);
        q1s[i] = to_quat(t1_poses[i].rot);
        // Ensure shortest-arc SLERP
        if (q0s[i].Dot(q1s[i]) < 0.0f) {
            q1s[i] = -q1s[i];
        }
        if (proxy_ids[i] != SAI_JOLT_INVALID_BODY) {
            BodyID bid(proxy_ids[i]);
            RVec3 cur_p;
            Quat cur_q;
            bi.GetPositionAndRotation(bid, cur_p, cur_q);
            if ((cur_p - p0s[i]).LengthSq() > Real(1.0e-8) || std::abs(cur_q.Dot(q0s[i])) < 0.999999f) {
                bi.SetPositionAndRotation(bid, p0s[i], q0s[i], EActivation::Activate);
            }
        }
    }

    // Advance N micro-substeps with smooth kinematic interpolation (lerp + slerp)
    int32_t rc = 0;
    for (uint32_t k = 0; k < substeps; ++k) {
        double frac = double(k + 1) / double(substeps);
        for (uint32_t i = 0; i < num_proxies; ++i) {
            if (proxy_ids[i] == SAI_JOLT_INVALID_BODY) continue;
            RVec3 target_p = p0s[i] + Real(frac) * (p1s[i] - p0s[i]);
            Quat target_q = q0s[i].SLERP(q1s[i], float(frac)).Normalized();
            bi.MoveKinematic(BodyID(proxy_ids[i]), target_p, target_q, dt_micro);
        }

        rc = micro_world->step_single_substep(dt_micro);
        if (rc != 0) break;
    }

    // Export accumulated exact contact impulses exerted ON each proxy back to caller
    {
        std::lock_guard<std::mutex> lock(micro_world->solved_mutex);
        if (out_proxy_impulses) {
            for (uint32_t i = 0; i < num_proxies; ++i) {
                SaiJoltProxyImpulse &out = out_proxy_impulses[i];
                std::memset(&out, 0, sizeof(out));
                out.proxy_body_id = proxy_ids[i];
                auto it = micro_world->nested_proxy_accum.find(proxy_ids[i]);
                if (it != micro_world->nested_proxy_accum.end()) {
                    store_vec3(it->second.linear_impulse, out.linear_impulse);
                    store_vec3(it->second.angular_impulse, out.angular_impulse);
                    out.total_normal_impulse = it->second.normal_impulse;
                    out.contact_events = it->second.manifold_count;
                }
            }
        }
        micro_world->nested_recording = false;
        micro_world->watched_proxy_ids.clear();
    }
    micro_world->refresh_solved_tracking();
    return rc;
}

// ---------- Perception Raycasters ----------

SAI_JOLT_API int32_t sai_jolt_cast_height_scan_17x11(
    const SaiJoltWorld* world,
    const double root_pos_engine[3],
    float yaw_rad,
    float ray_start_above_root_m,
    float ray_length_m,
    float min_rel_h,
    float max_rel_h,
    float out_heights_187[SAI_JOLT_HEIGHT_SCAN_DIM])
{
    if (!world || !root_pos_engine || !out_heights_187 || ray_length_m <= 0.0f) return -1;

    constexpr uint32_t kWalkableMask =
        (1u << SAI_JOLT_LAYER_STATIC_FLOOR) |
        (1u << SAI_JOLT_LAYER_DYNAMIC_TERRAIN) |
        (1u << SAI_JOLT_LAYER_MACRO_VEHICLE) |
        (1u << SAI_JOLT_LAYER_KINEMATIC_PROXY);

    LayerMaskBroadPhaseFilter bp_filter(kWalkableMask);
    LayerMaskObjectFilter obj_filter(kWalkableMask);
    const NarrowPhaseQuery &npq = world->physics_system.GetNarrowPhaseQuery();

    const double rx = root_pos_engine[0];
    const double ry = root_pos_engine[1];
    const double rz = root_pos_engine[2];
    const double start_y = ry + double(ray_start_above_root_m);
    const double sy = std::sin(double(yaw_rad));
    const double cy = std::cos(double(yaw_rad));
    const Vec3 dir_vec(0.0f, -ray_length_m, 0.0f);

    // Exact Goose V3 17x11 grid:
    // lx in [-0.40, +1.20] step 0.10 (17 forward/aft), ly in [-0.50, +0.50] step 0.10 (11 left/right in source Y-left)
    // Engine Y-up mapping: ex = rx + cy*lx - sy*ly, ez = rz - sy*lx - cy*ly
    for (uint32_t ix = 0; ix < SAI_JOLT_HEIGHT_SCAN_NX; ++ix) {
        const double lx = -0.40 + 0.10 * double(ix);
        for (uint32_t iy = 0; iy < SAI_JOLT_HEIGHT_SCAN_NY; ++iy) {
            const double ly = -0.50 + 0.10 * double(iy);
            const double ex = rx + cy * lx - sy * ly;
            const double ez = rz - sy * lx - cy * ly;

            RRayCast ray(RVec3(Real(ex), Real(start_y), Real(ez)), dir_vec);
            RayCastResult hit;
            float val = min_rel_h;
            if (npq.CastRay(ray, hit, bp_filter, obj_filter)) {
                double hit_y = start_y - double(hit.mFraction) * double(ray_length_m);
                val = std::clamp(float(hit_y - ry), min_rel_h, max_rel_h);
            }
            out_heights_187[ix * SAI_JOLT_HEIGHT_SCAN_NY + iy] = val;
        }
    }
    return 0;
}

SAI_JOLT_API int32_t sai_jolt_cast_ray(
    const SaiJoltWorld* world,
    const double origin[3],
    const float dir_len[3],
    uint32_t layer_mask,
    SaiJoltRayHit* out_hit)
{
    if (!world || !origin || !dir_len || !out_hit) return -1;
    std::memset(out_hit, 0, sizeof(*out_hit));
    out_hit->body_id = SAI_JOLT_INVALID_BODY;

    LayerMaskBroadPhaseFilter bp_filter(layer_mask);
    LayerMaskObjectFilter obj_filter(layer_mask);
    RRayCast ray(to_rvec3(origin), to_vec3(dir_len));
    RayCastResult hit;
    if (world->physics_system.GetNarrowPhaseQuery().CastRay(ray, hit, bp_filter, obj_filter)) {
        out_hit->hit = 1;
        out_hit->body_id = hit.mBodyID.GetIndexAndSequenceNumber();
        out_hit->fraction = hit.mFraction;
        RVec3 p = ray.GetPointOnRay(hit.mFraction);
        store_rvec3(p, out_hit->hit_pos);

        BodyLockRead lock(world->physics_system.GetBodyLockInterface(), hit.mBodyID);
        if (lock.Succeeded()) {
            const Body &b = lock.GetBody();
            out_hit->object_layer = uint32_t(b.GetObjectLayer());
            store_vec3(b.GetWorldSpaceSurfaceNormal(hit.mSubShapeID2, p), out_hit->hit_normal);
        }
    }
    return 0;
}

// ---------- Soil Bearing Grid Hook (P2-P4) ----------

SAI_JOLT_API int32_t sai_jolt_world_set_soil_grid(SaiJoltWorld* world, const SaiJoltSoilGridDesc* desc) {
    if (!world || !desc) return -1;
    SoilGridState &sg = world->soil_grid;
    sg.enabled = true;
    sg.terrain_body_id = (desc->terrain_body_id == SAI_JOLT_INVALID_BODY)
        ? BodyID() : BodyID(desc->terrain_body_id);
    sg.origin_x = desc->origin_x;
    sg.origin_z = desc->origin_z;
    sg.cell_size = desc->cell_size > 0.0f ? desc->cell_size : 0.125f;
    sg.cells_x = desc->cells_x;
    sg.cells_z = desc->cells_z;
    sg.default_max_pressure_pa = (desc->default_max_pressure_pa > 0.0f) ? desc->default_max_pressure_pa : FLT_MAX;
    sg.default_stiffness_pa_per_m = std::max(desc->default_stiffness_pa_per_m, 0.0f);
    sg.default_damping_pa_s_per_m = std::max(desc->default_damping_pa_s_per_m, 0.0f);
    sg.default_footprint_area_m2 = std::max(desc->default_footprint_area_m2, 0.0f);

    const size_t total = size_t(desc->cells_x) * size_t(desc->cells_z);
    sg.max_pressure_pa.clear();
    sg.stiffness_pa_per_m.clear();
    sg.damping_pa_s_per_m.clear();
    if (total > 0) {
        if (desc->max_pressure_pa) sg.max_pressure_pa.assign(desc->max_pressure_pa, desc->max_pressure_pa + total);
        if (desc->stiffness_pa_per_m) sg.stiffness_pa_per_m.assign(desc->stiffness_pa_per_m, desc->stiffness_pa_per_m + total);
        if (desc->damping_pa_s_per_m) sg.damping_pa_s_per_m.assign(desc->damping_pa_s_per_m, desc->damping_pa_s_per_m + total);
    }
    return 0;
}

SAI_JOLT_API void sai_jolt_world_clear_soil_grid(SaiJoltWorld* world) {
    if (!world) return;
    world->soil_grid = SoilGridState{};
}

} // extern "C"
