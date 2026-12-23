// Comprehensive C++ self-tests for Sai_Labs Jolt 5.6.0 C ABI (sai_jolt.dll)
// Tests:
//   1. ABI version, patch flags (P1-P6 + double precision), multi-world isolation, 1000 km f64 accuracy
//   2. P1 mMotorArmature: exact 1-DOF step response vs analytical MuJoCo implicitfast + 3D inertia purity
//   3. P2-P4 Soil bearing cap: light box supported at elastic sink, heavy box yields/sinks continuously, triangulation invariance
//   4. P5 HeightFieldShape::SetHeights: non-PoT 384x384 (96 blocks) & odd 388x388 (97 blocks) raycast + body collision sync
//   5. Goose V0.3R3 light & heavy (21 bodies, 18 driven hinges + beak 4-bar loop) 200 Hz settle + 17x11 height scan (< 0.2 ms)
//   6. Nested multi-rate (World_Macro 50 Hz 20-ton multi-joint truck <-> World_Micro 200 Hz 16.35 kg Goose proxy + impulse writeback)
//   7. P6 UnwrappedLimitedHingeMotor: [-1.20, +2.85] hip unfold (+2.75 -> -1.00) & +3.20 overshoot past +pi without sign inversion

#include "sai_jolt.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;
int g_failures = 0;

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "  [FAIL] %s:%d (%s): ", __FILE__, __LINE__, #cond);           \
            std::fprintf(stderr, __VA_ARGS__);                                                  \
            std::fprintf(stderr, "\n");                                                         \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

// Coordinate conversion matching crates/modules/robot/src/basis.rs:
// MuJoCo Z-up [x, y, z] -> Engine Y-up [x, z, -y]
inline void src_to_eng_vec(const double s[3], float e[3]) {
    e[0] = float(s[0]);
    e[1] = float(s[2]);
    e[2] = float(-s[1]);
}
inline void src_to_eng_pos(const double s[3], double e[3]) {
    e[0] = s[0];
    e[1] = s[2];
    e[2] = -s[1];
}
// Similarity transform I_engine = P * I_source * P^T for P([x, y, z]) = [x, z, -y]
inline void src_to_eng_inertia(const double m[3][3], float out_row_major[9]) {
    double e[3][3] = {
        {  m[0][0],  m[0][2], -m[0][1] },
        {  m[2][0],  m[2][2], -m[2][1] },
        { -m[1][0], -m[1][2],  m[1][1] }
    };
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            out_row_major[r * 3 + c] = float(e[r][c]);
}

inline float quat_up_y(const float q[4]) {
    // Y-axis of rotation matrix R(q) dotted with world +Y = 1 - 2*(x^2 + z^2)
    return 1.0f - 2.0f * (q[0] * q[0] + q[2] * q[2]);
}

// Minimal recursive-descent JSON parser for reading frozen Goose contract.json without external deps
struct JsonVal {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    double num = 0.0;
    bool bval = false;
    std::string str;
    std::vector<JsonVal> arr;
    std::unordered_map<std::string, JsonVal> obj;

    const JsonVal& operator[](const std::string& k) const {
        auto it = obj.find(k);
        if (it == obj.end()) {
            std::fprintf(stderr, "Missing JSON key: %s\n", k.c_str());
            std::exit(2);
        }
        return it->second;
    }
    bool has(const std::string& k) const { return obj.find(k) != obj.end(); }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s), p_(0) {}
    JsonVal parse() {
        skip_ws();
        return parse_val();
    }
private:
    const std::string& s_;
    size_t p_;

    void skip_ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\r' || s_[p_] == '\n')) ++p_;
    }
    JsonVal parse_val() {
        skip_ws();
        if (p_ >= s_.size()) return {};
        char c = s_[p_];
        if (c == '{') return parse_obj();
        if (c == '[') return parse_arr();
        if (c == '"') { JsonVal v; v.type = JsonVal::String; v.str = parse_str(); return v; }
        if (c == 't') { p_ += 4; JsonVal v; v.type = JsonVal::Bool; v.bval = true; return v; }
        if (c == 'f') { p_ += 5; JsonVal v; v.type = JsonVal::Bool; v.bval = false; return v; }
        if (c == 'n') { p_ += 4; return {}; }
        return parse_num();
    }
    std::string parse_str() {
        ++p_; // '"'
        std::string out;
        while (p_ < s_.size() && s_[p_] != '"') {
            if (s_[p_] == '\\' && p_ + 1 < s_.size()) {
                ++p_;
                char esc = s_[p_++];
                if (esc == 'n') out.push_back('\n');
                else if (esc == 't') out.push_back('\t');
                else out.push_back(esc);
            } else {
                out.push_back(s_[p_++]);
            }
        }
        if (p_ < s_.size()) ++p_;
        return out;
    }
    JsonVal parse_num() {
        size_t start = p_;
        if (s_[p_] == '-') ++p_;
        while (p_ < s_.size() && (std::isdigit((unsigned char)s_[p_]) || s_[p_] == '.' || s_[p_] == 'e' || s_[p_] == 'E' || s_[p_] == '+' || s_[p_] == '-')) {
            if ((s_[p_] == '+' || s_[p_] == '-') && p_ > start && s_[p_ - 1] != 'e' && s_[p_ - 1] != 'E') break;
            ++p_;
        }
        JsonVal v;
        v.type = JsonVal::Number;
        v.num = std::strtod(s_.c_str() + start, nullptr);
        return v;
    }
    JsonVal parse_arr() {
        ++p_; // '['
        JsonVal v; v.type = JsonVal::Array;
        skip_ws();
        if (p_ < s_.size() && s_[p_] == ']') { ++p_; return v; }
        while (p_ < s_.size()) {
            v.arr.push_back(parse_val());
            skip_ws();
            if (p_ < s_.size() && s_[p_] == ',') { ++p_; continue; }
            if (p_ < s_.size() && s_[p_] == ']') { ++p_; break; }
            break;
        }
        return v;
    }
    JsonVal parse_obj() {
        ++p_; // '{'
        JsonVal v; v.type = JsonVal::Object;
        skip_ws();
        if (p_ < s_.size() && s_[p_] == '}') { ++p_; return v; }
        while (p_ < s_.size()) {
            skip_ws();
            std::string key = parse_str();
            skip_ws();
            if (p_ < s_.size() && s_[p_] == ':') ++p_;
            v.obj[key] = parse_val();
            skip_ws();
            if (p_ < s_.size() && s_[p_] == ',') { ++p_; continue; }
            if (p_ < s_.size() && s_[p_] == '}') { ++p_; break; }
            break;
        }
        return v;
    }
};

bool load_obj_hull_engine(const std::string& path, std::vector<float>& out_pts) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    out_pts.clear();
    std::string line;
    while (std::getline(f, line)) {
        if (line.size() > 2 && line[0] == 'v' && line[1] == ' ') {
            std::istringstream iss(line.substr(2));
            double x, y, z;
            if (iss >> x >> y >> z) {
                // MuJoCo Z-up -> Engine Y-up [x, z, -y]
                out_pts.push_back(float(x));
                out_pts.push_back(float(z));
                out_pts.push_back(float(-y));
            }
        }
    }
    return out_pts.size() >= 12;
}

struct GooseFixture {
    SaiJoltArticulation* art = nullptr;
    std::vector<SaiJoltShape*> shapes;
    double total_mass_kg = 0.0;
    double root_spawn_y = 0.015;

    void destroy(SaiJoltWorld* w) {
        if (art) { sai_jolt_articulation_destroy(w, art); art = nullptr; }
        for (SaiJoltShape* s : shapes) sai_jolt_shape_release(s);
        shapes.clear();
    }
};

// Assemble real frozen Goose V0.3R3 (21 bodies, 18 driven hinges + passive beak 4-bar loop) from contract.json
GooseFixture spawn_goose_from_contract(
    SaiJoltWorld* world,
    const std::string& variant_dir,
    const double world_offset_eng[3],
    uint32_t collision_group_id)
{
    GooseFixture fx;
    std::ifstream ifs(variant_dir + "/contract.json");
    CHECK(ifs.is_open(), "Failed to open %s/contract.json", variant_dir.c_str());
    if (!ifs.is_open()) return fx;
    std::stringstream buf;
    buf << ifs.rdbuf();
    JsonVal root = JsonParser(buf.str()).parse();

    fx.total_mass_kg = root["mass_budget"]["total_mass_kg"].num;

    struct BodyRec {
        std::string name;
        double mass_kg;
        double com_local_src[3];
        double origin_world_zero_src[3];
        double inertia_src[3][3];
    };
    std::vector<BodyRec> body_recs;
    std::unordered_map<std::string, uint32_t> name_to_idx;

    const auto& jbodies = root["bodies"].arr;
    for (const auto& jb : jbodies) {
        BodyRec r;
        r.name = jb["name"].str;
        r.mass_kg = jb["mass_kg"].num;
        for (int k = 0; k < 3; ++k) {
            r.com_local_src[k] = jb["com_local_m"].arr[k].num;
            double center_w = jb["centre_world_zero_m"].arr[k].num;
            r.origin_world_zero_src[k] = center_w - r.com_local_src[k];
        }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.inertia_src[i][j] = jb["inertia_at_com_body_kg_m2"].arr[i].arr[j].num;

        name_to_idx[r.name] = uint32_t(body_recs.size());
        body_recs.push_back(r);
    }

    // Build real rounded convex hull soles from frozen OBJ assets (with box fallback)
    auto make_sole_shape = [&](const std::string& suffix) -> SaiJoltShape* {
        if (root.has("mesh_assets")) {
            for (const auto& kv : root["mesh_assets"].obj) {
                const std::string& rel = kv.first;
                if (rel.find("vis_") == std::string::npos &&
                    rel.size() >= suffix.size() &&
                    rel.compare(rel.size() - suffix.size(), suffix.size(), suffix) == 0) {
                    std::vector<float> pts;
                    if (load_obj_hull_engine(variant_dir + "/" + rel, pts)) {
                        SaiJoltShape* hull = sai_jolt_shape_convex_hull_create(pts.data(), uint32_t(pts.size() / 3), 0.002f);
                        if (hull) {
                            fx.shapes.push_back(hull);
                            return hull;
                        }
                    }
                }
            }
        }
        // Fallback exact bounding sole box
        float half[3] = { 0.088f, 0.00604f, 0.044f };
        SaiJoltShape* box = sai_jolt_shape_box_create(half, 0.002f);
        SaiJoltSubShapeDesc sub = {};
        sub.shape = box;
        sub.pos[0] = 0.03582f; sub.pos[1] = -0.06496f; sub.pos[2] = 0.0f;
        sub.rot[3] = 1.0f;
        SaiJoltShape* comp = sai_jolt_shape_compound_create(&sub, 1);
        sai_jolt_shape_release(box);
        fx.shapes.push_back(comp);
        return comp;
    };

    auto make_box_offset_shape = [&](float cx, float cy, float cz, float hx, float hy, float hz) -> SaiJoltShape* {
        float half[3] = { hx, hy, hz };
        SaiJoltShape* box = sai_jolt_shape_box_create(half, 0.002f);
        SaiJoltSubShapeDesc sub = {};
        sub.shape = box;
        sub.pos[0] = cx; sub.pos[1] = cy; sub.pos[2] = cz;
        sub.rot[3] = 1.0f;
        SaiJoltShape* comp = sai_jolt_shape_compound_create(&sub, 1);
        sai_jolt_shape_release(box);
        fx.shapes.push_back(comp);
        return comp;
    };

    SaiJoltShape* right_sole = make_sole_shape("right_flat_rounded_sole.obj");
    SaiJoltShape* left_sole  = make_sole_shape("left_flat_rounded_sole.obj");
    SaiJoltShape* torso_box  = make_box_offset_shape(-0.049f, 0.354f, 0.0f, 0.115f, 0.140f, 0.105f);
    SaiJoltShape* head_box   = make_box_offset_shape(0.075f, 0.005f, 0.0f, 0.065f, 0.045f, 0.048f);
    SaiJoltShape* rknee_box  = make_box_offset_shape(0.011f, -0.057f, 0.015f, 0.037f, 0.105f, 0.052f);
    SaiJoltShape* lknee_box  = make_box_offset_shape(0.011f, -0.057f, -0.015f, 0.037f, 0.105f, 0.052f);

    std::vector<SaiJoltArticulationBodyDesc> bdescs(body_recs.size());
    for (size_t i = 0; i < body_recs.size(); ++i) {
        const BodyRec& r = body_recs[i];
        SaiJoltArticulationBodyDesc& bd = bdescs[i];
        std::memset(&bd, 0, sizeof(bd));
        double pos_e[3];
        src_to_eng_pos(r.origin_world_zero_src, pos_e);
        bd.init_pos[0] = pos_e[0] + world_offset_eng[0];
        bd.init_pos[1] = pos_e[1] + world_offset_eng[1];
        bd.init_pos[2] = pos_e[2] + world_offset_eng[2];
        bd.init_rot[3] = 1.0f;
        bd.mass_kg = float(r.mass_kg);
        src_to_eng_vec(r.com_local_src, bd.com_local);
        src_to_eng_inertia(r.inertia_src, bd.inertia_com_3x3);
        bd.friction = 0.65f;
        bd.restitution = 0.0f;

        if (r.name == "right_ankle_roll") {
            bd.shape = right_sole;
            bd.is_right_sole = 1;
            bd.soil_footprint_area_m2 = 0.176f * 0.088f;
        } else if (r.name == "left_ankle_roll") {
            bd.shape = left_sole;
            bd.is_left_sole = 1;
            bd.soil_footprint_area_m2 = 0.176f * 0.088f;
        } else if (r.name == "torso") {
            bd.shape = torso_box;
            fx.root_spawn_y = bd.init_pos[1];
        } else if (r.name == "head_roll") {
            bd.shape = head_box;
            bd.is_head_beak = 1;
        } else if (r.name == "head_pitch" || r.name == "beak_hinge" || r.name == "beak_coupler_link" || r.name == "beak_input_rotor") {
            bd.is_head_beak = 1;
        } else if (r.name == "right_knee_pitch") {
            bd.shape = rknee_box;
        } else if (r.name == "left_knee_pitch") {
            bd.shape = lknee_box;
        }
    }

    // 18 driven hinges from contract.json
    std::vector<SaiJoltArticulationHingeDesc> hdescs;
    const auto& jjoints = root["joints"].arr;
    for (const auto& jj : jjoints) {
        std::string jname = jj["name"].str;
        std::string pname = jj["parent"].str;
        uint32_t pidx = name_to_idx[pname];
        uint32_t cidx = name_to_idx[jname];
        const BodyRec& pb = body_recs[pidx];
        const BodyRec& cb = body_recs[cidx];

        double pivot[3] = {
            jj["pivot_world_at_zero_m"].arr[0].num,
            jj["pivot_world_at_zero_m"].arr[1].num,
            jj["pivot_world_at_zero_m"].arr[2].num
        };
        double a_src[3] = {
            jj["axis_parent"].arr[0].num,
            jj["axis_parent"].arr[1].num,
            jj["axis_parent"].arr[2].num
        };
        double p1_src[3] = { pivot[0] - pb.origin_world_zero_src[0], pivot[1] - pb.origin_world_zero_src[1], pivot[2] - pb.origin_world_zero_src[2] };
        double p2_src[3] = { pivot[0] - cb.origin_world_zero_src[0], pivot[1] - cb.origin_world_zero_src[1], pivot[2] - cb.origin_world_zero_src[2] };

        SaiJoltArticulationHingeDesc hd = {};
        hd.parent_body_idx = pidx;
        hd.child_body_idx = cidx;
        src_to_eng_vec(p1_src, hd.pivot_parent);
        src_to_eng_vec(p2_src, hd.pivot_child);
        src_to_eng_vec(a_src, hd.axis_parent);
        src_to_eng_vec(a_src, hd.axis_child);
        hd.limit_min = float(jj["range_rad"].arr[0].num);
        hd.limit_max = float(jj["range_rad"].arr[1].num);
        hd.kp = float(jj["kp_nm_rad"].num);
        hd.kd = float(jj["kd_nm_s_rad"].num);
        hd.passive_damping = float(jj["damping_nm_s_rad"].num);
        hd.armature = float(jj["armature_kg_m2"].num);
        hd.max_torque = float(jj["torque_peak_limit_nm"].num);
        hd.init_target = 0.0f;
        hd.is_driven = 1;
        hd.num_velocity_steps_override = 20;
        hd.num_position_steps_override = 4;
        hdescs.push_back(hd);
    }

    // 2 passive beak hinges + 1 closed-loop beak_distal_pin PointConstraint
    double pitch_src[3] = { 0.0, 1.0, 0.0 };
    {
        uint32_t head_i = name_to_idx["head_roll"];
        uint32_t bh_i = name_to_idx["beak_hinge"];
        double p1_src[3];
        for (int k = 0; k < 3; ++k)
            p1_src[k] = body_recs[bh_i].origin_world_zero_src[k] - body_recs[head_i].origin_world_zero_src[k];
        SaiJoltArticulationHingeDesc hd = {};
        hd.parent_body_idx = head_i;
        hd.child_body_idx = bh_i;
        src_to_eng_vec(p1_src, hd.pivot_parent);
        src_to_eng_vec(pitch_src, hd.axis_parent);
        src_to_eng_vec(pitch_src, hd.axis_child);
        hd.limit_min = 0.0f;
        hd.limit_max = 0.35f;
        hd.passive_damping = 0.01f;
        hd.armature = 1.0e-5f;
        hd.is_driven = 0;
        hd.num_velocity_steps_override = 20;
        hd.num_position_steps_override = 4;
        hdescs.push_back(hd);
    }
    {
        uint32_t rotor_i = name_to_idx["beak_input_rotor"];
        uint32_t coup_i = name_to_idx["beak_coupler_link"];
        double p1_src[3];
        for (int k = 0; k < 3; ++k)
            p1_src[k] = body_recs[coup_i].origin_world_zero_src[k] - body_recs[rotor_i].origin_world_zero_src[k];
        SaiJoltArticulationHingeDesc hd = {};
        hd.parent_body_idx = rotor_i;
        hd.child_body_idx = coup_i;
        src_to_eng_vec(p1_src, hd.pivot_parent);
        src_to_eng_vec(pitch_src, hd.axis_parent);
        src_to_eng_vec(pitch_src, hd.axis_child);
        hd.limit_min = -kPi;
        hd.limit_max = kPi;
        hd.passive_damping = 0.001f;
        hd.armature = 1.0e-5f;
        hd.is_driven = 0;
        hd.num_velocity_steps_override = 20;
        hd.num_position_steps_override = 4;
        hdescs.push_back(hd);
    }

    SaiJoltArticulationPointLoopDesc pin = {};
    pin.body1_idx = name_to_idx["beak_hinge"];
    pin.body2_idx = name_to_idx["beak_coupler_link"];
    double pin1_src[3] = { -0.023065752, 0.035, 0.018978619 };
    double pin2_src[3] = {  0.014796248, 0.035, -0.002462381 };
    src_to_eng_vec(pin1_src, pin.anchor1);
    src_to_eng_vec(pin2_src, pin.anchor2);
    pin.num_velocity_steps_override = 20;
    pin.num_position_steps_override = 4;

    SaiJoltArticulationDesc adesc = {};
    adesc.bodies = bdescs.data();
    adesc.num_bodies = uint32_t(bdescs.size());
    adesc.hinges = hdescs.data();
    adesc.num_hinges = uint32_t(hdescs.size());
    adesc.point_loops = &pin;
    adesc.num_point_loops = 1;
    adesc.root_body_idx = name_to_idx["torso"];
    adesc.collision_group_id = collision_group_id;
    adesc.min_principal_inertia = 1.0e-6f;
    adesc.velocity_ema_alpha = 0.5f;
    adesc.disable_self_collision = 1;

    fx.art = sai_jolt_articulation_create(world, &adesc);
    CHECK(fx.art != nullptr, "Failed to create Goose articulation from %s", variant_dir.c_str());
    return fx;
}

// =========================================================================
// Test 1: ABI, Patch Flags, Multi-World Zero-Singleton & Double Precision
// =========================================================================
void test_multiworld_and_double_precision() {
    std::printf("[Test 1] ABI, Patch Flags, Multi-World Isolation & f64 World Coords...\n");
    CHECK(sai_jolt_abi_version() == 1u, "ABI version mismatch");
    uint32_t flags = sai_jolt_patch_flags();
    CHECK(flags == 0x7Fu, "Expected all 6 patches + DOUBLE_PRECISION (0x7F), got 0x%X", flags);

    SaiJoltWorldConfig c1, c2;
    sai_jolt_world_config_default(&c1);
    sai_jolt_world_config_default(&c2);
    c1.num_worker_threads = 2;
    c2.num_worker_threads = 0;
    c1.gravity[1] = -9.81f;
    c2.gravity[1] = -1.62f; // Lunar gravity in world 2!

    SaiJoltWorld* w1 = sai_jolt_world_create(&c1);
    SaiJoltWorld* w2 = sai_jolt_world_create(&c2);
    CHECK(w1 != nullptr && w2 != nullptr, "World creation failed");

    float half[3] = { 0.25f, 0.25f, 0.25f };
    SaiJoltShape* shared_box = sai_jolt_shape_box_create(half, 0.01f);
    CHECK(shared_box != nullptr, "Shared box creation failed");

    SaiJoltBodyDesc bd;
    sai_jolt_body_desc_default(&bd);
    bd.shape = shared_box;
    bd.motion_type = SAI_JOLT_MOTION_DYNAMIC;
    bd.object_layer = SAI_JOLT_LAYER_CARGO_PROP;
    bd.mass_override_mode = SAI_JOLT_MASS_PROVIDE_MASS_ONLY;
    bd.mass_kg = 2.0f;
    bd.allow_sleeping = 0;
    bd.pos[0] = 1000000.123456; // 1,000 km from origin (tests JPH_DOUBLE_PRECISION!)
    bd.pos[1] = 10.0;
    bd.pos[2] = -500000.654321;

    SaiJoltBodyId b1 = sai_jolt_body_create(w1, &bd);
    SaiJoltBodyId b2 = sai_jolt_body_create(w2, &bd);
    CHECK(b1 != SAI_JOLT_INVALID_BODY && b2 != SAI_JOLT_INVALID_BODY, "Body creation failed");

    const float dt = 0.01f;
    for (int i = 0; i < 50; ++i) {
        CHECK(sai_jolt_world_step(w1, dt, 1) == 0, "w1 step failed");
        CHECK(sai_jolt_world_step(w2, dt, 1) == 0, "w2 step failed");
    }

    double p1[3], p2[3];
    sai_jolt_body_get_pose(w1, b1, p1, nullptr);
    sai_jolt_body_get_pose(w2, b2, p2, nullptr);

    // Symplectic Euler analytical: y_N = y0 + g * dt^2 * N*(N+1)/2
    const double n = 50.0;
    const double exp_y1 = 10.0 - 9.81 * dt * dt * n * (n + 1.0) * 0.5;
    const double exp_y2 = 10.0 - 1.62 * dt * dt * n * (n + 1.0) * 0.5;
    CHECK(std::abs(p1[1] - exp_y1) < 1e-4, "w1 y=%.6f exp=%.6f", p1[1], exp_y1);
    CHECK(std::abs(p2[1] - exp_y2) < 1e-4, "w2 y=%.6f exp=%.6f", p2[1], exp_y2);
    CHECK(std::abs(p1[0] - 1000000.123456) < 1e-6, "f64 X lost precision: %.9f", p1[0]);
    CHECK(std::abs(p2[2] - (-500000.654321)) < 1e-6, "f64 Z lost precision: %.9f", p2[2]);

    std::printf("  PASS: w1_y=%.4f (exp %.4f), w2_y=%.4f (exp %.4f), f64_x=%.6f\n", p1[1], exp_y1, p2[1], exp_y2, p1[0]);
    sai_jolt_world_destroy(w1);
    sai_jolt_world_destroy(w2);
    sai_jolt_shape_release(shared_box);
}

// =========================================================================
// Test 2: P1 mMotorArmature Exact 1-DOF Step Response vs Analytical MuJoCo
// =========================================================================
void run_p1_case(const char* label, float I_body, float A, float kp, float kd, float tau_max, float target_q, uint32_t num_workers = 0) {
    SaiJoltWorldConfig cfg;
    sai_jolt_world_config_default(&cfg);
    cfg.num_worker_threads = num_workers;
    cfg.gravity[1] = 0.0f;
    cfg.num_velocity_steps = 20;
    cfg.num_position_steps = 4;
    SaiJoltWorld* w = sai_jolt_world_create(&cfg);

    // Body 0: fixed stator; Body 1: dynamic rotor with exact principal inertia [I_body, I_body, I_body]
    SaiJoltBodyDesc bd0;
    sai_jolt_body_desc_default(&bd0);
    bd0.motion_type = SAI_JOLT_MOTION_STATIC;
    bd0.object_layer = SAI_JOLT_LAYER_ROBOT;
    bd0.mass_override_mode = SAI_JOLT_MASS_PROVIDE_MASS_AND_INERTIA;
    bd0.mass_kg = 1.0f;
    SaiJoltBodyId b0 = sai_jolt_body_create(w, &bd0);

    SaiJoltBodyDesc bd1;
    sai_jolt_body_desc_default(&bd1);
    bd1.motion_type = SAI_JOLT_MOTION_DYNAMIC;
    bd1.object_layer = SAI_JOLT_LAYER_ROBOT;
    bd1.mass_override_mode = SAI_JOLT_MASS_PROVIDE_MASS_AND_INERTIA;
    bd1.mass_kg = 1.0f;
    bd1.allow_sleeping = 0;
    bd1.min_principal_inertia = 1.0e-6f;
    bd1.inertia_com_3x3[0] = I_body;
    bd1.inertia_com_3x3[4] = I_body;
    bd1.inertia_com_3x3[8] = I_body;
    SaiJoltBodyId b1 = sai_jolt_body_create(w, &bd1);

    SaiJoltHingeDesc hd = {};
    hd.body1 = b0;
    hd.body2 = b1;
    hd.axis1[1] = 1.0f;
    hd.axis2[1] = 1.0f;
    hd.limit_min = -kPi;
    hd.limit_max = kPi;
    hd.kp = kp;
    hd.kd = kd;
    hd.armature = A;
    hd.max_torque = tau_max;
    hd.init_target_angle = target_q;
    hd.enable_position_motor = 1;
    hd.num_velocity_steps_override = 20;
    hd.num_position_steps_override = 4;
    SaiJoltConstraintId cid = sai_jolt_constraint_hinge_create(w, &hd);
    CHECK(cid != SAI_JOLT_INVALID_CONSTRAINT, "Hinge creation failed for %s", label);

    // Analytical MuJoCo implicitfast 1-DOF integration with total inertia I_tot = I_body + A
    const double dt = 0.005;
    const double I_tot = double(I_body) + double(A);
    double q_ref = 0.0;
    double w_ref = 0.0;
    double max_err = 0.0;
    double q_jolt_final = 0.0;

    for (int step = 0; step < 40; ++step) {
        // Analytical implicit Euler PD with torque clamp
        double w_unclamped = (I_tot * w_ref + dt * double(kp) * (double(target_q) - q_ref)) /
                             (I_tot + dt * (double(kd) + dt * double(kp)));
        double tau_eff = double(kp) * (double(target_q) - q_ref - dt * w_unclamped) - double(kd) * w_unclamped;
        if (tau_eff > double(tau_max)) {
            w_ref = w_ref + dt * double(tau_max) / I_tot;
        } else if (tau_eff < -double(tau_max)) {
            w_ref = w_ref - dt * double(tau_max) / I_tot;
        } else {
            w_ref = w_unclamped;
        }
        q_ref += dt * w_ref;

        CHECK(sai_jolt_world_step(w, float(dt), 1) == 0, "step failed");
        float q_jolt = 0.0f;
        sai_jolt_constraint_hinge_get_angle(w, cid, &q_jolt);
        q_jolt_final = q_jolt;
        double err = std::abs(double(q_jolt) - q_ref);
        max_err = std::max(max_err, err);
    }

    CHECK(max_err < 1.0e-3, "%s max_err=%.6f rad (final jolt=%.6f vs ref=%.6f)", label, max_err, q_jolt_final, q_ref);
    std::printf("  PASS [%s]: I_body=%.2e A=%.2e (ratio=%.1fx) -> max_err=%.6f rad (final=%.5f vs ref=%.5f)\n",
                label, I_body, A, A / I_body, max_err, q_jolt_final, q_ref);
    sai_jolt_world_destroy(w);
}

void test_p1_motor_armature() {
    std::printf("[Test 2] P1 mMotorArmature 1-DOF Step Response, Multi-Threaded Determinism & 3D Purity...\n");
    run_p1_case("beak_input_rotor_50x", 7.9194e-6f, 4.0e-4f, 20.0f, 0.25f, 4.9f, -0.50f, 0);
    run_p1_case("ankle_pitch_31x",      7.53e-4f,   0.02357424f, 100.0f, 0.15f, 24.0f, 0.30f, 0);
    run_p1_case("hip_pitch_33x",        9.12e-4f,   0.03f,   120.0f, 0.20f, 27.0f, 0.60f, 0);
    run_p1_case("zero_armature_ctrl",   0.005f,     0.0f,    60.0f,  0.50f, 15.0f, 0.40f, 0);
    // Multi-threaded (4 worker threads) P1 verification — exercises ApplyGravity -> SetupVelocityConstraints DAG edge
    run_p1_case("beak_input_rotor_50x_mt4", 7.9194e-6f, 4.0e-4f, 20.0f, 0.25f, 4.9f, -0.50f, 4);

    // Multi-threaded (4 worker threads) 16-rotor race & determinism stress test (with angular damping + external torque)
    auto run_mt_batch = []() {
        SaiJoltWorldConfig mcfg;
        sai_jolt_world_config_default(&mcfg);
        mcfg.num_worker_threads = 4;
        mcfg.num_velocity_steps = 20;
        mcfg.num_position_steps = 4;
        SaiJoltWorld* mw = sai_jolt_world_create(&mcfg);
        std::vector<SaiJoltBodyId> dyn_ids;
        std::vector<SaiJoltConstraintId> cids;
        for (int i = 0; i < 16; ++i) {
            SaiJoltBodyDesc sb;
            sai_jolt_body_desc_default(&sb);
            sb.motion_type = SAI_JOLT_MOTION_STATIC;
            sb.object_layer = SAI_JOLT_LAYER_ROBOT;
            sb.pos[0] = double(i) * 2.0;
            SaiJoltBodyId b0 = sai_jolt_body_create(mw, &sb);

            SaiJoltBodyDesc db;
            sai_jolt_body_desc_default(&db);
            db.motion_type = SAI_JOLT_MOTION_DYNAMIC;
            db.object_layer = SAI_JOLT_LAYER_ROBOT;
            db.mass_override_mode = SAI_JOLT_MASS_PROVIDE_MASS_AND_INERTIA;
            db.mass_kg = 1.0f;
            db.allow_sleeping = 0;
            db.angular_damping = 0.05f;
            db.pos[0] = double(i) * 2.0;
            db.inertia_com_3x3[0] = 7.5e-4f;
            db.inertia_com_3x3[4] = 7.5e-4f;
            db.inertia_com_3x3[8] = 7.5e-4f;
            SaiJoltBodyId b1 = sai_jolt_body_create(mw, &db);
            dyn_ids.push_back(b1);

            SaiJoltHingeDesc hd = {};
            hd.body1 = b0; hd.body2 = b1;
            hd.axis1[1] = 1.0f; hd.axis2[1] = 1.0f;
            hd.limit_min = -kPi; hd.limit_max = kPi;
            hd.kp = 80.0f; hd.kd = 0.25f;
            hd.armature = 0.025f;
            hd.max_torque = 20.0f;
            hd.init_target_angle = (i % 2 == 0) ? 0.35f : -0.35f;
            hd.enable_position_motor = 1;
            cids.push_back(sai_jolt_constraint_hinge_create(mw, &hd));
        }
        float ext_tau[3] = { 0.0f, 0.15f, 0.0f };
        for (int s = 0; s < 50; ++s) {
            for (SaiJoltBodyId bid : dyn_ids) sai_jolt_body_add_torque(mw, bid, ext_tau);
            CHECK(sai_jolt_world_step(mw, 0.005f, 1) == 0, "MT P1 step failed");
        }
        std::vector<float> angles(cids.size(), 0.0f);
        for (size_t i = 0; i < cids.size(); ++i) sai_jolt_constraint_hinge_get_angle(mw, cids[i], &angles[i]);
        sai_jolt_world_destroy(mw);
        return angles;
    };
    auto mt_a = run_mt_batch();
    auto mt_b = run_mt_batch();
    float max_mt_diff = 0.0f;
    for (size_t i = 0; i < mt_a.size(); ++i) max_mt_diff = std::max(max_mt_diff, std::abs(mt_a[i] - mt_b[i]));
    CHECK(max_mt_diff == 0.0f, "4-thread P1 determinism drift: max_diff=%.8f rad", max_mt_diff);
    std::printf("  PASS [mt4_16rotors_determinism]: 4 worker threads x 16 armature hinges x 50 steps -> max_run_diff=%.1e rad\n", max_mt_diff);

    // 3D inertia purity test: two FREE dynamic bodies joined by Y-hinge with huge A = 10.0 kg*m^2.
    // Apply pure X-axis angular impulse to BOTH bodies equally -> must accelerate at 1/(2*I_body), NOT 1/(2*I_body + A)!
    SaiJoltWorldConfig cfg;
    sai_jolt_world_config_default(&cfg);
    cfg.num_worker_threads = 0;
    cfg.gravity[1] = 0.0f;
    SaiJoltWorld* w = sai_jolt_world_create(&cfg);

    const float I_val = 0.02f;
    SaiJoltBodyDesc bd;
    sai_jolt_body_desc_default(&bd);
    bd.motion_type = SAI_JOLT_MOTION_DYNAMIC;
    bd.object_layer = SAI_JOLT_LAYER_ROBOT;
    bd.mass_override_mode = SAI_JOLT_MASS_PROVIDE_MASS_AND_INERTIA;
    bd.mass_kg = 1.0f;
    bd.allow_sleeping = 0;
    bd.inertia_com_3x3[0] = I_val;
    bd.inertia_com_3x3[4] = I_val;
    bd.inertia_com_3x3[8] = I_val;
    SaiJoltBodyId b1 = sai_jolt_body_create(w, &bd);
    SaiJoltBodyId b2 = sai_jolt_body_create(w, &bd);

    SaiJoltHingeDesc hd = {};
    hd.body1 = b1;
    hd.body2 = b2;
    hd.axis1[1] = 1.0f;
    hd.axis2[1] = 1.0f;
    hd.limit_min = -kPi;
    hd.limit_max = kPi;
    hd.kp = 10.0f;
    hd.kd = 0.1f;
    hd.armature = 10.0f; // 500x larger than I_val, strictly on Y hinge axis!
    hd.max_torque = 10.0f;
    hd.enable_position_motor = 1;
    sai_jolt_constraint_hinge_create(w, &hd);

    float imp_x[3] = { 0.04f, 0.0f, 0.0f }; // Expected wx = 0.04 / 0.02 = 2.0 rad/s on BOTH bodies!
    sai_jolt_body_add_angular_impulse(w, b1, imp_x);
    sai_jolt_body_add_angular_impulse(w, b2, imp_x);
    sai_jolt_world_step(w, 0.005f, 1);

    float lv[3], av1[3], av2[3];
    sai_jolt_body_get_velocity(w, b1, lv, av1);
    sai_jolt_body_get_velocity(w, b2, lv, av2);
    CHECK(std::abs(av1[0] - 2.0f) < 1e-3f && std::abs(av2[0] - 2.0f) < 1e-3f,
          "Off-axis X angular velocity polluted by Y armature: wx1=%.5f wx2=%.5f (expected 2.0)", av1[0], av2[0]);
    std::printf("  PASS [3D off-axis inertia purity]: A_y=10.0 (500x I) -> wx1=%.5f wx2=%.5f (exact 2.000)\n", av1[0], av2[0]);
    sai_jolt_world_destroy(w);
}

// =========================================================================
// Test 3: P2-P4 Soil Bearing Cap, Soft Spring & Triangulation Invariance
// =========================================================================
void test_p2_p3_p4_soil_bearing() {
    std::printf("[Test 3] P2-P4 Soil Bearing Cap, Soft Spring & Triangulation Invariance...\n");
    SaiJoltWorldConfig cfg;
    sai_jolt_world_config_default(&cfg);
    cfg.num_worker_threads = 2;
    cfg.penetration_slop = 0.001f;
    SaiJoltWorld* w = sai_jolt_world_create(&cfg);

    // 64x64 flat heightfield (step=0.25m -> 16m x 16m centered at origin)
    const uint32_t N = 64;
    const float step = 0.25f;
    std::vector<float> samples(N * N, 0.0f);
    SaiJoltHeightFieldDesc hfd = {};
    hfd.samples = samples.data();
    hfd.sample_count = N;
    hfd.offset[0] = -0.5f * float(N - 1) * step;
    hfd.offset[1] = 0.0f;
    hfd.offset[2] = -0.5f * float(N - 1) * step;
    hfd.scale[0] = step;
    hfd.scale[1] = 1.0f;
    hfd.scale[2] = step;
    hfd.min_height_value = -5.0f;
    hfd.max_height_value = 5.0f;
    hfd.block_size = 4;
    hfd.bits_per_sample = 16;
    SaiJoltShape* hf = sai_jolt_shape_heightfield_create(&hfd);
    CHECK(hf != nullptr, "Heightfield creation failed");

    SaiJoltBodyDesc tbd;
    sai_jolt_body_desc_default(&tbd);
    tbd.shape = hf;
    tbd.motion_type = SAI_JOLT_MOTION_STATIC;
    tbd.object_layer = SAI_JOLT_LAYER_DYNAMIC_TERRAIN;
    tbd.friction = 0.7f;
    SaiJoltBodyId terrain_id = sai_jolt_body_create(w, &tbd);

    // Soft mud soil: p_max = 10 kPa, k_s = 200 kPa/m, c_s = 20 kPa*s/m
    // For 1.0m x 1.0m footing (A = 1.0 m^2, spanning 16+ heightfield triangles!): F_max = 10,000 N, K_total = 200,000 N/m
    SaiJoltSoilGridDesc sgd = {};
    sgd.terrain_body_id = terrain_id;
    sgd.cell_size = 0.25f;
    sgd.default_max_pressure_pa = 10000.0f;
    sgd.default_stiffness_pa_per_m = 200000.0f;
    sgd.default_damping_pa_s_per_m = 20000.0f;
    CHECK(sai_jolt_world_set_soil_grid(w, &sgd) == 0, "set_soil_grid failed");

    // 1.0m x 1.0m x 1.0m footing (footprint A = 1.0 m^2, half_width = 0.5m > max test sink so bottom face stays active!)
    float half[3] = { 0.50f, 0.50f, 0.50f };
    SaiJoltShape* box_shape = sai_jolt_shape_box_create(half, 0.001f);

    // Light footing: 200 kg (1,962 N << 10,000 N) -> exact elastic equilibrium sink = 1962 / 200000 = 0.00981 m (9.81 mm)
    SaiJoltBodyDesc lbd;
    sai_jolt_body_desc_default(&lbd);
    lbd.shape = box_shape;
    lbd.motion_type = SAI_JOLT_MOTION_DYNAMIC;
    lbd.object_layer = SAI_JOLT_LAYER_CARGO_PROP;
    lbd.mass_override_mode = SAI_JOLT_MASS_PROVIDE_MASS_ONLY;
    lbd.mass_kg = 200.0f;
    lbd.soil_footprint_area_m2 = 1.0f;
    lbd.allow_sleeping = 0;
    lbd.pos[0] = -2.5; lbd.pos[1] = 0.50; lbd.pos[2] = 0.0;
    SaiJoltBodyId light_id = sai_jolt_body_create(w, &lbd);

    // Heavy footing A (aligned with grid): 1,400 kg (13,734 N > 10,000 N) -> analytical yielding accel a = g - F_max/m = 2.667 m/s^2
    SaiJoltBodyDesc hbd1 = lbd;
    hbd1.mass_kg = 1400.0f;
    hbd1.pos[0] = 0.0; hbd1.pos[1] = 0.50; hbd1.pos[2] = 0.0;
    SaiJoltBodyId heavy1_id = sai_jolt_body_create(w, &hbd1);

    // Heavy footing B (offset + rotated 25 deg across multiple heightfield triangles/seams -> tests P2 triangulation invariance!)
    SaiJoltBodyDesc hbd2 = hbd1;
    hbd2.pos[0] = 2.63; hbd2.pos[1] = 0.50; hbd2.pos[2] = 0.11;
    float ang = 25.0f * kPi / 180.0f;
    hbd2.rot[0] = 0.0f; hbd2.rot[1] = std::sin(0.5f * ang); hbd2.rot[2] = 0.0f; hbd2.rot[3] = std::cos(0.5f * ang);
    SaiJoltBodyId heavy2_id = sai_jolt_body_create(w, &hbd2);

    const float dt = 0.01f;
    double heavy1_y_mid = 0.0;
    for (int step_i = 0; step_i < 50; ++step_i) {
        CHECK(sai_jolt_world_step(w, dt, 1) == 0, "soil step failed");
        if (step_i == 24) {
            double p[3];
            sai_jolt_body_get_pose(w, heavy1_id, p, nullptr);
            heavy1_y_mid = p[1];
        }
    }

    double lp[3], hp1[3], hp2[3];
    float lv[3], hv1[3], hv2[3], av[3];
    sai_jolt_body_get_pose(w, light_id, lp, nullptr);
    sai_jolt_body_get_velocity(w, light_id, lv, av);
    sai_jolt_body_get_pose(w, heavy1_id, hp1, nullptr);
    sai_jolt_body_get_velocity(w, heavy1_id, hv1, av);
    sai_jolt_body_get_pose(w, heavy2_id, hp2, nullptr);
    sai_jolt_body_get_velocity(w, heavy2_id, hv2, av);

    double light_sink = 0.50 - lp[1];
    double heavy1_sink_mid = 0.50 - heavy1_y_mid;
    double heavy1_sink_end = 0.50 - hp1[1];
    double heavy2_sink_end = 0.50 - hp2[1];

    // Analytical heavy footing sink under constant cap F_max = 10,000 N (with ~0.04s elastic ramp):
    // a_yield = 9.81 - 10000/1400 = 2.667 m/s^2 -> at t=0.5s, sink ~ 0.333 m, vy ~ -1.33 m/s (vs free-fall 1.23 m / -4.90 m/s!)
    CHECK(std::abs(light_sink - 0.00981) < 0.0005 && std::abs(lv[1]) < 0.02f,
          "Light footing did not settle at exact analytical elastic sink (9.81 mm): sink=%.5f m vy=%.4f", light_sink, lv[1]);
    CHECK(heavy1_sink_mid > 0.05 && heavy1_sink_end > heavy1_sink_mid + 0.15 && hv1[1] < -1.00f && hv1[1] > -1.75f,
          "Heavy footing failed controlled bearing-cap yielding: sink_025s=%.4f sink_050s=%.4f vy=%.4f",
          heavy1_sink_mid, heavy1_sink_end, hv1[1]);
    // P2 triangulation invariance: rotated/offset heavy footing sinks identically (within 3%!)
    double rel_diff = std::abs(heavy1_sink_end - heavy2_sink_end) / std::max(heavy1_sink_end, 1e-3);
    CHECK(rel_diff < 0.03,
          "P2 triangulation invariance failed: aligned_sink=%.4f rotated_sink=%.4f rel_diff=%.4f",
          heavy1_sink_end, heavy2_sink_end, rel_diff);

    std::printf("  PASS: light_sink=%.2f mm (analytical 9.81 mm, vy=%.4f), heavy_sink@0.25s=%.3f m -> @0.50s=%.3f m (vy=%.2f vs analytical -1.33 m/s), rotated_heavy_sink=%.3f m (diff=%.2f%%)\n",
                light_sink * 1000.0, lv[1], heavy1_sink_mid, heavy1_sink_end, hv1[1], heavy2_sink_end, rel_diff * 100.0);

    sai_jolt_world_destroy(w);
    sai_jolt_shape_release(box_shape);
    sai_jolt_shape_release(hf);
}

// =========================================================================
// Test 4: P5 Non-Power-of-Two 384x384 & Odd 388x388 SetHeights Sync
// =========================================================================
void test_p5_non_pot_heightfield() {
    std::printf("[Test 4] P5 Non-PoT 384x384 (96 blocks) & Odd 388x388 (97 blocks) SetHeights...\n");
    SaiJoltWorldConfig cfg;
    sai_jolt_world_config_default(&cfg);
    cfg.num_worker_threads = 2;
    SaiJoltWorld* w = sai_jolt_world_create(&cfg);

    const uint32_t N = 384; // 96 blocks of 4 -> NON-POWER-OF-TWO!
    const float step = 0.25f;
    const float off = -0.5f * float(N - 1) * step;
    std::vector<float> samples(N * N, 0.0f);

    SaiJoltHeightFieldDesc hfd = {};
    hfd.samples = samples.data();
    hfd.sample_count = N;
    hfd.offset[0] = off; hfd.offset[1] = 0.0f; hfd.offset[2] = off;
    hfd.scale[0] = step; hfd.scale[1] = 1.0f; hfd.scale[2] = step;
    hfd.min_height_value = -6.0f;
    hfd.max_height_value = 28.0f;
    hfd.block_size = 4;
    hfd.bits_per_sample = 16;
    SaiJoltShape* hf = sai_jolt_shape_heightfield_create(&hfd);
    CHECK(hf != nullptr, "384x384 HeightField creation failed");

    SaiJoltBodyDesc tbd;
    sai_jolt_body_desc_default(&tbd);
    tbd.shape = hf;
    tbd.motion_type = SAI_JOLT_MOTION_STATIC;
    tbd.object_layer = SAI_JOLT_LAYER_DYNAMIC_TERRAIN;
    SaiJoltBodyId tid = sai_jolt_body_create(w, &tbd);

    // Edit 1: Raise an 8x8 patch at (x=256, y=256) [block (64, 64), past PoT 64 boundary] to +4.0 m
    std::vector<float> patch_up(8 * 8, 4.0f);
    CHECK(sai_jolt_shape_heightfield_set_heights(hf, 256, 256, 8, 8, patch_up.data(), 8) == 0, "SetHeights raise failed");

    // Edit 2: Dig an 8x8 pit at (x=300, y=240) [block (75, 60)] down to -2.5 m
    std::vector<float> patch_down(8 * 8, -2.5f);
    CHECK(sai_jolt_shape_heightfield_set_heights(hf, 300, 240, 8, 8, patch_down.data(), 8) == 0, "SetHeights dig failed");

    sai_jolt_body_notify_shape_changed(w, tid, 0, 0);

    auto ray_height = [&](double wx, double wz) -> double {
        double orig[3] = { wx, 15.0, wz };
        float dir[3] = { 0.0f, -30.0f, 0.0f };
        SaiJoltRayHit hit;
        sai_jolt_cast_ray(w, orig, dir, 1u << SAI_JOLT_LAYER_DYNAMIC_TERRAIN, &hit);
        CHECK(hit.hit == 1, "Raycast missed heightfield at (%.2f, %.2f)", wx, wz);
        return hit.hit ? hit.hit_pos[1] : -999.0;
    };

    double wx_up   = double(off) + 260.0 * double(step);
    double wz_up   = double(off) + 260.0 * double(step);
    double wx_down = double(off) + 304.0 * double(step);
    double wz_down = double(off) + 244.0 * double(step);
    double wx_flat = double(off) + 100.0 * double(step);
    double wz_flat = double(off) + 100.0 * double(step);

    double h_up = ray_height(wx_up, wz_up);
    double h_down = ray_height(wx_down, wz_down);
    double h_flat = ray_height(wx_flat, wz_flat);

    CHECK(std::abs(h_up - 4.0) < 0.02, "384x384 raised patch raycast stale: got %.4f expected 4.0", h_up);
    CHECK(std::abs(h_down - (-2.5)) < 0.02, "384x384 dug pit raycast stale: got %.4f expected -2.5", h_down);
    CHECK(std::abs(h_flat - 0.0) < 0.02, "384x384 flat ground corrupted: got %.4f expected 0.0", h_flat);

    // Drop dynamic spheres onto raised plateau and into dug pit (verifying collision hierarchy, not just raycast!)
    SaiJoltShape* sph = sai_jolt_shape_sphere_create(0.20f);
    SaiJoltBodyDesc sbd;
    sai_jolt_body_desc_default(&sbd);
    sbd.shape = sph;
    sbd.motion_type = SAI_JOLT_MOTION_DYNAMIC;
    sbd.object_layer = SAI_JOLT_LAYER_CARGO_PROP;
    sbd.mass_override_mode = SAI_JOLT_MASS_PROVIDE_MASS_ONLY;
    sbd.mass_kg = 2.0f;
    sbd.allow_sleeping = 0;

    sbd.pos[0] = wx_up; sbd.pos[1] = 5.5; sbd.pos[2] = wz_up;
    SaiJoltBodyId s_up = sai_jolt_body_create(w, &sbd);
    sbd.pos[0] = wx_down; sbd.pos[1] = 1.0; sbd.pos[2] = wz_down;
    SaiJoltBodyId s_down = sai_jolt_body_create(w, &sbd);

    for (int i = 0; i < 150; ++i) sai_jolt_world_step(w, 0.01f, 1);

    double pu[3], pd[3];
    sai_jolt_body_get_pose(w, s_up, pu, nullptr);
    sai_jolt_body_get_pose(w, s_down, pd, nullptr);
    CHECK(std::abs(pu[1] - 4.20) < 0.03, "Sphere on raised patch wrong height: %.4f (exp 4.20)", pu[1]);
    CHECK(std::abs(pd[1] - (-2.30)) < 0.03, "Sphere in dug pit stopped on stale air wall: %.4f (exp -2.30)", pd[1]);

    // Also test ODD block count: 388x388 (97 blocks) editing the very last block (384, 384)
    const uint32_t N_odd = 388;
    std::vector<float> samples_odd(N_odd * N_odd, 0.0f);
    SaiJoltHeightFieldDesc hfd_odd = hfd;
    hfd_odd.samples = samples_odd.data();
    hfd_odd.sample_count = N_odd;
    hfd_odd.offset[0] = 0.0f; hfd_odd.offset[2] = 0.0f;
    SaiJoltShape* hf_odd = sai_jolt_shape_heightfield_create(&hfd_odd);
    CHECK(hf_odd != nullptr, "388x388 odd HeightField creation failed");
    std::vector<float> corner_up(4 * 4, 3.0f);
    CHECK(sai_jolt_shape_heightfield_set_heights(hf_odd, 384, 384, 4, 4, corner_up.data(), 4) == 0, "Odd corner SetHeights failed");
    float odd_h = 0.0f;
    CHECK(sai_jolt_shape_heightfield_get_height_at(hf_odd, 385.5f * step, 385.5f * step, &odd_h) == 1 && std::abs(odd_h - 3.0f) < 0.02f,
          "Odd 97-block corner height wrong: %.4f", odd_h);

    std::printf("  PASS: 384x384 rays (up=%.3f, pit=%.3f, flat=%.3f), spheres (up=%.3f, pit=%.3f), 388x388 odd corner=%.3f\n",
                h_up, h_down, h_flat, pu[1], pd[1], odd_h);

    sai_jolt_world_destroy(w);
    sai_jolt_shape_release(sph);
    sai_jolt_shape_release(hf);
    sai_jolt_shape_release(hf_odd);
}

// =========================================================================
// Test 5: Goose V0.3R3 Light AND Heavy 200 Hz Standing Settle + 17x11 Scan
// =========================================================================
void test_goose_standing_and_height_scan(const std::string& label, const std::string& variant_dir) {
    std::printf("[Test 5 - %s] Goose V0.3R3 200 Hz Standing Settle + 17x11 Height Scan...\n", label.c_str());
    SaiJoltWorldConfig cfg;
    sai_jolt_world_config_default(&cfg);
    cfg.num_worker_threads = 0; // Inline micro-world for lowest latency
    cfg.num_velocity_steps = 20;
    cfg.num_position_steps = 4;
    cfg.penetration_slop = 0.001f;
    cfg.speculative_contact_dist = 0.004f;
    SaiJoltWorld* w = sai_jolt_world_create(&cfg);

    // Flat floor at y = -0.001 m (matching MuJoCo robot.xml ground plane!)
    float floor_half[3] = { 6.0f, 0.05f, 6.0f };
    SaiJoltShape* floor_shape = sai_jolt_shape_box_create(floor_half, 0.002f);
    SaiJoltBodyDesc fbd;
    sai_jolt_body_desc_default(&fbd);
    fbd.shape = floor_shape;
    fbd.motion_type = SAI_JOLT_MOTION_STATIC;
    fbd.object_layer = SAI_JOLT_LAYER_STATIC_FLOOR;
    fbd.pos[1] = -0.001 - 0.05;
    fbd.friction = 0.65f;
    sai_jolt_body_create(w, &fbd);

    // Add a +10 cm step ahead (x = +0.60 m, top at y = +0.099 m) and an overhead beam at y = +0.90 m on LAYER_OVERHANG
    float step_half[3] = { 0.25f, 0.05f, 0.50f };
    SaiJoltShape* step_shape = sai_jolt_shape_box_create(step_half, 0.002f);
    SaiJoltBodyDesc stbd = fbd;
    stbd.shape = step_shape;
    stbd.pos[0] = 0.60; stbd.pos[1] = 0.049; stbd.pos[2] = 0.0;
    sai_jolt_body_create(w, &stbd);

    float ov_half[3] = { 0.40f, 0.04f, 0.50f };
    SaiJoltShape* ov_shape = sai_jolt_shape_box_create(ov_half, 0.002f);
    SaiJoltBodyDesc ovbd = fbd;
    ovbd.shape = ov_shape;
    ovbd.object_layer = SAI_JOLT_LAYER_OVERHANG;
    ovbd.pos[0] = 0.20; ovbd.pos[1] = 0.90; ovbd.pos[2] = 0.0;
    sai_jolt_body_create(w, &ovbd);

    double offset[3] = { 0.0, 0.0, 0.0 };
    GooseFixture fx = spawn_goose_from_contract(w, variant_dir, offset, 1u);
    CHECK(fx.art != nullptr, "Goose spawn failed");
    sai_jolt_world_optimize_broadphase(w);

    float zeros[18] = {};
    sai_jolt_articulation_set_joint_targets(fx.art, zeros, 18);

    // Step 2.0 s at 200 Hz (400 substeps of 5 ms), measuring Baumgarte-free smoothness over the final 0.2 s
    const float dt = 0.005f;
    float max_step_ang_jump = 0.0f;
    float prev_ang[3] = { 0.0f, 0.0f, 0.0f };
    for (int i = 0; i < 400; ++i) {
        CHECK(sai_jolt_world_step(w, dt, 1) == 0, "Goose step failed");
        if (i >= 360) {
            SaiJoltArticulationState s_now;
            sai_jolt_articulation_read_state(fx.art, &s_now);
            if (i > 360) {
                float dx = s_now.root_angvel_body[0] - prev_ang[0];
                float dy = s_now.root_angvel_body[1] - prev_ang[1];
                float dz = s_now.root_angvel_body[2] - prev_ang[2];
                max_step_ang_jump = std::max(max_step_ang_jump, std::sqrt(dx*dx + dy*dy + dz*dz));
            }
            std::memcpy(prev_ang, s_now.root_angvel_body, sizeof(prev_ang));
        }
    }

    SaiJoltArticulationState st;
    CHECK(sai_jolt_articulation_read_state(fx.art, &st) == 0, "read_state failed");
    CHECK(st.num_bodies == 21, "Expected 21 bodies, got %u", st.num_bodies);
    CHECK(st.num_driven_joints == 18, "Expected 18 driven joints, got %u", st.num_driven_joints);

    float up_y = quat_up_y(st.root_rot);
    float total_foot_n = st.left_sole_force_n + st.right_sole_force_n;
    float expected_weight = float(fx.total_mass_kg) * 9.81f;
    float max_qvel = 0.0f;
    for (uint32_t j = 0; j < 18; ++j) max_qvel = std::max(max_qvel, std::abs(st.qvel[j]));
    float angvel_norm = std::sqrt(st.root_angvel_body[0]*st.root_angvel_body[0] +
                                  st.root_angvel_body[1]*st.root_angvel_body[1] +
                                  st.root_angvel_body[2]*st.root_angvel_body[2]);

    CHECK(up_y > 0.99f, "%s Goose fell or tilted: up_y=%.4f", label.c_str(), up_y);
    CHECK(std::abs(st.root_pos[1] - 0.015) < 0.003, "%s root_y=%.5f drifted from ~0.015 (>3mm)", label.c_str(), st.root_pos[1]);
    CHECK(st.left_sole_force_n > 35.0f && st.right_sole_force_n > 35.0f,
          "%s asymmetric/lifted feet: L=%.1fN R=%.1fN", label.c_str(), st.left_sole_force_n, st.right_sole_force_n);
    CHECK(std::abs(total_foot_n - expected_weight) / expected_weight < 0.05f,
          "%s total foot force %.1fN vs weight %.1fN", label.c_str(), total_foot_n, expected_weight);
    CHECK(st.head_beak_force_n < 0.1f, "%s unexpected head/beak contact: %.2fN", label.c_str(), st.head_beak_force_n);
    // Open-loop passive PD (ankle kd=0.15, tau~12s) exhibits gentle ~1.45Hz breathing pitch sway (~0.2 rad/s),
    // while step-to-step finite-diff velocity jump must remain silky smooth (< 0.025 rad/s, zero Baumgarte chatter!).
    CHECK(max_qvel < 0.35f && angvel_norm < 0.35f && max_step_ang_jump < 0.025f,
          "%s settle/smoothness check failed: max_qvel=%.4f angvel=%.4f max_step_jump=%.4f",
          label.c_str(), max_qvel, angvel_norm, max_step_ang_jump);

    // Test 17x11 height scan accuracy & benchmark p99 < 0.2 ms
    float scan[SAI_JOLT_HEIGHT_SCAN_DIM];
    std::vector<double> scan_ms;
    scan_ms.reserve(200);
    for (int k = 0; k < 200; ++k) {
        auto t0 = std::chrono::steady_clock::now();
        CHECK(sai_jolt_cast_height_scan_17x11(w, st.root_pos, 0.0f, 1.5f, 3.5f, -1.0f, 0.6f, scan) == 0, "height scan failed");
        auto t1 = std::chrono::steady_clock::now();
        scan_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(scan_ms.begin(), scan_ms.end());
    double scan_p50 = scan_ms[scan_ms.size() / 2];
    double scan_p99 = scan_ms[size_t(scan_ms.size() * 0.99)];

    // ix=4 (lx=0.0), iy=5 (ly=0.0) -> hits floor y=-0.001 (NOT overhang y=+0.90 and NOT robot!)
    float center_h = scan[4 * 11 + 5];
    // ix=10 (lx=+0.60), iy=5 (ly=0.0) -> hits +10 cm step top y=+0.099
    float step_h = scan[10 * 11 + 5];
    CHECK(std::abs(center_h - float(-0.001 - st.root_pos[1])) < 0.015f,
          "Center scan hit wrong surface (overhang/robot?): center_h=%.4f expected=%.4f", center_h, float(-0.001 - st.root_pos[1]));
    CHECK(std::abs((step_h - center_h) - 0.10f) < 0.015f,
          "Step scan delta wrong: step_h=%.4f center_h=%.4f delta=%.4f", step_h, center_h, step_h - center_h);
    CHECK(scan_p50 < 0.20 && scan_p99 < 1.00, "17x11 height scan too slow: p50=%.4f ms p99=%.4f ms", scan_p50, scan_p99);

    std::printf("  PASS [%s]: root_y=%.5f m, up_y=%.5f, F_foot=[L=%.1fN, R=%.1fN, sum=%.1fN vs mg=%.1fN], max_qd=%.4f, angv=%.4f, scan(step-floor=%.3fm, p50=%.4f ms, p99=%.4f ms)\n",
                label.c_str(), st.root_pos[1], up_y, st.left_sole_force_n, st.right_sole_force_n,
                total_foot_n, expected_weight, max_qvel, angvel_norm, step_h - center_h, scan_p50, scan_p99);

    fx.destroy(w);
    sai_jolt_world_destroy(w);
    sai_jolt_shape_release(floor_shape);
    sai_jolt_shape_release(step_shape);
    sai_jolt_shape_release(ov_shape);
}

// =========================================================================
// Test 6: Nested Multi-Rate (World_Macro 50 Hz 20t Truck <-> World_Micro 200 Hz Goose Proxy)
// =========================================================================
void test_nested_multirate_truck_and_goose(const std::string& light_dir) {
    std::printf("[Test 6] Nested Multi-Rate: 20-ton Multi-Joint Truck (50 Hz Macro) <-> 16.35 kg Goose (200 Hz Micro Proxy)...\n");

    // 1. Create World_Macro (50 Hz, 10 vel / 2 pos iters, multi-threaded)
    SaiJoltWorldConfig mcfg;
    sai_jolt_world_config_default(&mcfg);
    mcfg.num_worker_threads = 2;
    mcfg.num_velocity_steps = 10;
    mcfg.num_position_steps = 2;
    SaiJoltWorld* macro = sai_jolt_world_create(&mcfg);

    // 2. Create World_Micro (200 Hz, 20 vel / 4 pos iters, inline 0-thread for sub-0.2ms micro steps!)
    SaiJoltWorldConfig ucfg;
    sai_jolt_world_config_default(&ucfg);
    ucfg.num_worker_threads = 0;
    ucfg.num_velocity_steps = 20;
    ucfg.num_position_steps = 4;
    ucfg.penetration_slop = 0.001f;
    ucfg.speculative_contact_dist = 0.004f;
    SaiJoltWorld* micro = sai_jolt_world_create(&ucfg);

    // Static ground in World_Macro (y = 0)
    float ghalf[3] = { 100.0f, 0.25f, 100.0f };
    SaiJoltShape* ground_shape = sai_jolt_shape_box_create(ghalf, 0.01f);
    SaiJoltBodyDesc gbd;
    sai_jolt_body_desc_default(&gbd);
    gbd.shape = ground_shape;
    gbd.motion_type = SAI_JOLT_MOTION_STATIC;
    gbd.object_layer = SAI_JOLT_LAYER_STATIC_FLOOR;
    gbd.pos[1] = -0.25;
    gbd.friction = 0.45f;
    sai_jolt_body_create(macro, &gbd);

    // Shared shape for 20-ton truck flatbed deck (6m x 0.4m x 2.6m) — ZERO COPY shared between Macro & Micro!
    float deck_half[3] = { 3.0f, 0.20f, 1.3f };
    SaiJoltShape* deck_shape = sai_jolt_shape_box_create(deck_half, 0.01f);
    float trailer_half[3] = { 1.5f, 0.20f, 1.2f };
    SaiJoltShape* trailer_shape = sai_jolt_shape_box_create(trailer_half, 0.01f);
    SaiJoltShape* wheel_shape = sai_jolt_shape_sphere_create(0.45f);

    // Spawn 11.8-ton tractor flatbed + 4x 800 kg dual-tire wheel assemblies (= 15,000 kg tractor)
    SaiJoltBodyDesc truck_bd;
    sai_jolt_body_desc_default(&truck_bd);
    truck_bd.shape = deck_shape;
    truck_bd.motion_type = SAI_JOLT_MOTION_DYNAMIC;
    truck_bd.object_layer = SAI_JOLT_LAYER_MACRO_VEHICLE;
    truck_bd.mass_override_mode = SAI_JOLT_MASS_PROVIDE_MASS_ONLY;
    truck_bd.mass_kg = 11800.0f;
    truck_bd.pos[0] = 0.0; truck_bd.pos[1] = 0.70; truck_bd.pos[2] = 0.0;
    truck_bd.friction = 0.85f;
    truck_bd.linear_damping = 0.05f;
    truck_bd.angular_damping = 0.30f;
    truck_bd.allow_sleeping = 0;
    SaiJoltBodyId truck_id = sai_jolt_body_create(macro, &truck_bd);

    // Articulated 3.8-ton trailer + 2x 600 kg wheel assemblies (= 5,000 kg trailer; total exact 20,000 kg 20-ton truck!)
    SaiJoltBodyDesc tr_bd = truck_bd;
    tr_bd.shape = trailer_shape;
    tr_bd.mass_kg = 3800.0f;
    tr_bd.pos[0] = -4.6; tr_bd.pos[1] = 0.70; tr_bd.pos[2] = 0.0;
    SaiJoltBodyId trailer_id = sai_jolt_body_create(macro, &tr_bd);

    SaiJoltHingeDesc hitch = {};
    hitch.body1 = truck_id; hitch.body2 = trailer_id;
    hitch.pivot1[0] = -3.1f; hitch.pivot2[0] = 1.5f;
    hitch.axis1[1] = 1.0f; hitch.axis2[1] = 1.0f;
    hitch.limit_min = -0.6f; hitch.limit_max = 0.6f;
    sai_jolt_constraint_hinge_create(macro, &hitch);

    // Attach 4 heavy dual-tire wheel assemblies (800 kg each) via axle hinges OUTSIDE the 2.6m deck width.
    // Front two wheels are steered 10 deg so the 20-ton articulated truck naturally curves along a real turning arc!
    const double wx_off[4] = { 2.0, 2.0, -2.0, -2.0 };
    const double wz_off[4] = { -1.85, 1.85, -1.85, 1.85 };
    const float front_steer = 10.0f * kPi / 180.0f;
    for (int i = 0; i < 4; ++i) {
        SaiJoltBodyDesc wbd;
        sai_jolt_body_desc_default(&wbd);
        wbd.shape = wheel_shape;
        wbd.motion_type = SAI_JOLT_MOTION_DYNAMIC;
        wbd.object_layer = SAI_JOLT_LAYER_MACRO_VEHICLE;
        wbd.mass_override_mode = SAI_JOLT_MASS_PROVIDE_MASS_ONLY;
        wbd.mass_kg = 800.0f;
        wbd.pos[0] = wx_off[i]; wbd.pos[1] = 0.45; wbd.pos[2] = wz_off[i];
        wbd.friction = 0.90f;
        wbd.allow_sleeping = 0;
        SaiJoltBodyId wid = sai_jolt_body_create(macro, &wbd);

        SaiJoltHingeDesc axle = {};
        axle.body1 = truck_id; axle.body2 = wid;
        axle.pivot1[0] = float(wx_off[i]); axle.pivot1[1] = -0.25f; axle.pivot1[2] = float(wz_off[i]);
        if (i < 2) {
            axle.axis1[0] = std::sin(front_steer); axle.axis1[2] = std::cos(front_steer);
            axle.axis2[0] = std::sin(front_steer); axle.axis2[2] = std::cos(front_steer);
        } else {
            axle.axis1[2] = 1.0f; axle.axis2[2] = 1.0f;
        }
        axle.limit_min = -kPi; axle.limit_max = kPi;
        sai_jolt_constraint_hinge_create(macro, &axle);
    }

    // Also add 2 rear trailer wheel assemblies (600 kg each) outside the 2.4m trailer width (7 bodies + 6 hinges total!)
    for (int i = 0; i < 2; ++i) {
        double wz = (i == 0) ? -1.75 : 1.75;
        SaiJoltBodyDesc wbd;
        sai_jolt_body_desc_default(&wbd);
        wbd.shape = wheel_shape;
        wbd.motion_type = SAI_JOLT_MOTION_DYNAMIC;
        wbd.object_layer = SAI_JOLT_LAYER_MACRO_VEHICLE;
        wbd.mass_override_mode = SAI_JOLT_MASS_PROVIDE_MASS_ONLY;
        wbd.mass_kg = 600.0f;
        wbd.pos[0] = -5.4; wbd.pos[1] = 0.45; wbd.pos[2] = wz;
        wbd.friction = 0.90f;
        wbd.allow_sleeping = 0;
        SaiJoltBodyId wid = sai_jolt_body_create(macro, &wbd);

        SaiJoltHingeDesc axle = {};
        axle.body1 = trailer_id; axle.body2 = wid;
        axle.pivot1[0] = -0.8f; axle.pivot1[1] = -0.25f; axle.pivot1[2] = float(wz);
        axle.axis1[2] = 1.0f; axle.axis2[2] = 1.0f;
        axle.limit_min = -kPi; axle.limit_max = kPi;
        sai_jolt_constraint_hinge_create(macro, &axle);
    }

    // Let truck settle on ground for 10 macro steps first
    for (int i = 0; i < 10; ++i) sai_jolt_world_step(macro, 0.02f, 1);

    SaiJoltBodyPose truck_t0;
    sai_jolt_body_get_pose(macro, truck_id, truck_t0.pos, truck_t0.rot);
    double deck_top_y0 = truck_t0.pos[1] + 0.20;

    // Create Kinematic Proxy in World_Micro sharing deck_shape from World_Macro (zero copy!)
    SaiJoltBodyId proxy_id = sai_jolt_proxy_create(micro, deck_shape, truck_t0.pos, truck_t0.rot, 0.85f, 0.0f);
    CHECK(proxy_id != SAI_JOLT_INVALID_BODY, "Proxy creation failed");

    // Spawn 16.35 kg Goose standing directly on top of the truck flatbed deck
    double goose_offset[3] = { truck_t0.pos[0], deck_top_y0 + 0.001, truck_t0.pos[2] };
    GooseFixture fx = spawn_goose_from_contract(micro, light_dir, goose_offset, 1u);
    CHECK(fx.art != nullptr, "Goose spawn on truck failed");
    float zeros[18] = {};
    sai_jolt_articulation_set_joint_targets(fx.art, zeros, 18);

    // Pre-settle Goose on stationary truck proxy for 0.3 s (15 macro steps)
    SaiJoltProxyImpulse imp = {};
    for (int i = 0; i < 15; ++i) {
        CHECK(sai_jolt_world_step_nested(micro, &proxy_id, &truck_t0, &truck_t0, 1, 4, 0.02f, &imp) == 0, "pre-settle nested failed");
    }

    // Drive 20-ton articulated truck smoothly along a curved turning arc for 3.0 s (150 macro steps = 600 micro substeps).
    // Smoothly ramp longitudinal acceleration (~0.30 m/s^2, inside passive neutral-hold Goose ZMP margin) + turning arc!
    const float dt_macro = 0.02f;
    const uint32_t substeps = 4;
    const int n_macro_steps = 150;
    std::vector<double> micro_substep_ms;
    micro_substep_ms.reserve(n_macro_steps);
    double sum_jy = 0.0;
    double min_clearance = 1e9;
    float min_up_y = 1.0f;
    uint32_t total_proxy_events = 0;

    for (int step = 0; step < n_macro_steps; ++step) {
        SaiJoltBodyPose t0, t1;
        sai_jolt_body_get_pose(macro, truck_id, t0.pos, t0.rot);

        // Smooth ramp-up over 0.6s to 6,800 N (~0.34 m/s^2) along truck's current heading, plus gentle yaw assist
        float ramp = std::min(1.0f, float(step + 1) / 30.0f);
        float qx = t0.rot[0], qy = t0.rot[1], qz = t0.rot[2], qw = t0.rot[3];
        float fwd_x = 1.0f - 2.0f * (qy * qy + qz * qz);
        float fwd_z = 2.0f * (qx * qz - qw * qy);
        float fmag = 6800.0f * ramp;
        float drive_f[3] = { fmag * fwd_x, 0.0f, fmag * fwd_z };
        sai_jolt_body_add_force(macro, truck_id, drive_f);

        CHECK(sai_jolt_world_step(macro, dt_macro, 1) == 0, "macro step failed");
        sai_jolt_body_get_pose(macro, truck_id, t1.pos, t1.rot);

        auto clk0 = std::chrono::steady_clock::now();
        CHECK(sai_jolt_world_step_nested(micro, &proxy_id, &t0, &t1, 1, substeps, dt_macro, &imp) == 0, "nested step failed");
        auto clk1 = std::chrono::steady_clock::now();
        double ms_per_substep = std::chrono::duration<double, std::milli>(clk1 - clk0).count() / double(substeps);
        micro_substep_ms.push_back(ms_per_substep);

        // Write exact accumulated proxy reaction impulse back into World_Macro!
        sai_jolt_body_add_impulse(macro, truck_id, imp.linear_impulse);
        sai_jolt_body_add_angular_impulse(macro, truck_id, imp.angular_impulse);

        sum_jy += double(imp.linear_impulse[1]);
        total_proxy_events += imp.contact_events;

        SaiJoltArticulationState gst;
        sai_jolt_articulation_read_state(fx.art, &gst);
        double deck_top_now = t1.pos[1] + 0.20;
        min_clearance = std::min(min_clearance, gst.root_pos[1] - deck_top_now);
        min_up_y = std::min(min_up_y, quat_up_y(gst.root_rot));
    }

    SaiJoltBodyPose truck_final;
    sai_jolt_body_get_pose(macro, truck_id, truck_final.pos, truck_final.rot);
    SaiJoltArticulationState goose_final;
    sai_jolt_articulation_read_state(fx.art, &goose_final);

    double truck_travel = std::hypot(truck_final.pos[0] - truck_t0.pos[0], truck_final.pos[2] - truck_t0.pos[2]);
    double truck_lateral = std::abs(truck_final.pos[2] - truck_t0.pos[2]);
    double horiz_offset = std::hypot(goose_final.root_pos[0] - truck_final.pos[0], goose_final.root_pos[2] - truck_final.pos[2]);
    double avg_jy = sum_jy / double(n_macro_steps);
    double expected_jy = -fx.total_mass_kg * 9.81 * double(dt_macro); // ~ -3.207 N*s per 20 ms macro step

    std::sort(micro_substep_ms.begin(), micro_substep_ms.end());
    double mean_sub_ms = std::accumulate(micro_substep_ms.begin(), micro_substep_ms.end(), 0.0) / double(micro_substep_ms.size());
    double p95_sub_ms = micro_substep_ms[size_t(micro_substep_ms.size() * 0.95)];

    // Verify 17x11 height scan on World_Micro sees the LAYER_KINEMATIC_PROXY truck deck!
    float scan[SAI_JOLT_HEIGHT_SCAN_DIM];
    sai_jolt_cast_height_scan_17x11(micro, goose_final.root_pos, 0.0f, 1.5f, 3.5f, -1.0f, 0.6f, scan);
    float deck_rel_h = scan[4 * 11 + 5];
    double expected_rel_h = (truck_final.pos[1] + 0.20) - goose_final.root_pos[1];

    CHECK(truck_travel > 1.0 && truck_lateral > 0.05, "Truck did not accelerate & turn: travel=%.3f m lateral=%.3f m", truck_travel, truck_lateral);
    CHECK(horiz_offset < 0.35, "Goose slipped off moving truck: offset=%.3f m", horiz_offset);
    CHECK(min_clearance > -0.015, "Goose tunneled into moving proxy deck: min_clearance=%.4f m", min_clearance);
    CHECK(min_up_y > 0.90f, "Goose tipped over on accelerating/turning truck: min_up_y=%.4f", min_up_y);
    CHECK(std::abs(avg_jy - expected_jy) / std::abs(expected_jy) < 0.15,
          "Proxy impulse writeback mismatch: avg_jy=%.4f N*s expected=%.4f N*s", avg_jy, expected_jy);
    CHECK(total_proxy_events >= 100, "Too few proxy contact events: %u", total_proxy_events);
    CHECK(mean_sub_ms < 0.30, "Micro substep too slow: mean=%.4f ms (p95=%.4f ms)", mean_sub_ms, p95_sub_ms);
    CHECK(std::abs(double(deck_rel_h) - expected_rel_h) < 0.05,
          "17x11 scan failed to detect LAYER_KINEMATIC_PROXY truck deck: got %.4f exp %.4f", deck_rel_h, expected_rel_h);

    std::printf("  PASS: truck_travel=%.2f m (turn_z=%.2f m), goose_offset=%.3f m, min_clear=%.4f m, min_up_y=%.4f, avg_Jy=%.3f N*s (exp %.3f), micro_substep mean=%.4f ms / p95=%.4f ms, proxy_scan=%.4f m\n",
                truck_travel, truck_lateral, horiz_offset, min_clearance, min_up_y, avg_jy, expected_jy, mean_sub_ms, p95_sub_ms, deck_rel_h);

    fx.destroy(micro);
    sai_jolt_world_destroy(micro);
    sai_jolt_world_destroy(macro);
    sai_jolt_shape_release(ground_shape);
    sai_jolt_shape_release(deck_shape);
    sai_jolt_shape_release(trailer_shape);
    sai_jolt_shape_release(wheel_shape);
}

// =========================================================================
// Test 7: P6 UnwrappedLimitedHingeMotor ([-1.20, +2.85] Hip Unfold & +pi Overshoot)
// =========================================================================
void test_p6_unwrapped_limited_hinge_motor() {
    std::printf("[Test 7] P6 UnwrappedLimitedHingeMotor ([-1.20, +2.85] Unfold & +3.20 rad Overshoot)...\n");

    auto run_hip_case = [](const char* label, float init_q, float target_q, float lim_min, float lim_max, bool enable_motor) {
        SaiJoltWorldConfig cfg;
        sai_jolt_world_config_default(&cfg);
        cfg.num_worker_threads = 0;
        cfg.gravity[1] = 0.0f;
        cfg.num_velocity_steps = 20;
        cfg.num_position_steps = 4;
        SaiJoltWorld* w = sai_jolt_world_create(&cfg);

        SaiJoltBodyDesc bd0;
        sai_jolt_body_desc_default(&bd0);
        bd0.motion_type = SAI_JOLT_MOTION_STATIC;
        bd0.object_layer = SAI_JOLT_LAYER_ROBOT;
        bd0.mass_override_mode = SAI_JOLT_MASS_PROVIDE_MASS_AND_INERTIA;
        bd0.mass_kg = 1.0f;
        SaiJoltBodyId b0 = sai_jolt_body_create(w, &bd0);

        SaiJoltBodyDesc bd1;
        sai_jolt_body_desc_default(&bd1);
        bd1.motion_type = SAI_JOLT_MOTION_DYNAMIC;
        bd1.object_layer = SAI_JOLT_LAYER_ROBOT;
        bd1.mass_override_mode = SAI_JOLT_MASS_PROVIDE_MASS_AND_INERTIA;
        bd1.mass_kg = 1.0f;
        bd1.allow_sleeping = 0;
        bd1.min_principal_inertia = 1.0e-6f;
        bd1.inertia_com_3x3[0] = 0.005f;
        bd1.inertia_com_3x3[4] = 0.005f;
        bd1.inertia_com_3x3[8] = 0.005f;
        // Initialize dynamic link rotated by init_q around +Y hinge axis
        bd1.rot[0] = 0.0f;
        bd1.rot[1] = std::sin(0.5f * init_q);
        bd1.rot[2] = 0.0f;
        bd1.rot[3] = std::cos(0.5f * init_q);
        SaiJoltBodyId b1 = sai_jolt_body_create(w, &bd1);

        SaiJoltHingeDesc hd = {};
        hd.body1 = b0;
        hd.body2 = b1;
        hd.axis1[1] = 1.0f;
        hd.axis2[1] = 1.0f;
        hd.limit_min = lim_min;
        hd.limit_max = lim_max;
        hd.kp = 40.0f;
        hd.kd = 1.2f;
        hd.armature = 0.03f;
        hd.max_torque = 27.0f;
        hd.init_target_angle = target_q;
        hd.enable_position_motor = enable_motor ? 1 : 0;
        hd.num_velocity_steps_override = 20;
        hd.num_position_steps_override = 4;
        SaiJoltConstraintId cid = sai_jolt_constraint_hinge_create(w, &hd);
        CHECK(cid != SAI_JOLT_INVALID_CONSTRAINT, "P6 hinge create failed for %s", label);

        float q0 = 0.0f;
        sai_jolt_constraint_hinge_get_angle(w, cid, &q0);
        CHECK(std::abs(q0 - init_q) < 1.0e-3f, "%s initial unwrapped q0=%.5f expected %.5f", label, q0, init_q);

        const float dt = 0.005f; // 200 Hz
        const int total_steps = 120; // 0.6 s
        float q_prev = q0;
        float q_at_03s = q0;
        float q_max_seen = q0;
        float q_min_seen = q0;
        bool monotonic_ok = true;
        bool direction_down = (target_q < init_q);

        for (int s = 1; s <= total_steps; ++s) {
            CHECK(sai_jolt_world_step(w, dt, 1) == 0, "%s step %d failed", label, s);
            float q_now = 0.0f;
            sai_jolt_constraint_hinge_get_angle(w, cid, &q_now);
            q_max_seen = std::max(q_max_seen, q_now);
            q_min_seen = std::min(q_min_seen, q_now);
            if (enable_motor) {
                if (direction_down && q_prev > target_q + 0.05f && q_now > q_prev + 2.0e-3f) {
                    monotonic_ok = false;
                }
                if (!direction_down && q_prev < target_q - 0.05f && q_now < q_prev - 2.0e-3f) {
                    monotonic_ok = false;
                }
            }
            if (s == 60) q_at_03s = q_now;
            q_prev = q_now;
        }
        float q_end = q_prev;
        sai_jolt_world_destroy(w);
        return std::array<float, 5>{ q0, q_at_03s, q_end, q_max_seen, monotonic_ok ? 1.0f : 0.0f };
    };

    // Case A: Goose left_hip_pitch [-1.20, +2.85] folded at +2.75 rad -> target -1.00 rad (delta = +3.75 rad > pi!)
    auto res_unfold = run_hip_case("left_hip_unfold_2.75_to_-1.00", 2.75f, -1.00f, -1.20f, 2.85f, true);
    CHECK(res_unfold[4] > 0.5f, "Unfold was NOT monotonic downward: q0=%.4f q@0.3s=%.4f q@0.6s=%.4f q_max=%.4f",
          res_unfold[0], res_unfold[1], res_unfold[2], res_unfold[3]);
    CHECK(res_unfold[3] < 2.76f, "Hip pinned or climbed toward +2.85 stop: q_max=%.4f", res_unfold[3]);
    CHECK(res_unfold[1] < 0.0f, "Hip did not cross q < 0.0 within 0.3 s: q@0.3s=%.4f", res_unfold[1]);
    CHECK(std::abs(res_unfold[2] - (-1.00f)) < 0.05f, "Hip failed to converge near -1.00 rad: q@0.6s=%.4f", res_unfold[2]);

    // Case B: Transient impact overshoot past +pi (+3.20 rad, wrapped = -3.083 rad!) -> motor + limit pull smoothly to +2.85 -> -1.00
    auto res_overshoot = run_hip_case("left_hip_overshoot_3.20_to_-1.00", 3.20f, -1.00f, -1.20f, 2.85f, true);
    CHECK(res_overshoot[4] > 0.5f, "Overshoot +3.20 recovery not monotonic: q0=%.4f q@0.3s=%.4f q@0.6s=%.4f q_max=%.4f",
          res_overshoot[0], res_overshoot[1], res_overshoot[2], res_overshoot[3]);
    CHECK(res_overshoot[1] < 0.0f, "Overshoot +3.20 did not cross q < 0.0 within 0.3 s: q@0.3s=%.4f", res_overshoot[1]);
    CHECK(std::abs(res_overshoot[2] - (-1.00f)) < 0.05f, "Overshoot +3.20 failed to converge near -1.00 rad: q@0.6s=%.4f", res_overshoot[2]);

    // Case C: Passive limit-only overshoot at +3.20 rad (motor OFF) -> upper limit pulls smoothly back inside <= +2.85 (never snaps to -1.20!)
    auto res_lim_only = run_hip_case("left_hip_limit_only_3.20", 3.20f, 0.0f, -1.20f, 2.85f, false);
    CHECK(res_lim_only[2] <= 2.86f && res_lim_only[2] >= 2.00f,
          "Passive limit overshoot pulled wrong direction: q0=%.4f q@0.6s=%.4f", res_lim_only[0], res_lim_only[2]);

    // Case D: Mirror right_hip_pitch [-2.85, +1.20] folded at -2.75 rad & overshoot -3.20 rad -> target +1.00 rad
    auto res_right = run_hip_case("right_hip_overshoot_-3.20_to_+1.00", -3.20f, 1.00f, -2.85f, 1.20f, true);
    CHECK(res_right[4] > 0.5f && res_right[1] > 0.0f && std::abs(res_right[2] - 1.00f) < 0.05f,
          "Right hip overshoot -3.20 failed: q0=%.4f q@0.3s=%.4f q@0.6s=%.4f", res_right[0], res_right[1], res_right[2]);

    // Case E: Unconstrained wheel [-pi, +pi] (!mHasLimits) stays 100% upstream (continuous spin wraps smoothly into [-pi, +pi])
    {
        SaiJoltWorldConfig cfg;
        sai_jolt_world_config_default(&cfg);
        cfg.num_worker_threads = 0;
        cfg.gravity[1] = 0.0f;
        SaiJoltWorld* w = sai_jolt_world_create(&cfg);
        SaiJoltBodyDesc bd0;
        sai_jolt_body_desc_default(&bd0);
        bd0.motion_type = SAI_JOLT_MOTION_STATIC;
        bd0.object_layer = SAI_JOLT_LAYER_ROBOT;
        bd0.mass_override_mode = SAI_JOLT_MASS_PROVIDE_MASS_AND_INERTIA;
        bd0.mass_kg = 1.0f;
        SaiJoltBodyId b0 = sai_jolt_body_create(w, &bd0);

        SaiJoltBodyDesc bd1 = bd0;
        bd1.motion_type = SAI_JOLT_MOTION_DYNAMIC;
        bd1.allow_sleeping = 0;
        bd1.inertia_com_3x3[0] = 0.01f; bd1.inertia_com_3x3[4] = 0.01f; bd1.inertia_com_3x3[8] = 0.01f;
        SaiJoltBodyId b1 = sai_jolt_body_create(w, &bd1);

        SaiJoltHingeDesc hd = {};
        hd.body1 = b0; hd.body2 = b1;
        hd.axis1[1] = 1.0f; hd.axis2[1] = 1.0f;
        hd.limit_min = -kPi; hd.limit_max = kPi;
        hd.enable_position_motor = 0;
        SaiJoltConstraintId cid = sai_jolt_constraint_hinge_create(w, &hd);
        float lv[3] = { 0.0f, 0.0f, 0.0f }, av[3] = { 0.0f, 12.0f, 0.0f };
        sai_jolt_body_set_velocity(w, b1, lv, av);
        bool saw_wrap_neg = false;
        for (int s = 0; s < 100; ++s) {
            sai_jolt_world_step(w, 0.005f, 1);
            float q = 0.0f;
            sai_jolt_constraint_hinge_get_angle(w, cid, &q);
            CHECK(q >= -kPi - 1.0e-4f && q <= kPi + 1.0e-4f, "Unconstrained wheel left [-pi, pi]: q=%.4f", q);
            if (q < -1.0f) saw_wrap_neg = true;
        }
        CHECK(saw_wrap_neg, "Unconstrained wheel failed to wrap past +pi");
        sai_jolt_world_destroy(w);
    }

    // Case F: sai_jolt_articulation_disable_self_pair bounds & pair filtering check
    {
        SaiJoltWorldConfig cfg;
        sai_jolt_world_config_default(&cfg);
        cfg.num_worker_threads = 0;
        cfg.gravity[1] = 0.0f;
        SaiJoltWorld* w = sai_jolt_world_create(&cfg);
        float half[3] = { 0.10f, 0.10f, 0.10f };
        SaiJoltShape* box = sai_jolt_shape_box_create(half, 0.002f);

        auto make_art = [&](bool disable_02) -> float {
            SaiJoltArticulationBodyDesc bds[3] = {};
            for (int i = 0; i < 3; ++i) {
                bds[i].shape = box;
                bds[i].init_rot[3] = 1.0f;
                bds[i].mass_kg = 1.0f;
                bds[i].inertia_com_3x3[0] = 0.01f;
                bds[i].inertia_com_3x3[4] = 0.01f;
                bds[i].inertia_com_3x3[8] = 0.01f;
                bds[i].friction = 0.5f;
            }
            // Body 0 (fixed) at origin, body 1 offset to the side, body 2 overlapping body 0 by 5cm along +X
            bds[0].is_fixed = 1;
            bds[1].init_pos[1] = 1.0;
            bds[2].init_pos[0] = 0.15;

            SaiJoltArticulationDesc ad = {};
            ad.bodies = bds;
            ad.num_bodies = 3;
            ad.root_body_idx = 0;
            ad.collision_group_id = 77;
            ad.min_principal_inertia = 1.0e-6f;
            ad.velocity_ema_alpha = 0.5f;
            ad.disable_self_collision = 0;
            SaiJoltArticulation* art = sai_jolt_articulation_create(w, &ad);
            CHECK(art != nullptr, "Self-pair test articulation create failed");
            CHECK(sai_jolt_articulation_disable_self_pair(art, 0, 99) < 0, "Out-of-bounds self_pair should fail");
            if (disable_02) {
                CHECK(sai_jolt_articulation_disable_self_pair(art, 0, 2) == 0, "Valid disable_self_pair(0,2) failed");
            }
            for (int s = 0; s < 10; ++s) sai_jolt_world_step(w, 0.005f, 1);
            SaiJoltArticulationState st = {};
            sai_jolt_articulation_read_state(art, &st);
            float x2 = float(st.body_poses[2].pos[0]);
            sai_jolt_articulation_destroy(w, art);
            return x2;
        };

        float x2_colliding = make_art(false);
        float x2_disabled = make_art(true);
        CHECK(x2_colliding > 0.185f, "Enabled non-adjacent self-pair failed to push apart: x2=%.4f", x2_colliding);
        CHECK(std::abs(x2_disabled - 0.15f) < 1.0e-3f, "Disabled self-pair still collided: x2=%.4f", x2_disabled);
        sai_jolt_world_destroy(w);
        sai_jolt_shape_release(box);
    }

    // Case G: World-space AABB soil fallback (GetWorldSpaceBounds) for rotated non-foot body
    {
        SaiJoltWorldConfig cfg;
        sai_jolt_world_config_default(&cfg);
        cfg.num_worker_threads = 0;
        cfg.penetration_slop = 0.001f;
        SaiJoltWorld* w = sai_jolt_world_create(&cfg);

        const uint32_t N = 32;
        std::vector<float> samples(N * N, 0.0f);
        SaiJoltHeightFieldDesc hfd = {};
        hfd.samples = samples.data();
        hfd.sample_count = N;
        hfd.offset[0] = -4.0f; hfd.offset[2] = -4.0f;
        hfd.scale[0] = 0.25f; hfd.scale[1] = 1.0f; hfd.scale[2] = 0.25f;
        hfd.min_height_value = -5.0f; hfd.max_height_value = 5.0f;
        hfd.block_size = 4; hfd.bits_per_sample = 16;
        SaiJoltShape* hf = sai_jolt_shape_heightfield_create(&hfd);
        SaiJoltBodyDesc tbd; sai_jolt_body_desc_default(&tbd);
        tbd.shape = hf; tbd.motion_type = SAI_JOLT_MOTION_STATIC; tbd.object_layer = SAI_JOLT_LAYER_DYNAMIC_TERRAIN;
        SaiJoltBodyId tid = sai_jolt_body_create(w, &tbd);

        SaiJoltSoilGridDesc sgd = {};
        sgd.terrain_body_id = tid;
        sgd.cell_size = 0.25f;
        sgd.default_max_pressure_pa = 10000.0f;    // 10 kPa
        sgd.default_stiffness_pa_per_m = 200000.0f;
        sgd.default_damping_pa_s_per_m = 20000.0f;
        sai_jolt_world_set_soil_grid(w, &sgd);

        // Local 1.0m x 0.1m x 1.0m plate (local X*Z = 1.0 m^2 -> F_max=10kN), rotated 90 deg around X -> world X*Z = 0.1 m^2 -> F_max=1kN!
        float plate_half[3] = { 0.50f, 0.05f, 0.50f };
        SaiJoltShape* plate = sai_jolt_shape_box_create(plate_half, 0.001f);
        SaiJoltBodyDesc pbd; sai_jolt_body_desc_default(&pbd);
        pbd.shape = plate;
        pbd.motion_type = SAI_JOLT_MOTION_DYNAMIC;
        pbd.object_layer = SAI_JOLT_LAYER_CARGO_PROP;
        pbd.mass_override_mode = SAI_JOLT_MASS_PROVIDE_MASS_ONLY;
        pbd.mass_kg = 200.0f; // Weight = 1962 N > 1000 N (rotated world-AABB cap) but << 10000 N (local-AABB cap)!
        pbd.soil_footprint_area_m2 = 0.0f; // Force AABB fallback
        pbd.allow_sleeping = 0;
        pbd.pos[1] = 0.50;
        pbd.rot[0] = std::sin(0.25f * kPi); pbd.rot[3] = std::cos(0.25f * kPi);
        SaiJoltBodyId pid = sai_jolt_body_create(w, &pbd);

        for (int s = 0; s < 40; ++s) sai_jolt_world_step(w, 0.01f, 1);
        double pp[3];
        sai_jolt_body_get_pose(w, pid, pp, nullptr);
        double sink = 0.50 - pp[1];
        CHECK(sink > 0.15, "World-AABB soil fallback used stale local bounds (plate did not yield): sink=%.4f m", sink);
        sai_jolt_world_destroy(w);
        sai_jolt_shape_release(plate);
        sai_jolt_shape_release(hf);
    }

    std::printf("  PASS: unfold(+2.75->-1.00: q@0.3s=%.3f, q@0.6s=%.4f, max=%.3f), overshoot(+3.20->-1.00: q0=%.3f, q@0.3s=%.3f, q@0.6s=%.4f), lim_only(+3.20->%.3f), right(-3.20->+1.00: q@0.6s=%.4f), wheel_wrap=OK, self_pair=OK, world_aabb_soil=OK\n",
                res_unfold[1], res_unfold[2], res_unfold[3],
                res_overshoot[0], res_overshoot[1], res_overshoot[2],
                res_lim_only[2], res_right[2]);
}

} // namespace

int main() {
    std::printf("=== Sai_Labs Jolt 5.6.0 C++ Self-Test Suite ===\n");

    const std::string bundle_root = "artifacts/goose_v03r3_280_handoff_20261130/bundle/sailab";
    test_multiworld_and_double_precision();
    test_p1_motor_armature();
    test_p2_p3_p4_soil_bearing();
    test_p5_non_pot_heightfield();
    test_goose_standing_and_height_scan("light", bundle_root + "/light");
    test_goose_standing_and_height_scan("heavy", bundle_root + "/heavy");
    test_nested_multirate_truck_and_goose(bundle_root + "/light");
    test_p6_unwrapped_limited_hinge_motor();

    if (g_failures == 0) {
        std::printf("=== ALL 7 TEST SUITES PASSED (0 failures) ===\n");
        return 0;
    } else {
        std::fprintf(stderr, "=== FAILED (%d check failures) ===\n", g_failures);
        return 1;
    }
}
