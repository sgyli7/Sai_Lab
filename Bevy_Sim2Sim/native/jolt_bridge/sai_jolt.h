/*
 * Sai_Labs C++ Jolt 5.6.0 Multi-World Physics Bridge — Pure C ABI
 *
 * Design invariants:
 * - Zero global physics singletons: every world, shape, and articulation is an independent handle.
 * - Compiled with -DJPH_DOUBLE_PRECISION: all world positions are double[3] (RVec3).
 * - Right-handed Y-up engine basis (+X forward, +Y up, -Z left / +Z right), matching Bevy 0.20 & Jolt HeightFieldShape.
 * - Quaternions are unit [x, y, z, w] (xyzw).
 * - Includes Jolt 5.6.0 patches P1-P6 (see PATCHES.md):
 *     P1: 1-D hinge mMotorArmature reflected rotor inertia
 *     P2: Pair-wide manifold preview + post-solve impulse callback
 *     P3: Per-contact normal soft spring
 *     P4: Per-contact normal non-penetration impulse cap
 *     P5: HeightFieldShape::SetHeights non-power-of-two hierarchy fix
 *     P6: Stateless midpoint-unwrapped limited hinge angle & motor error
 */
#ifndef SAI_JOLT_H
#define SAI_JOLT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
    #ifdef SAI_JOLT_BUILDING_DLL
        #define SAI_JOLT_API __declspec(dllexport)
    #elif defined(SAI_JOLT_STATIC)
        #define SAI_JOLT_API
    #else
        #define SAI_JOLT_API __declspec(dllimport)
    #endif
#else
    #define SAI_JOLT_API __attribute__((visibility("default")))
#endif

/* =========================================================================
 * ABI Version & Constants
 * ========================================================================= */

#define SAI_JOLT_ABI_VERSION          1u
#define SAI_JOLT_INVALID_BODY         0xFFFFFFFFu
#define SAI_JOLT_INVALID_CONSTRAINT   0xFFFFFFFFu

#define SAI_JOLT_MAX_ART_BODIES       64u
#define SAI_JOLT_MAX_ART_JOINTS       32u
#define SAI_JOLT_MAX_TORQUE_SPEED_PTS 8u
#define SAI_JOLT_HEIGHT_SCAN_NX       17u
#define SAI_JOLT_HEIGHT_SCAN_NY       11u
#define SAI_JOLT_HEIGHT_SCAN_DIM      187u

/* Strict ObjectLayer partitioning (7 layers across 2 broadphase layers) */
typedef enum SaiJoltObjectLayer {
    SAI_JOLT_LAYER_STATIC_FLOOR    = 0, /* Walkable static floors, station geometry, slabs, ramps, stairs */
    SAI_JOLT_LAYER_DYNAMIC_TERRAIN = 1, /* Deformable HeightFieldShape terrain */
    SAI_JOLT_LAYER_OVERHANG        = 2, /* Overhead beams: collides with robot/vehicles, ignored by 17x11 height scan */
    SAI_JOLT_LAYER_MACRO_VEHICLE   = 3, /* Heavy multi-body vehicles (bulldozers, trucks) in World_Macro */
    SAI_JOLT_LAYER_ROBOT           = 4, /* Articulated robots (Goose); intra-robot self-collision controlled by CollisionGroup */
    SAI_JOLT_LAYER_CARGO_PROP      = 5, /* Dynamic cargo boxes / graspable props */
    SAI_JOLT_LAYER_KINEMATIC_PROXY = 6, /* Kinematic proxies in World_Micro mirroring World_Macro vehicles/decks */
    SAI_JOLT_LAYER_COUNT           = 7
} SaiJoltObjectLayer;

typedef enum SaiJoltMotionType {
    SAI_JOLT_MOTION_STATIC    = 0,
    SAI_JOLT_MOTION_KINEMATIC = 1,
    SAI_JOLT_MOTION_DYNAMIC   = 2
} SaiJoltMotionType;

typedef enum SaiJoltMassOverrideMode {
    SAI_JOLT_MASS_CALCULATE_FROM_SHAPE    = 0, /* Shape density computes mass + inertia */
    SAI_JOLT_MASS_PROVIDE_MASS_ONLY       = 1, /* Provided mass_kg, inertia scaled from shape */
    SAI_JOLT_MASS_PROVIDE_MASS_AND_INERTIA = 2 /* Exact mass_kg, com_local, and 3x3 inertia_com_3x3 provided */
} SaiJoltMassOverrideMode;

/* Opaque handle types */
typedef struct SaiJoltWorld        SaiJoltWorld;
typedef struct SaiJoltShape        SaiJoltShape;
typedef struct SaiJoltArticulation SaiJoltArticulation;

typedef uint32_t SaiJoltBodyId;
typedef uint32_t SaiJoltConstraintId;

/* =========================================================================
 * Common Math / Transform PODs
 * ========================================================================= */

typedef struct SaiJoltBodyPose {
    double pos[3]; /* World position (m, double precision) */
    float  rot[4]; /* Unit quaternion [x, y, z, w] */
} SaiJoltBodyPose;

typedef struct SaiJoltSubShapeDesc {
    const SaiJoltShape* shape;
    float               pos[3]; /* Local offset relative to compound origin (m) */
    float               rot[4]; /* Local rotation [x, y, z, w] */
} SaiJoltSubShapeDesc;

typedef struct SaiJoltHeightFieldDesc {
    const float* samples;              /* sample_count * sample_count heights (row-major: y * sample_count + x) */
    uint32_t     sample_count;         /* Grid vertices per side (multiple of block_size; arbitrary non-PoT supported via P5!) */
    float        offset[3];            /* World/local origin of sample (0, 0) */
    float        scale[3];             /* Spacing (step_x, height_scale, step_z) */
    float        min_height_value;     /* Pre-allocated min quantization bound (for future digging) */
    float        max_height_value;     /* Pre-allocated max quantization bound (for future piling) */
    uint32_t     block_size;           /* [2..8], default 4 */
    uint32_t     bits_per_sample;      /* [1..16], default 8 (use 12-16 for fine terrain precision) */
    float        active_edge_cos_angle;/* Default cos(5 deg) = 0.996195f */
} SaiJoltHeightFieldDesc;

/* =========================================================================
 * World Configuration
 * ========================================================================= */

typedef struct SaiJoltWorldConfig {
    uint32_t max_bodies;               /* Default 16384 */
    uint32_t max_body_pairs;           /* Default 16384 */
    uint32_t max_contact_constraints;  /* Default 8192 */
    uint32_t temp_allocator_bytes;     /* Default 16 MiB */
    uint32_t num_worker_threads;       /* 0 = inline single-thread (lowest latency for World_Micro), >0 = JobSystemThreadPool */
    float    gravity[3];               /* Default [0, -9.81, 0] */
    uint32_t num_velocity_steps;       /* Default 10 */
    uint32_t num_position_steps;       /* Default 2 */
    float    baumgarte;                /* Default 0.2f */
    float    penetration_slop;         /* Default 0.002f (pass <= 0 to keep Jolt default 0.02f) */
    float    speculative_contact_dist; /* Default 0.004f (pass <= 0 to keep Jolt default 0.02f) */
    uint8_t  deterministic_simulation; /* Default 1 */
    uint8_t  use_large_island_splitter;/* Default 1 */
    uint8_t  allow_sleeping;           /* Default 1 */
    uint8_t  _pad0;
} SaiJoltWorldConfig;

/* =========================================================================
 * Body & General Constraint Descriptors
 * ========================================================================= */

typedef struct SaiJoltBodyDesc {
    const SaiJoltShape* shape;              /* Required (unless mass_mode == PROVIDE_MASS_AND_INERTIA, where NULL creates EmptyShape) */
    double              pos[3];             /* World position of body origin (m) */
    float               rot[4];             /* World orientation [x, y, z, w] */
    uint32_t            motion_type;        /* SaiJoltMotionType */
    uint32_t            object_layer;       /* SaiJoltObjectLayer */
    uint32_t            mass_override_mode; /* SaiJoltMassOverrideMode */
    float               mass_kg;            /* Used when mass_override_mode >= 1 */
    float               com_local[3];       /* Body-frame COM offset (m), used when mass_override_mode == 2 */
    float               inertia_com_3x3[9]; /* Symmetric 3x3 inertia at COM (row-major, kg*m^2), used when mode == 2 */
    float               min_principal_inertia; /* Floor for principal moments (default 1e-6f) */
    float               friction;           /* Default 0.65f */
    float               restitution;        /* Default 0.0f */
    float               linear_damping;     /* Default 0.0f */
    float               angular_damping;    /* Default 0.0f */
    float               max_linear_velocity;/* Default 500.0f */
    float               max_angular_velocity;/* Default 47.12f */
    float               gravity_factor;     /* Default 1.0f */
    float               soil_footprint_area_m2; /* Optional explicit soil bearing area (m^2); <= 0 uses AABB horizontal footprint */
    uint32_t            collision_group_id; /* 0 = default colliding group */
    uint8_t             allow_sleeping;     /* 0 or 1 */
    uint8_t             use_linear_cast_ccd;/* 0 = Discrete, 1 = LinearCast CCD */
    uint8_t             num_velocity_steps_override; /* 0 = world default */
    uint8_t             num_position_steps_override; /* 0 = world default */
    uint64_t            user_data;          /* Opaque caller tag */
} SaiJoltBodyDesc;

typedef struct SaiJoltHingeDesc {
    SaiJoltBodyId body1;
    SaiJoltBodyId body2;
    float         pivot1[3];          /* In body1 origin frame (C++ converts to LocalToBodyCOM automatically) */
    float         pivot2[3];          /* In body2 origin frame */
    float         axis1[3];           /* Unit hinge axis in body1 frame */
    float         axis2[3];           /* Unit hinge axis in body2 frame */
    float         limit_min;          /* Radians (<= -PI means unlimited) */
    float         limit_max;          /* Radians (>= +PI means unlimited) */
    float         kp;                 /* Stiffness (N*m/rad, ESpringMode::StiffnessAndDamping) */
    float         kd;                 /* Damping (N*m*s/rad) */
    float         armature;           /* P1 reflected rotor inertia along hinge axis (kg*m^2) */
    float         max_torque;         /* Symmetric motor torque limit (N*m) */
    float         max_friction_torque;/* Passive dry friction torque when motor is off (N*m) */
    float         init_target_angle;  /* Initial motor target angle (rad) */
    uint8_t       enable_position_motor; /* 0 = off/passive, 1 = PositionAndVelocity spring motor */
    uint8_t       num_velocity_steps_override; /* 0 = world default */
    uint8_t       num_position_steps_override; /* 0 = world default */
    uint8_t       _pad0;
} SaiJoltHingeDesc;

typedef struct SaiJoltPointConstraintDesc {
    SaiJoltBodyId body1;
    SaiJoltBodyId body2;
    float         anchor1[3];         /* In body1 origin frame */
    float         anchor2[3];         /* In body2 origin frame */
    uint8_t       num_velocity_steps_override;
    uint8_t       num_position_steps_override;
    uint8_t       _pad0[2];
} SaiJoltPointConstraintDesc;

/* =========================================================================
 * Articulation (Goose V0.3R3 / General Multi-Body Robot) API
 * ========================================================================= */

typedef struct SaiJoltArticulationBodyDesc {
    const SaiJoltShape* shape;                  /* Nullable: NULL creates EmptyShape at com_local */
    double              init_pos[3];            /* Initial world position of body origin (m) */
    float               init_rot[4];            /* Initial world rotation [x, y, z, w] */
    float               mass_kg;
    float               com_local[3];           /* Body-frame COM offset (m) */
    float               inertia_com_3x3[9];     /* Full symmetric 3x3 inertia at COM in body frame (row-major, kg*m^2) */
    float               friction;
    float               restitution;
    float               soil_footprint_area_m2; /* Optional soil bearing area for feet/shells (m^2); <= 0 uses AABB */
    uint8_t             is_fixed;               /* 1 to weld body (e.g. fixed-root calibration probe) */
    uint8_t             is_left_sole;           /* 1 to accumulate into left_sole_force_n */
    uint8_t             is_right_sole;          /* 1 to accumulate into right_sole_force_n */
    uint8_t             is_head_beak;           /* 1 to accumulate into head_beak_force_n */
} SaiJoltArticulationBodyDesc;

typedef struct SaiJoltArticulationHingeDesc {
    uint32_t parent_body_idx;
    uint32_t child_body_idx;
    float    pivot_parent[3];         /* Hinge pivot in parent body-origin frame (m) */
    float    pivot_child[3];          /* Hinge pivot in child body-origin frame (m) */
    float    axis_parent[3];          /* Unit hinge axis in parent frame */
    float    axis_child[3];           /* Unit hinge axis in child frame */
    float    limit_min;               /* Hard lower stop (rad) */
    float    limit_max;               /* Hard upper stop (rad) */
    float    kp;                      /* SI proportional gain (N*m/rad) */
    float    kd;                      /* SI derivative gain (N*m*s/rad) */
    float    passive_damping;         /* Joint viscous damping (N*m*s/rad); added to motor kd or used as damping-only motor on passive joints */
    float    frictionloss;            /* Passive dry Coulomb friction loss acting in parallel with motor (N*m) */
    float    armature;                /* P1 reflected rotor inertia along hinge axis (kg*m^2) */
    float    max_torque;              /* Peak actuator torque clamp (N*m) */
    float    init_target;             /* Initial target angle (rad) */
    uint8_t  is_driven;               /* 1 = included in driven qpos/qvel/targets arrays (0..17 for Goose), 0 = passive (beak_hinge/coupler) */
    uint8_t  num_velocity_steps_override; /* e.g. 80 */
    uint8_t  num_position_steps_override; /* e.g. 8 */
    uint8_t  use_explicit_stiffness;  /* 1 = MuJoCo implicit_kd (explicit kp, unclamped implicit kd); 0 = upstream Jolt fully implicit spring */
    uint32_t torque_speed_count;      /* 0 = constant max_torque; 2..8 = piecewise-linear motor speed-torque curve (rad/s -> N*m) */
    float    torque_speed_rad_s[SAI_JOLT_MAX_TORQUE_SPEED_PTS];
    float    torque_speed_nm[SAI_JOLT_MAX_TORQUE_SPEED_PTS];
} SaiJoltArticulationHingeDesc;

typedef struct SaiJoltArticulationPointLoopDesc {
    uint32_t body1_idx;
    uint32_t body2_idx;
    float    anchor1[3];              /* In body1 origin frame (m) */
    float    anchor2[3];              /* In body2 origin frame (m) */
    uint8_t  num_velocity_steps_override;
    uint8_t  num_position_steps_override;
    uint8_t  _pad0[2];
} SaiJoltArticulationPointLoopDesc;

typedef struct SaiJoltArticulationDesc {
    const SaiJoltArticulationBodyDesc*      bodies;
    uint32_t                                num_bodies;
    const SaiJoltArticulationHingeDesc*     hinges;
    uint32_t                                num_hinges;
    const SaiJoltArticulationPointLoopDesc* point_loops;
    uint32_t                                num_point_loops;
    uint32_t                                root_body_idx;         /* Index of torso (usually 0) */
    uint32_t                                collision_group_id;    /* Unique non-zero ID disabling self-collision inside this robot */
    float                                   min_principal_inertia; /* Floor for principal moments (default 1e-6f) */
    float                                   velocity_ema_alpha;    /* 1-substep EMA alpha in (0, 1]; default 0.5f (1.0f = raw 1-substep FD) */
    float                                   max_positive_mech_power_w; /* Optional whole-robot positive mechanical power cap (W); <= 0 disables */
    uint8_t                                 disable_self_collision;/* Default 1 */
    uint8_t                                 _pad0[3];
} SaiJoltArticulationDesc;

typedef struct SaiJoltArticulationState {
    double          root_pos[3];           /* Torso world origin position (m, double precision) */
    float           root_rot[4];           /* Torso world rotation [x, y, z, w] */
    float           root_linvel_world[3];  /* Pose finite-diff world linear velocity (m/s, EMA filtered) */
    float           root_angvel_body[3];   /* Pose finite-diff torso body-frame angular velocity (rad/s, 1-substep EMA, zero Baumgarte noise) */
    float           root_angvel_raw_body[3]; /* Raw Jolt solver body-frame angular velocity (for diagnostics) */
    float           qpos[SAI_JOLT_MAX_ART_JOINTS];     /* Driven joint angles (rad) */
    float           qvel[SAI_JOLT_MAX_ART_JOINTS];     /* Pose finite-diff driven joint velocities (rad/s, 1-substep EMA) */
    float           qvel_raw[SAI_JOLT_MAX_ART_JOINTS]; /* Raw Jolt solver joint velocities (rad/s) */
    float           left_sole_force_n;     /* Exact solved normal force on left sole (N) */
    float           right_sole_force_n;    /* Exact solved normal force on right sole (N) */
    float           head_beak_force_n;     /* Exact solved contact force magnitude on head/beak links (N) */
    uint32_t        left_sole_contacts;    /* Active contact points on left sole */
    uint32_t        right_sole_contacts;   /* Active contact points on right sole */
    uint32_t        num_bodies;
    uint32_t        num_driven_joints;
    SaiJoltBodyPose body_poses[SAI_JOLT_MAX_ART_BODIES];
    SaiJoltBodyId   body_ids[SAI_JOLT_MAX_ART_BODIES];
} SaiJoltArticulationState;

/* =========================================================================
 * Nested Multi-Rate Proxy & Raycast & Soil Grid Types
 * ========================================================================= */

typedef struct SaiJoltProxyImpulse {
    SaiJoltBodyId proxy_body_id;
    float         linear_impulse[3];     /* Sum of linear impulses exerted ON proxy across N micro-substeps (N*s) */
    float         angular_impulse[3];    /* Sum of angular impulses about proxy COM across N micro-substeps (N*m*s) */
    float         total_normal_impulse;  /* Sum of scalar normal impulses (N*s) */
    uint32_t      contact_events;        /* Total solved contact manifolds involving this proxy */
} SaiJoltProxyImpulse;

typedef struct SaiJoltRayHit {
    uint8_t       hit;
    uint8_t       _pad0[3];
    SaiJoltBodyId body_id;
    uint32_t      object_layer;
    float         fraction;       /* [0, 1] along dir_len */
    double        hit_pos[3];     /* World hit position (m) */
    float         hit_normal[3];  /* World surface normal */
} SaiJoltRayHit;

typedef struct SaiJoltSoilGridDesc {
    SaiJoltBodyId terrain_body_id;           /* Terrain body using P2-P4 bearing laws (SAI_JOLT_INVALID_BODY = all LAYER_DYNAMIC_TERRAIN bodies) */
    double        origin_x;                  /* World X of cell (0, 0) minimum corner (m) */
    double        origin_z;                  /* World Z of cell (0, 0) minimum corner (m) */
    float         cell_size;                 /* Grid cell spacing in X and Z (m) */
    uint32_t      cells_x;                   /* Number of cells along X (0 = uniform defaults everywhere) */
    uint32_t      cells_z;                   /* Number of cells along Z */
    const float*  max_pressure_pa;           /* Optional [cells_z * cells_x] bearing cap p_max (Pa) */
    const float*  stiffness_pa_per_m;        /* Optional [cells_z * cells_x] soil subgrade modulus k_s (Pa/m = N/m^3) */
    const float*  damping_pa_s_per_m;        /* Optional [cells_z * cells_x] soil damping modulus c_s (Pa*s/m = N*s/m^3) */
    float         default_max_pressure_pa;   /* Fallback p_max (Pa); <= 0 or FLT_MAX disables cap */
    float         default_stiffness_pa_per_m;/* Fallback k_s (Pa/m) */
    float         default_damping_pa_s_per_m;/* Fallback c_s (Pa*s/m) */
    float         default_footprint_area_m2; /* Fallback area when body has no explicit footprint (<= 0 uses body horizontal AABB area) */
} SaiJoltSoilGridDesc;

/* =========================================================================
 * Version & Diagnostics
 * ========================================================================= */

SAI_JOLT_API uint32_t sai_jolt_abi_version(void);
SAI_JOLT_API uint32_t sai_jolt_patch_flags(void); /* Bitmask: bit0=P1, bit1=P2, bit2=P3, bit3=P4, bit4=P5, bit5=DOUBLE_PRECISION, bit6=P6 */

/* =========================================================================
 * Ref-Counted Shared Shapes (Zero-Copy Across Macro & Micro Worlds)
 * ========================================================================= */

SAI_JOLT_API SaiJoltShape* sai_jolt_shape_box_create(const float half_extents[3], float convex_radius);
SAI_JOLT_API SaiJoltShape* sai_jolt_shape_sphere_create(float radius);
SAI_JOLT_API SaiJoltShape* sai_jolt_shape_capsule_create(float half_height, float radius);
SAI_JOLT_API SaiJoltShape* sai_jolt_shape_convex_hull_create(const float* points_xyz, uint32_t num_points, float max_convex_radius);
SAI_JOLT_API SaiJoltShape* sai_jolt_shape_mesh_create(const float* vertices_xyz, uint32_t num_vertices, const uint32_t* indices, uint32_t num_indices);
SAI_JOLT_API SaiJoltShape* sai_jolt_shape_compound_create(const SaiJoltSubShapeDesc* sub_shapes, uint32_t num_sub_shapes);
SAI_JOLT_API SaiJoltShape* sai_jolt_shape_heightfield_create(const SaiJoltHeightFieldDesc* desc);

/* Local dirty-block update on dynamic HeightFieldShape (uses P5 non-PoT hierarchy fix).
 * x, y, size_x, size_y must be multiples of block_size. Returns 0 on success. */
SAI_JOLT_API int32_t sai_jolt_shape_heightfield_set_heights(
    SaiJoltShape* hf_shape,
    uint32_t x,
    uint32_t y,
    uint32_t size_x,
    uint32_t size_y,
    const float* heights,
    int32_t stride);

/* Exact local surface height query on a HeightFieldShape. Returns 1 if hit, 0 if out of bounds / hole. */
SAI_JOLT_API int32_t sai_jolt_shape_heightfield_get_height_at(
    const SaiJoltShape* hf_shape,
    float local_x,
    float local_z,
    float* out_y);

SAI_JOLT_API void sai_jolt_shape_retain(SaiJoltShape* shape);
SAI_JOLT_API void sai_jolt_shape_release(SaiJoltShape* shape);

/* =========================================================================
 * Multi-Instance World Lifecycle & Stepping
 * ========================================================================= */

SAI_JOLT_API void          sai_jolt_world_config_default(SaiJoltWorldConfig* out_cfg);
SAI_JOLT_API SaiJoltWorld* sai_jolt_world_create(const SaiJoltWorldConfig* cfg);
SAI_JOLT_API void          sai_jolt_world_destroy(SaiJoltWorld* world);
SAI_JOLT_API void          sai_jolt_world_optimize_broadphase(SaiJoltWorld* world);

/* Advance world by dt (seconds) using collision_steps substeps (default 1).
 * Automatically updates pose finite-difference states on all articulations in this world.
 * Returns 0 on success, non-zero on error. */
SAI_JOLT_API int32_t sai_jolt_world_step(SaiJoltWorld* world, float dt, uint32_t collision_steps);

/* =========================================================================
 * General Body & Constraint API (Terrain, Props, Trucks, Bulldozers)
 * ========================================================================= */

SAI_JOLT_API void          sai_jolt_body_desc_default(SaiJoltBodyDesc* out_desc);
SAI_JOLT_API SaiJoltBodyId sai_jolt_body_create(SaiJoltWorld* world, const SaiJoltBodyDesc* desc);
SAI_JOLT_API void          sai_jolt_body_destroy(SaiJoltWorld* world, SaiJoltBodyId body_id);

SAI_JOLT_API int32_t sai_jolt_body_get_pose(const SaiJoltWorld* world, SaiJoltBodyId body_id, double out_pos[3], float out_rot[4]);
SAI_JOLT_API int32_t sai_jolt_body_get_com_pose(const SaiJoltWorld* world, SaiJoltBodyId body_id, double out_com_pos[3], float out_rot[4]);
SAI_JOLT_API int32_t sai_jolt_body_get_velocity(const SaiJoltWorld* world, SaiJoltBodyId body_id, float out_linvel[3], float out_angvel[3]);
SAI_JOLT_API int32_t sai_jolt_body_set_pose(SaiJoltWorld* world, SaiJoltBodyId body_id, const double pos[3], const float rot[4], uint8_t activate);
SAI_JOLT_API int32_t sai_jolt_body_set_velocity(SaiJoltWorld* world, SaiJoltBodyId body_id, const float linvel[3], const float angvel[3]);

SAI_JOLT_API void sai_jolt_body_add_force(SaiJoltWorld* world, SaiJoltBodyId body_id, const float force[3]);
SAI_JOLT_API void sai_jolt_body_add_torque(SaiJoltWorld* world, SaiJoltBodyId body_id, const float torque[3]);
SAI_JOLT_API void sai_jolt_body_add_impulse(SaiJoltWorld* world, SaiJoltBodyId body_id, const float impulse[3]);
SAI_JOLT_API void sai_jolt_body_add_angular_impulse(SaiJoltWorld* world, SaiJoltBodyId body_id, const float ang_impulse[3]);
SAI_JOLT_API void sai_jolt_body_move_kinematic(SaiJoltWorld* world, SaiJoltBodyId body_id, const double target_pos[3], const float target_rot[4], float dt);
SAI_JOLT_API void sai_jolt_body_notify_shape_changed(SaiJoltWorld* world, SaiJoltBodyId body_id, uint8_t update_mass_properties, uint8_t activate);
SAI_JOLT_API void sai_jolt_body_set_soil_footprint(SaiJoltWorld* world, SaiJoltBodyId body_id, float area_m2);

SAI_JOLT_API SaiJoltConstraintId sai_jolt_constraint_hinge_create(SaiJoltWorld* world, const SaiJoltHingeDesc* desc);
SAI_JOLT_API int32_t             sai_jolt_constraint_hinge_set_motor_target(SaiJoltWorld* world, SaiJoltConstraintId cid, float target_angle, float target_vel);
SAI_JOLT_API int32_t             sai_jolt_constraint_hinge_get_angle(const SaiJoltWorld* world, SaiJoltConstraintId cid, float* out_angle);
SAI_JOLT_API SaiJoltConstraintId sai_jolt_constraint_point_create(SaiJoltWorld* world, const SaiJoltPointConstraintDesc* desc);
SAI_JOLT_API SaiJoltConstraintId sai_jolt_constraint_fixed_create(SaiJoltWorld* world, SaiJoltBodyId body1, SaiJoltBodyId body2);
SAI_JOLT_API void                sai_jolt_constraint_destroy(SaiJoltWorld* world, SaiJoltConstraintId cid);

/* =========================================================================
 * Articulation (Goose) API
 * ========================================================================= */

SAI_JOLT_API SaiJoltArticulation* sai_jolt_articulation_create(SaiJoltWorld* world, const SaiJoltArticulationDesc* desc);
SAI_JOLT_API void                 sai_jolt_articulation_destroy(SaiJoltWorld* world, SaiJoltArticulation* art);

SAI_JOLT_API int32_t sai_jolt_articulation_set_joint_targets(SaiJoltArticulation* art, const float* targets, uint32_t count);
SAI_JOLT_API int32_t sai_jolt_articulation_set_joint_targets_with_torque_scale(SaiJoltArticulation* art, const float* targets, uint32_t count, float torque_scale);
SAI_JOLT_API int32_t sai_jolt_articulation_read_state(const SaiJoltArticulation* art, SaiJoltArticulationState* out_state);
SAI_JOLT_API int32_t sai_jolt_articulation_disable_self_pair(SaiJoltArticulation* art, uint32_t body_idx_a, uint32_t body_idx_b);

/* =========================================================================
 * Nested Multi-Rate Proxy API (World_Macro 50 Hz <-> World_Micro 200/400 Hz)
 * ========================================================================= */

/* Create a kinematic proxy body in micro_world sharing an existing ref-counted SaiJoltShape* from macro_world (zero copy). */
SAI_JOLT_API SaiJoltBodyId sai_jolt_proxy_create(
    SaiJoltWorld* micro_world,
    const SaiJoltShape* shared_shape,
    const double init_pos[3],
    const float init_rot[4],
    float friction,
    float restitution);

/* Advance micro_world by `substeps` micro-steps covering `dt_macro` (dt_micro = dt_macro / substeps).
 * For each substep k = 1..substeps, moves every proxy smoothly via BodyInterface::MoveKinematic(slerp(t0, t1, k/N), dt_micro)
 * and accumulates exact solved contact impulses (sum_J, sum_tau) exerted ON each proxy into out_proxy_impulses[0..num_proxies-1].
 * Caller writes out_proxy_impulses back to World_Macro via sai_jolt_body_add_impulse / sai_jolt_body_add_angular_impulse. */
SAI_JOLT_API int32_t sai_jolt_world_step_nested(
    SaiJoltWorld* micro_world,
    const SaiJoltBodyId* proxy_ids,
    const SaiJoltBodyPose* t0_poses,
    const SaiJoltBodyPose* t1_poses,
    uint32_t num_proxies,
    uint32_t substeps,
    float dt_macro,
    SaiJoltProxyImpulse* out_proxy_impulses);

/* =========================================================================
 * Perception Raycasters & Soil Bearing Grid Hook (P2-P4)
 * ========================================================================= */

/* Batch 17x11 ego-yaw downward height scan.
 * Strictly hits LAYER_STATIC_FLOOR | LAYER_DYNAMIC_TERRAIN | LAYER_MACRO_VEHICLE | LAYER_KINEMATIC_PROXY
 * and ignores LAYER_ROBOT, LAYER_OVERHANG, and LAYER_CARGO_PROP.
 * Output is row-major [ix * 11 + iy] relative heights clamped to [min_rel_h, max_rel_h] (min_rel_h on miss). */
SAI_JOLT_API int32_t sai_jolt_cast_height_scan_17x11(
    const SaiJoltWorld* world,
    const double root_pos_engine[3],
    float yaw_rad,
    float ray_start_above_root_m,
    float ray_length_m,
    float min_rel_h,
    float max_rel_h,
    float out_heights_187[SAI_JOLT_HEIGHT_SCAN_DIM]);

/* General single-ray query filtered by a bitmask of (1u << SaiJoltObjectLayer). */
SAI_JOLT_API int32_t sai_jolt_cast_ray(
    const SaiJoltWorld* world,
    const double origin[3],
    const float dir_len[3],
    uint32_t layer_mask,
    SaiJoltRayHit* out_hit);

/* Attach or update soil grid bearing parameters driving P2-P4 (disabled by default until attached). */
SAI_JOLT_API int32_t sai_jolt_world_set_soil_grid(SaiJoltWorld* world, const SaiJoltSoilGridDesc* desc);
SAI_JOLT_API void    sai_jolt_world_clear_soil_grid(SaiJoltWorld* world);

#ifdef __cplusplus
}
#endif

#endif /* SAI_JOLT_H */
