// Jolt Physics Library (https://github.com/jrouwe/JoltPhysics)
// SPDX-FileCopyrightText: 2021 Jorrit Rouwe
// SPDX-License-Identifier: MIT

#pragma once

#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Constraints/ConstraintPart/SpringPart.h>
#include <Jolt/Physics/Constraints/SpringSettings.h>
#include <Jolt/Physics/StateRecorder.h>

JPH_NAMESPACE_BEGIN

/// Constraint that constrains rotation along 1 axis
///
/// Based on: "Constraints Derivation for Rigid Body Simulation in 3D" - Daniel Chappuis, see section 2.4.5
///
/// Constraint equation (eq 108):
///
/// \f[C = \theta(t) - \theta_{min}\f]
///
/// Jacobian (eq 109):
///
/// \f[J = \begin{bmatrix}0 & -a^T & 0 & a^T\end{bmatrix}\f]
///
/// Used terms (here and below, everything in world space):\n
/// a = axis around which rotation is constrained (normalized).\n
/// x1, x2 = center of mass for the bodies.\n
/// v = [v1, w1, v2, w2].\n
/// v1, v2 = linear velocity of body 1 and 2.\n
/// w1, w2 = angular velocity of body 1 and 2.\n
/// M = mass matrix, a diagonal matrix of the mass and inertia with diagonal [m1, I1, m2, I2].\n
/// \f$K^{-1} = \left( J M^{-1} J^T \right)^{-1}\f$ = effective mass.\n
/// b = velocity bias.\n
/// \f$\beta\f$ = baumgarte constant.
class AngleConstraintPart
{
	/// Internal helper function to update velocities of bodies after Lagrange multiplier is calculated
	JPH_INLINE bool				ApplyVelocityStep(Body &ioBody1, Body &ioBody2, float inLambda) const
	{
		// Apply impulse if delta is not zero
		if (inLambda != 0.0f)
		{
			// Calculate velocity change due to constraint
			//
			// Impulse:
			// P = J^T lambda
			//
			// Euler velocity integration:
			// v' = v + M^-1 P
			if (ioBody1.IsDynamic())
				ioBody1.GetMotionProperties()->SubAngularVelocityStep(inLambda * mInvI1_Axis);
			if (ioBody2.IsDynamic())
				ioBody2.GetMotionProperties()->AddAngularVelocityStep(inLambda * mInvI2_Axis);
			return true;
		}

		return false;
	}

	/// Internal helper function to calculate the inverse effective mass
	JPH_INLINE float				CalculateInverseEffectiveMass(const Body &inBody1, const Body &inBody2, Vec3Arg inWorldSpaceAxis)
	{
		JPH_ASSERT(inWorldSpaceAxis.IsNormalized(1.0e-4f));

		// Calculate properties used below
		mInvI1_Axis = inBody1.IsDynamic()? inBody1.GetMotionProperties()->MultiplyWorldSpaceInverseInertiaByVector(inBody1.GetRotation(), inWorldSpaceAxis) : Vec3::sZero();
		mInvI2_Axis = inBody2.IsDynamic()? inBody2.GetMotionProperties()->MultiplyWorldSpaceInverseInertiaByVector(inBody2.GetRotation(), inWorldSpaceAxis) : Vec3::sZero();

		// Calculate inverse effective mass: K = J M^-1 J^T
		return inWorldSpaceAxis.Dot(mInvI1_Axis + mInvI2_Axis);
	}

public:
	/// Calculate properties used during the functions below. Creates a constraint without spring.
	/// @param inBody1 The first body that this constraint is attached to
	/// @param inBody2 The second body that this constraint is attached to
	/// @param inWorldSpaceAxis The axis of rotation along which the constraint acts (normalized)
	/// Set the following terms to zero if you don't want to drive the constraint to zero with a spring:
	/// @param inBias Bias term (b) for the constraint impulse: lambda = J v + b
#if SAI_JOLT_PATCH_MOTOR_ARMATURE
	inline void					CalculateConstraintProperties(const Body &inBody1, const Body &inBody2, Vec3Arg inWorldSpaceAxis, float inBias = 0.0f, float inArmature = 0.0f)
	{
		float inv_effective_mass_body = CalculateInverseEffectiveMass(inBody1, inBody2, inWorldSpaceAxis);

		if (inv_effective_mass_body == 0.0f)
			Deactivate();
		else
		{
			mInvEffectiveMassBody = inv_effective_mass_body;
			mArmature = inArmature > 0.0f ? inArmature : 0.0f;
			mUseImplicitKd = false;
			mMotorFrictionImpulse = 0.0f;
			mInitialRelativeAngularVelocity = mArmature > 0.0f ? inWorldSpaceAxis.Dot(inBody2.GetAngularVelocity() - inBody1.GetAngularVelocity()) : 0.0f;
			if (mArmature == 0.0f)
				mArmatureLambda = 0.0f;
			mDampingLambda = 0.0f;
			mFrictionLambda = 0.0f;
			float inv_effective_mass = mArmature > 0.0f ? inv_effective_mass_body / (1.0f + inv_effective_mass_body * mArmature) : inv_effective_mass_body;
			mEffectiveMass = 1.0f / inv_effective_mass;
			mSpringPart.CalculateSpringPropertiesWithBias(inBias);
		}
	}
#else
	inline void					CalculateConstraintProperties(const Body &inBody1, const Body &inBody2, Vec3Arg inWorldSpaceAxis, float inBias = 0.0f)
	{
		float inv_effective_mass = CalculateInverseEffectiveMass(inBody1, inBody2, inWorldSpaceAxis);

		if (inv_effective_mass == 0.0f)
			Deactivate();
		else
		{
			mEffectiveMass = 1.0f / inv_effective_mass;
			mSpringPart.CalculateSpringPropertiesWithBias(inBias);
		}
	}
#endif

	/// Calculate properties used during the functions below. Set inFrequency to zero if you don't want to drive using a spring.
	/// @param inDeltaTime Time step
	/// @param inBody1 The first body that this constraint is attached to
	/// @param inBody2 The second body that this constraint is attached to
	/// @param inWorldSpaceAxis The axis of rotation along which the constraint acts (normalized)
	/// @param inBias Bias term (b) for the constraint impulse: lambda = J v + b
	///	@param inC Value of the constraint equation (C)
	///	@param inFrequency Oscillation frequency (Hz)
	///	@param inDamping Damping factor (0 = no damping, 1 = critical damping)
	inline void					CalculateConstraintPropertiesWithFrequencyAndDamping(float inDeltaTime, const Body &inBody1, const Body &inBody2, Vec3Arg inWorldSpaceAxis, float inBias, float inC, float inFrequency, float inDamping)
	{
		float inv_effective_mass = CalculateInverseEffectiveMass(inBody1, inBody2, inWorldSpaceAxis);

		if (inv_effective_mass == 0.0f)
			Deactivate();
		else if (inFrequency > 0.0f)
			mSpringPart.CalculateSpringPropertiesWithFrequencyAndDamping(inDeltaTime, inv_effective_mass, inBias, inC, inFrequency, inDamping, mEffectiveMass);
		else
		{
			mEffectiveMass = 1.0f / inv_effective_mass;
			mSpringPart.CalculateSpringPropertiesWithBias(inBias);
		}
	}

	/// Calculate properties used during the functions below. Set inStiffness and inDamping to zero if you don't want to drive using a spring.
	/// @param inDeltaTime Time step
	/// @param inBody1 The first body that this constraint is attached to
	/// @param inBody2 The second body that this constraint is attached to
	/// @param inWorldSpaceAxis The axis of rotation along which the constraint acts (normalized)
	/// @param inBias Bias term (b) for the constraint impulse: lambda = J v + b
	///	@param inC Value of the constraint equation (C)
	///	@param inStiffness Spring stiffness k.
	///	@param inDamping Spring damping coefficient c.
	inline void					CalculateConstraintPropertiesWithStiffnessAndDamping(float inDeltaTime, const Body &inBody1, const Body &inBody2, Vec3Arg inWorldSpaceAxis, float inBias, float inC, float inStiffness, float inDamping)
	{
		float inv_effective_mass = CalculateInverseEffectiveMass(inBody1, inBody2, inWorldSpaceAxis);

		if (inv_effective_mass == 0.0f)
			Deactivate();
		else if (inStiffness > 0.0f || inDamping > 0.0f)
			mSpringPart.CalculateSpringPropertiesWithStiffnessAndDamping(inDeltaTime, inv_effective_mass, inBias, inC, inStiffness, inDamping, mEffectiveMass);
		else
		{
			mEffectiveMass = 1.0f / inv_effective_mass;
			mSpringPart.CalculateSpringPropertiesWithBias(inBias);
		}
	}

	/// Calculate properties used during the functions below based on inSpringSettings.
	/// Turns to a hard limit when inSpringSettings has stiffness / frequency = 0
	inline void					CalculateConstraintPropertiesWithSettingsForLimit(float inDeltaTime, const Body &inBody1, const Body &inBody2, Vec3Arg inWorldSpaceAxis, float inBias, float inC, const SpringSettings &inSpringSettings)
	{
		float inv_effective_mass = CalculateInverseEffectiveMass(inBody1, inBody2, inWorldSpaceAxis);

		if (inv_effective_mass == 0.0f)
			Deactivate();
		else if (!inSpringSettings.HasStiffness())
		{
			mEffectiveMass = 1.0f / inv_effective_mass;
			mSpringPart.CalculateSpringPropertiesWithBias(inBias);
		}
		else
			mSpringPart.CalculateSpringPropertiesWithSettings(inDeltaTime, inv_effective_mass, inBias, inC, inSpringSettings, mEffectiveMass);
	}

	/// Calculate properties used during the functions below based on inSpringSettings.
	/// Assumes the spring has either stiffness or damping.
#if SAI_JOLT_PATCH_MOTOR_ARMATURE
	inline void					CalculateConstraintPropertiesWithSettingsForMotor(float inDeltaTime, const Body &inBody1, const Body &inBody2, Vec3Arg inWorldSpaceAxis, float inBias, float inC, const SpringSettings &inSpringSettings, float inArmature = 0.0f, bool inExplicitStiffness = false, float inFrictionTorque = 0.0f)
	{
		JPH_ASSERT(inSpringSettings.HasStiffnessOrDamping());

		float inv_effective_mass_body = CalculateInverseEffectiveMass(inBody1, inBody2, inWorldSpaceAxis);

		if (inv_effective_mass_body == 0.0f)
			Deactivate();
		else
		{
			mInvEffectiveMassBody = inv_effective_mass_body;
			mArmature = inArmature > 0.0f ? inArmature : 0.0f;
			mInitialRelativeAngularVelocity = mArmature > 0.0f ? inWorldSpaceAxis.Dot(inBody2.GetAngularVelocity() - inBody1.GetAngularVelocity()) : 0.0f;
			if (mArmature == 0.0f)
				mArmatureLambda = 0.0f;
			mMotorFrictionImpulse = (inFrictionTorque > 0.0f && inDeltaTime > 0.0f) ? (inDeltaTime * inFrictionTorque) : 0.0f;
			if (mMotorFrictionImpulse == 0.0f)
				mFrictionLambda = 0.0f;
			// Reflected rotor inertia along 1-D hinge axis only: I_eff_arm = I_eff + A => inv_eff = inv_eff_body / (1 + inv_eff_body * A)
			float inv_effective_mass = mArmature > 0.0f ? inv_effective_mass_body / (1.0f + inv_effective_mass_body * mArmature) : inv_effective_mass_body;
			if (inExplicitStiffness && inSpringSettings.mMode == ESpringMode::StiffnessAndDamping)
			{
				// Exact MuJoCo implicitfast (implicit_kd) motor law:
				//   tau_spring = clamp(-k * C, min_tau, max_tau)
				//   tau_damp   = -c * (u_new + bias)  (unclamped implicit dof_damping)
				// Eliminates Jolt SpringPart's phantom +dt*k overdamping while keeping velocity damping c and armature A exact & implicit.
				mUseImplicitKd = true;
				mMotorDtK = inDeltaTime * inSpringSettings.mStiffness;
				mMotorDtC = inDeltaTime * inSpringSettings.mDamping;
				mMotorBias = inBias;
				mMotorC = inC;
				mEffectiveMass = 1.0f / inv_effective_mass;
				mSpringPart.CalculateSpringPropertiesWithBias(0.0f);
			}
			else
			{
				mUseImplicitKd = false;
				mDampingLambda = 0.0f;
				mSpringPart.CalculateSpringPropertiesWithSettings(inDeltaTime, inv_effective_mass, inBias, inC, inSpringSettings, mEffectiveMass);
			}
		}
	}
#else
	inline void					CalculateConstraintPropertiesWithSettingsForMotor(float inDeltaTime, const Body &inBody1, const Body &inBody2, Vec3Arg inWorldSpaceAxis, float inBias, float inC, const SpringSettings &inSpringSettings)
	{
		JPH_ASSERT(inSpringSettings.HasStiffnessOrDamping());

		float inv_effective_mass = CalculateInverseEffectiveMass(inBody1, inBody2, inWorldSpaceAxis);

		if (inv_effective_mass == 0.0f)
			Deactivate();
		else
			mSpringPart.CalculateSpringPropertiesWithSettings(inDeltaTime, inv_effective_mass, inBias, inC, inSpringSettings, mEffectiveMass);
	}
#endif

	/// Deactivate this constraint
	inline void					Deactivate()
	{
		mEffectiveMass = 0.0f;
		mTotalLambda = 0.0f;
#if SAI_JOLT_PATCH_MOTOR_ARMATURE
		mArmature = 0.0f;
		mArmatureLambda = 0.0f;
		mDampingLambda = 0.0f;
		mFrictionLambda = 0.0f;
		mUseImplicitKd = false;
		mMotorFrictionImpulse = 0.0f;
#endif
	}

	/// Check if constraint is active
	inline bool					IsActive() const
	{
		return mEffectiveMass != 0.0f;
	}

	/// Must be called from the WarmStartVelocityConstraint call to apply the previous frame's impulses
	/// @param ioBody1 The first body that this constraint is attached to
	/// @param ioBody2 The second body that this constraint is attached to
	/// @param inWarmStartImpulseRatio Ratio of new step to old time step (dt_new / dt_old) for scaling the lagrange multiplier of the previous frame
	inline void					WarmStart(Body &ioBody1, Body &ioBody2, float inWarmStartImpulseRatio)
	{
		mTotalLambda *= inWarmStartImpulseRatio;
#if SAI_JOLT_PATCH_MOTOR_ARMATURE
		// Do NOT warm-start inertial armature, unclamped implicit damping, or passive dry-friction impulses across steps.
		mArmatureLambda = 0.0f;
		mDampingLambda = 0.0f;
		mFrictionLambda = 0.0f;
#endif
		ApplyVelocityStep(ioBody1, ioBody2, mTotalLambda);
	}

	/// Iteratively update the velocity constraint. Makes sure d/dt C(...) = 0, where C is the constraint equation.
	/// @param ioBody1 The first body that this constraint is attached to
	/// @param ioBody2 The second body that this constraint is attached to
	/// @param inWorldSpaceAxis The axis of rotation along which the constraint acts (normalized)
	/// @param inMinLambda Minimum angular impulse to apply (N m s)
	/// @param inMaxLambda Maximum angular impulse to apply (N m s)
	inline bool					SolveVelocityConstraint(Body &ioBody1, Body &ioBody2, Vec3Arg inWorldSpaceAxis, float inMinLambda, float inMaxLambda)
	{
#if SAI_JOLT_PATCH_MOTOR_ARMATURE
		if (mUseImplicitKd)
		{
			// Exact closed-form MuJoCo implicitfast (implicit_kd) block KKT elimination:
			//   lam_spring = clamp(-dt * kp * C, inMinLambda, inMaxLambda)  [clamped motor torque]
			//   lam_damp   = -dt * c * (u_new + bias)                       [unclamped implicit dof_damping]
			//   lam_arm    = -A * (u_new - u_init)                          [unclamped reflected rotor inertia]
			//   lam_fric   in [-dt * frictionloss, +dt * frictionloss]      [parallel Coulomb dry friction]
			float u = inWorldSpaceAxis.Dot(ioBody2.GetAngularVelocity() - ioBody1.GetAngularVelocity());
			float k_body = mInvEffectiveMassBody;
			float prev_sum = mTotalLambda + mDampingLambda + mArmatureLambda + mFrictionLambda;
			float u_free = u - k_body * prev_sum;

			float inv_denom = 1.0f / (1.0f + k_body * (mArmature + mMotorDtC));
			float k_eff = k_body * inv_denom;
			float u_base = (u_free + k_body * (mArmature * mInitialRelativeAngularVelocity - mMotorDtC * mMotorBias)) * inv_denom;

			float new_spring_lambda = Clamp(-mMotorDtK * mMotorC, inMinLambda, inMaxLambda);
			float u_no_fric = u_base + k_eff * new_spring_lambda;

			float new_friction_lambda = 0.0f;
			if (mMotorFrictionImpulse > 0.0f)
			{
				new_friction_lambda = Clamp(-u_no_fric / k_eff, -mMotorFrictionImpulse, mMotorFrictionImpulse);
			}

			float u_new = u_no_fric + k_eff * new_friction_lambda;
			float new_damping_lambda = -mMotorDtC * (u_new + mMotorBias);
			float new_armature_lambda = mArmature > 0.0f ? (-mArmature * (u_new - mInitialRelativeAngularVelocity)) : 0.0f;
			float delta_total_lambda = (new_spring_lambda + new_damping_lambda + new_armature_lambda + new_friction_lambda) - prev_sum;

			mTotalLambda = new_spring_lambda;
			mDampingLambda = new_damping_lambda;
			mArmatureLambda = new_armature_lambda;
			mFrictionLambda = new_friction_lambda;
			return ApplyVelocityStep(ioBody1, ioBody2, delta_total_lambda);
		}
		else if (mArmature > 0.0f || mMotorFrictionImpulse > 0.0f)
		{
			// Exact closed-form block KKT elimination for standard SpringPart / Velocity / Off modes with armature + friction.
			float u = inWorldSpaceAxis.Dot(ioBody2.GetAngularVelocity() - ioBody1.GetAngularVelocity());
			float k_body = mInvEffectiveMassBody;
			float k_arm = mArmature > 0.0f ? (k_body / (1.0f + k_body * mArmature)) : k_body;
			float prev_sum = mTotalLambda + mArmatureLambda + mFrictionLambda;
			float u_arm0 = mArmature > 0.0f
				? (u - k_arm * (prev_sum + mArmature * (u - mInitialRelativeAngularVelocity)))
				: (u - k_body * prev_sum);

			auto solve_motor_for_u0 = [&](float u0) -> float {
				return Clamp(-mEffectiveMass * (u0 + mSpringPart.GetBias(0.0f)), inMinLambda, inMaxLambda);
			};

			float new_motor_lambda = 0.0f;
			float new_friction_lambda = 0.0f;
			if (mMotorFrictionImpulse > 0.0f)
			{
				// Exact 1-D dry Coulomb friction KKT: check sticking at u_new == 0 first.
				float lam_m_stick = solve_motor_for_u0(0.0f);
				float lam_f_req = -(u_arm0 / k_arm) - lam_m_stick;
				if (abs(lam_f_req) <= mMotorFrictionImpulse)
				{
					new_motor_lambda = lam_m_stick;
					new_friction_lambda = lam_f_req;
				}
				else
				{
					new_friction_lambda = (lam_f_req > 0.0f) ? mMotorFrictionImpulse : -mMotorFrictionImpulse;
					new_motor_lambda = solve_motor_for_u0(u_arm0 + k_arm * new_friction_lambda);
				}
			}
			else
			{
				new_motor_lambda = solve_motor_for_u0(u_arm0);
			}

			float u_new = u_arm0 + k_arm * (new_motor_lambda + new_friction_lambda);
			float new_armature_lambda = mArmature > 0.0f ? (-mArmature * (u_new - mInitialRelativeAngularVelocity)) : 0.0f;
			float delta_total_lambda = (new_motor_lambda + new_armature_lambda + new_friction_lambda) - prev_sum;
			mTotalLambda = new_motor_lambda;
			mDampingLambda = 0.0f;
			mArmatureLambda = new_armature_lambda;
			mFrictionLambda = new_friction_lambda;
			return ApplyVelocityStep(ioBody1, ioBody2, delta_total_lambda);
		}
#endif
		// Lagrange multiplier is:
		//
		// lambda = -K^-1 (J v + b)
		float lambda = mEffectiveMass * (inWorldSpaceAxis.Dot(ioBody1.GetAngularVelocity() - ioBody2.GetAngularVelocity()) - mSpringPart.GetBias(mTotalLambda));
		float new_lambda = Clamp(mTotalLambda + lambda, inMinLambda, inMaxLambda); // Clamp impulse
		lambda = new_lambda - mTotalLambda; // Lambda potentially got clamped, calculate the new impulse to apply
		mTotalLambda = new_lambda; // Store accumulated impulse

		return ApplyVelocityStep(ioBody1, ioBody2, lambda);
	}

	/// Return lagrange multiplier
	float						GetTotalLambda() const
	{
		return mTotalLambda;
	}

	/// Iteratively update the position constraint. Makes sure C(...) == 0.
	/// @param ioBody1 The first body that this constraint is attached to
	/// @param ioBody2 The second body that this constraint is attached to
	/// @param inC Value of the constraint equation (C)
	/// @param inBaumgarte Baumgarte constant (fraction of the error to correct)
	inline bool					SolvePositionConstraint(Body &ioBody1, Body &ioBody2, float inC, float inBaumgarte) const
	{
		// Only apply position constraint when the constraint is hard, otherwise the velocity bias will fix the constraint
		if (inC != 0.0f && !mSpringPart.IsActive())
		{
			// Calculate lagrange multiplier (lambda) for Baumgarte stabilization:
			//
			// lambda = -K^-1 * beta / dt * C
			//
			// We should divide by inDeltaTime, but we should multiply by inDeltaTime in the Euler step below so they're cancelled out
			float lambda = -mEffectiveMass * inBaumgarte * inC;

			// Directly integrate velocity change for one time step
			//
			// Euler velocity integration:
			// dv = M^-1 P
			//
			// Impulse:
			// P = J^T lambda
			//
			// Euler position integration:
			// x' = x + dv * dt
			//
			// Note we don't accumulate velocities for the stabilization. This is using the approach described in 'Modeling and
			// Solving Constraints' by Erin Catto presented at GDC 2007. On slide 78 it is suggested to split up the Baumgarte
			// stabilization for positional drift so that it does not actually add to the momentum. We combine an Euler velocity
			// integrate + a position integrate and then discard the velocity change.
			if (ioBody1.IsDynamic())
				ioBody1.SubRotationStep(lambda * mInvI1_Axis);
			if (ioBody2.IsDynamic())
				ioBody2.AddRotationStep(lambda * mInvI2_Axis);
			return true;
		}

		return false;
	}

	/// Save state of this constraint part
	void						SaveState(StateRecorder &inStream) const
	{
		inStream.Write(mTotalLambda);
#if SAI_JOLT_PATCH_MOTOR_ARMATURE
		inStream.Write(mArmatureLambda);
		inStream.Write(mDampingLambda);
		inStream.Write(mFrictionLambda);
#endif
	}

	/// Restore state of this constraint part
	void						RestoreState(StateRecorder &inStream)
	{
		inStream.Read(mTotalLambda);
#if SAI_JOLT_PATCH_MOTOR_ARMATURE
		inStream.Read(mArmatureLambda);
		inStream.Read(mDampingLambda);
		inStream.Read(mFrictionLambda);
#endif
	}

private:
	Vec3						mInvI1_Axis;
	Vec3						mInvI2_Axis;
	float						mEffectiveMass = 0.0f;
	SpringPart					mSpringPart;
	float						mTotalLambda = 0.0f;
#if SAI_JOLT_PATCH_MOTOR_ARMATURE
	float						mInvEffectiveMassBody = 0.0f;
	float						mArmature = 0.0f;
	float						mArmatureLambda = 0.0f;
	float						mDampingLambda = 0.0f;
	float						mFrictionLambda = 0.0f;
	float						mInitialRelativeAngularVelocity = 0.0f;
	bool						mUseImplicitKd = false;
	float						mMotorDtK = 0.0f;
	float						mMotorDtC = 0.0f;
	float						mMotorBias = 0.0f;
	float						mMotorC = 0.0f;
	float						mMotorFrictionImpulse = 0.0f;
#endif
};

JPH_NAMESPACE_END
