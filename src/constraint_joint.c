// SPDX-FileCopyrightText: 2026 MineBox3D
// SPDX-License-Identifier: MIT

// MineBox3D: the constraint joint, one UE FConstraintInstance on Box3D's solver (MineBox3D docs/design/05-constraint-joint.md).
//
// Frame A is the parent's, frame B the child's. Frame B's x axis is the twist axis; swing 1 turns about frame A's z axis,
// swing 2 about its y axis. The relative rotation q = qA⁻¹ · qB splits as swing · twist with the twist about x, so a
// physics asset's frames and numbers go in as they are.
//
// Each sub-step solves, in order (the hard rows last, so they win):
//  - the angular drive, three rows about frame B's axes (UE's): slerp toward the target's rotation vector, or twist and
//    swing toward the target's twist and swing;
//  - the twist limit; the swing limit: both swings limited an ellipse on the swing's rotation vector, pushed back along
//    its normal at the nearest point (UE's elliptical cone), or a pyramid of the two swings; one limited and the other
//    locked that one swing; one limited and the other free a dual cone (how far frame B's x axis leans out of the plane
//    the free swing turns it in);
//  - the angular locks: all three as the weld joint; one swing with the twist free as a dual cone of nothing; otherwise the
//    locked components of q, as the revolute joint locks its two;
//  - the linear drives along frame A's axes; the linear limit (a sphere, circle or band of the limited axes); the locks.
//
// A hard limit is Box3D's other joints' kind: speculative inside, corrected by the joint's constraint softness once past,
// rigid in the relax, which also gives back a hit's speed by the limit's restitution. A soft limit is a spring and damper in
// the solve and the relax alike, pushing only once past. A drive or soft limit whose spring is off lets go of its impulse
// rather than keep applying it, unlike the upstream springs, which freeze theirs.

#include "body.h"
#include "core.h"
#include "joint.h"
#include "math_internal.h"
#include "physics_world.h"
#include "solver.h"
#include "solver_set.h"

// needed for dll export
#include "box3d/box3d.h"

#define B3_CONSTRAINT_MAX_TWIST ( 0.99f * B3_PI )
#define B3_CONSTRAINT_MAX_SWING ( 0.97f * B3_PI )

// Swung this far, frame B's x axis this close to frame A's -x, the twist and the swing about each axis are undefined: their
// rows let go (Chaos's p.Chaos.Joint.DegenerateRotationLimit, cos 176°, beyond the widest swing limit)
#define B3_CONSTRAINT_SINGULAR_DOT ( -0.998f )

// UE's smallest angular limit (FPBDJointSettings::Sanitize): a hard limit below it locks, a soft one is held at it
#define B3_CONSTRAINT_MIN_ANGLE 0.01f

// A hard linear limit below this locks: the limit's row has no direction at nothing
#define B3_CONSTRAINT_MIN_DISTANCE 1.0e-4f

// UE's slowest hits a limit bounces from (Chaos_Joint_Linear/AngularVelocityThresholdToApplyRestitution: 0.01 cm/s, rad/s)
#define B3_CONSTRAINT_LINEAR_BOUNCE_SPEED 1.0e-4f
#define B3_CONSTRAINT_ANGULAR_BOUNCE_SPEED 1.0e-2f

// UE's mass conditioning (p.Chaos.Solver.Joint.MaxInertiaRatio, MinParentMassRatio)
#define B3_CONSTRAINT_MAX_INERTIA_RATIO 5.0f
#define B3_CONSTRAINT_MIN_PARENT_MASS_RATIO 0.2f

// motion bits; the angular ones are twist, swing 2 and swing 1, the angles about x, y and z
#define B3_LOCK_X 1
#define B3_LOCK_Y 2
#define B3_LOCK_Z 4
#define B3_LOCK_ALL 7

b3ConstraintJointSettings b3DefaultConstraintJointSettings( void )
{
	b3ConstraintJointSettings s = { 0 };
	s.linearMotionX = b3_constraintLocked;
	s.linearMotionY = b3_constraintLocked;
	s.linearMotionZ = b3_constraintLocked;
	s.linearLimitResponse.spring.accelerationMode = true;
	s.twistMotion = b3_constraintFree;
	s.swing1Motion = b3_constraintFree;
	s.swing2Motion = b3_constraintFree;
	s.lowerTwistLimit = -0.25f * B3_PI;
	s.upperTwistLimit = 0.25f * B3_PI;
	s.swing1Limit = 0.25f * B3_PI;
	s.swing2Limit = 0.25f * B3_PI;
	s.swingLimitShape = b3_swingEllipse;
	s.twistLimitResponse.spring.accelerationMode = true;
	s.swingLimitResponse.spring.accelerationMode = true;
	s.linearDriveX.spring.accelerationMode = true;
	s.linearDriveY.spring.accelerationMode = true;
	s.linearDriveZ.spring.accelerationMode = true;
	s.angularDriveMode = b3_angularDriveSlerp;
	s.slerpDrive.spring.accelerationMode = true;
	s.twistDrive.spring.accelerationMode = true;
	s.swingDrive.spring.accelerationMode = true;
	s.angularOrientationTarget = b3Quat_identity;
	s.parentInverseMassScale = 1.0f;
	s.massConditioning = true;
	return s;
}

static bool b3IsValidSpring( b3ConstraintSpring spring )
{
	return b3IsValidFloat( spring.stiffness ) && spring.stiffness >= 0.0f && b3IsValidFloat( spring.damping ) &&
		   spring.damping >= 0.0f;
}

static bool b3IsValidDrive( b3ConstraintDrive drive )
{
	return b3IsValidSpring( drive.spring ) && b3IsValidFloat( drive.maxForce ) && drive.maxForce >= 0.0f;
}

static bool b3IsValidMotion( b3ConstraintMotion motion )
{
	return motion == b3_constraintFree || motion == b3_constraintLimited || motion == b3_constraintLocked;
}

static bool b3IsValidResponse( b3ConstraintLimitResponse response )
{
	return b3IsValidSpring( response.spring ) && b3IsValidFloat( response.restitution ) && response.restitution >= 0.0f;
}

// The settings as the solver keeps them: the twist range ordered and in range, the swings in range, the target a unit
// rotation
static b3ConstraintJointSettings b3ValidConstraintSettings( const b3ConstraintJointSettings* settings )
{
	b3ConstraintJointSettings s = *settings;
	B3_ASSERT( b3IsValidMotion( s.linearMotionX ) && b3IsValidMotion( s.linearMotionY ) && b3IsValidMotion( s.linearMotionZ ) );
	B3_ASSERT( b3IsValidMotion( s.twistMotion ) && b3IsValidMotion( s.swing1Motion ) && b3IsValidMotion( s.swing2Motion ) );
	B3_ASSERT( s.swingLimitShape == b3_swingEllipse || s.swingLimitShape == b3_swingPyramid );
	B3_ASSERT( s.angularDriveMode == b3_angularDriveSlerp || s.angularDriveMode == b3_angularDriveTwistSwing );
	B3_ASSERT( b3IsValidFloat( s.linearLimit ) && s.linearLimit >= 0.0f );
	B3_ASSERT( b3IsValidFloat( s.lowerTwistLimit ) && b3IsValidFloat( s.upperTwistLimit ) );
	B3_ASSERT( b3IsValidFloat( s.swing1Limit ) && s.swing1Limit >= 0.0f );
	B3_ASSERT( b3IsValidFloat( s.swing2Limit ) && s.swing2Limit >= 0.0f );
	B3_ASSERT( b3IsValidResponse( s.linearLimitResponse ) && b3IsValidResponse( s.twistLimitResponse ) &&
			   b3IsValidResponse( s.swingLimitResponse ) );
	B3_ASSERT( b3IsValidDrive( s.linearDriveX ) && b3IsValidDrive( s.linearDriveY ) && b3IsValidDrive( s.linearDriveZ ) );
	B3_ASSERT( b3IsValidDrive( s.slerpDrive ) && b3IsValidDrive( s.twistDrive ) && b3IsValidDrive( s.swingDrive ) );
	B3_ASSERT( b3IsValidVec3( s.linearPositionTarget ) && b3IsValidVec3( s.linearVelocityTarget ) );
	B3_ASSERT( b3IsValidQuat( s.angularOrientationTarget ) && b3IsValidVec3( s.angularVelocityTarget ) );
	B3_ASSERT( b3IsValidFloat( s.parentInverseMassScale ) );

	float lower = b3MinFloat( s.lowerTwistLimit, s.upperTwistLimit );
	float upper = b3MaxFloat( s.lowerTwistLimit, s.upperTwistLimit );
	s.lowerTwistLimit = b3ClampFloat( lower, -B3_CONSTRAINT_MAX_TWIST, B3_CONSTRAINT_MAX_TWIST );
	s.upperTwistLimit = b3ClampFloat( upper, -B3_CONSTRAINT_MAX_TWIST, B3_CONSTRAINT_MAX_TWIST );
	s.swing1Limit = b3MinFloat( s.swing1Limit, B3_CONSTRAINT_MAX_SWING );
	s.swing2Limit = b3MinFloat( s.swing2Limit, B3_CONSTRAINT_MAX_SWING );
	s.angularOrientationTarget = b3NormalizeQuat( s.angularOrientationTarget );
	s.parentInverseMassScale = b3ClampFloat( s.parentInverseMassScale, 0.0f, 1.0f );
	return s;
}

static void b3UpdateConstraintMotions( b3ConstraintJoint* joint )
{
	const b3ConstraintJointSettings* s = &joint->settings;

	b3ConstraintMotion linear[3] = { s->linearMotionX, s->linearMotionY, s->linearMotionZ };
	bool tinyLinear = s->linearLimitResponse.soft == false && s->linearLimit < B3_CONSTRAINT_MIN_DISTANCE;
	uint8_t locked = 0;
	uint8_t limited = 0;
	for ( int i = 0; i < 3; ++i )
	{
		if ( linear[i] == b3_constraintLocked || ( linear[i] == b3_constraintLimited && tinyLinear ) )
		{
			locked |= (uint8_t)( 1 << i );
		}
		else if ( linear[i] == b3_constraintLimited )
		{
			limited |= (uint8_t)( 1 << i );
		}
	}
	joint->linearLocked = locked;
	joint->linearLimited = limited;

	bool tinyTwist = s->twistLimitResponse.soft == false && b3AbsFloat( s->lowerTwistLimit ) < B3_CONSTRAINT_MIN_ANGLE &&
					 b3AbsFloat( s->upperTwistLimit ) < B3_CONSTRAINT_MIN_ANGLE;
	bool tinySwing1 = s->swingLimitResponse.soft == false && s->swing1Limit < B3_CONSTRAINT_MIN_ANGLE;
	bool tinySwing2 = s->swingLimitResponse.soft == false && s->swing2Limit < B3_CONSTRAINT_MIN_ANGLE;

	uint8_t angularLocked = 0;
	if ( s->twistMotion == b3_constraintLocked || ( s->twistMotion == b3_constraintLimited && tinyTwist ) )
	{
		angularLocked |= B3_LOCK_X;
	}
	if ( s->swing2Motion == b3_constraintLocked || ( s->swing2Motion == b3_constraintLimited && tinySwing2 ) )
	{
		angularLocked |= B3_LOCK_Y;
	}
	if ( s->swing1Motion == b3_constraintLocked || ( s->swing1Motion == b3_constraintLimited && tinySwing1 ) )
	{
		angularLocked |= B3_LOCK_Z;
	}
	joint->angularLocked = angularLocked;
	joint->twistLimited = s->twistMotion == b3_constraintLimited && ( angularLocked & B3_LOCK_X ) == 0;
	joint->swing2Limited = s->swing2Motion == b3_constraintLimited && ( angularLocked & B3_LOCK_Y ) == 0;
	joint->swing1Limited = s->swing1Motion == b3_constraintLimited && ( angularLocked & B3_LOCK_Z ) == 0;
}

void b3InitConstraintJoint( b3JointSim* base, const b3ConstraintJointSettings* settings )
{
	b3ConstraintJoint* joint = &base->constraintJoint;
	*joint = ( b3ConstraintJoint ){ 0 };
	joint->settings = b3ValidConstraintSettings( settings );
	joint->linearQuat = b3Quat_identity;
	joint->driveQuat = b3Quat_identity;
	joint->coneAxis = b3Vec3_axisY;
	joint->swing1Axis = b3Vec3_axisZ;
	joint->swing2Axis = b3Vec3_axisY;
	joint->linearLimitAxis = b3Vec3_axisX;
	b3UpdateConstraintMotions( joint );
}

// b3MakeSoft from a spring constant and a damper rather than a frequency and a damping ratio, so a pure damper (k = 0) is
// one. Acceleration mode takes them per unit of mass; otherwise they are a physical spring's, divided by the row's mass.
static b3Softness b3MakeSpringSoftness( float stiffness, float damping, bool accelerationMode, float invEffectiveMass, float h )
{
	if ( accelerationMode == false )
	{
		stiffness *= invEffectiveMass;
		damping *= invEffectiveMass;
	}

	float d = damping + h * stiffness;
	if ( d <= 0.0f )
	{
		return ( b3Softness ){ 0.0f, 0.0f, 0.0f };
	}

	float hd = h * d;
	return ( b3Softness ){
		.biasRate = stiffness / d,
		.massScale = hd / ( 1.0f + hd ),
		.impulseScale = 1.0f / ( 1.0f + hd ),
	};
}

typedef struct b3ConstraintAngles
{
	float twist;  // about x
	float swing;  // the whole swing: the angle between the two x axes
	float swing1; // the swing's rotation vector about z
	float swing2; // and about y
} b3ConstraintAngles;

// q = swing · twist with the twist about x: twist = 2 atan2(x, w); the swing is (0, sy, sz, n) with n = √(x² + w²),
// sy = (w y - x z) / n and sz = (w z + x y) / n
static b3ConstraintAngles b3GetConstraintAngles( b3Quat q )
{
	if ( q.s < 0.0f )
	{
		q = b3NegateQuat( q );
	}

	float x = q.v.x, y = q.v.y, z = q.v.z, w = q.s;
	b3ConstraintAngles a;
	float n = sqrtf( x * x + w * w );
	if ( n < 1.0e-6f )
	{
		// a half turn of swing, which leaves no twist to speak of
		float length = sqrtf( y * y + z * z );
		a.twist = 0.0f;
		a.swing = B3_PI;
		a.swing1 = length > 0.0f ? B3_PI * z / length : B3_PI;
		a.swing2 = length > 0.0f ? B3_PI * y / length : 0.0f;
		return a;
	}

	a.twist = 2.0f * b3Atan2( x, w );
	float sy = ( w * y - x * z ) / n;
	float sz = ( w * z + x * y ) / n;
	float sl = sqrtf( sy * sy + sz * sz );
	a.swing = 2.0f * b3Atan2( sl, n );
	float k = sl > 1.0e-9f ? a.swing / sl : 2.0f;
	a.swing1 = k * sz;
	a.swing2 = k * sy;
	return a;
}

static b3Vec3 b3GetRotationVector( b3Quat q )
{
	if ( q.s < 0.0f )
	{
		q = b3NegateQuat( q );
	}

	float length = b3Length( q.v );
	if ( length < 1.0e-6f )
	{
		return b3MulSV( 2.0f, q.v );
	}

	return b3MulSV( 2.0f * b3Atan2( length, q.s ) / length, q.v );
}

static b3Vec3 b3AxisOf( int index )
{
	return index == 0 ? b3Vec3_axisX : index == 1 ? b3Vec3_axisY : b3Vec3_axisZ;
}

static float b3QuatComponent( b3Quat q, int index )
{
	return index == 0 ? q.v.x : index == 1 ? q.v.y : q.v.z;
}

// The row that holds component e of q at zero (the revolute joint's collinearity rows): d(q·e)/dt = J · (wB - wA)
static b3Vec3 b3QuatComponentJacobian( b3Quat quatA, b3Quat relQ, b3Vec3 e )
{
	return b3MulSV( 0.5f, b3RotateVector( quatA, b3Add( b3MulSV( relQ.s, e ), b3Cross( relQ.v, e ) ) ) );
}

// The dual cone's angle (Chaos): how far frame B's x axis leans out of frame A's xz plane toward y (swing 1, toward = y)
// or out of its xy plane toward -z (swing 2, toward = z), and the direction that angle grows along
static float b3GetDualConeAngle( b3Vec3 xB, b3Vec3 toward, bool swing1, b3Vec3* axis )
{
	float s = b3ClampFloat( b3Dot( xB, toward ), -1.0f, 1.0f );
	b3Vec3 cross = swing1 ? b3Cross( xB, toward ) : b3Cross( toward, xB );
	float length = b3Length( cross );
	*axis = length > 1.0e-6f ? b3MulSV( 1.0f / length, cross ) : b3Vec3_zero;
	float angle = b3Atan2( s, length );
	return swing1 ? angle : -angle;
}

// Eberly, "Distance from a Point to an Ellipse, an Ellipsoid, or a Hyperellipsoid": the root of
// G(t) = (r0 z0 / (t + r0 - 1))² + (z1 / t)² - 1 in his bracket, t = s + 1 of his s so that nothing cancels near the pole
// t = 0, where the bracket starts (t = z1). G falls and is convex there, so Newton from the left end, where G ≥ 0, climbs to
// the root without passing it — near the pole by half again a step, then quadratically: a handful of steps where his
// bisection takes dozens. A z1 of float noise is the caller's to send to the major axis.
static float b3EllipseRoot( float r0, float z0, float z1, float g )
{
	float n0 = r0 * z0;
	float t1 = g < 0.0f ? 1.0f : sqrtf( n0 * n0 + z1 * z1 );
	float t = z1;
	for ( int i = 0; i < 64; ++i )
	{
		float a = n0 / ( t + r0 - 1.0f );
		float b = z1 / t;
		float value = a * a + b * b - 1.0f;
		if ( value <= 0.0f )
		{
			break;
		}

		float step = value / ( 2.0f * ( a * a / ( t + r0 - 1.0f ) + b * b / t ) );
		t = b3MinFloat( t + step, t1 );
		if ( step <= 1.0e-6f * t )
		{
			break;
		}
	}
	return t;
}

// The nearest point (x0, x1) on the ellipse of semi-axes e0 ≥ e1 to (y0, y1), both in the first quadrant (Eberly). A point
// off the major axis by float noise is on it: the root's bracket would start at its pole.
static void b3NearestOnEllipse( float e0, float e1, float y0, float y1, float* x0, float* x1 )
{
	if ( y1 > 1.0e-6f * e1 )
	{
		if ( y0 > 0.0f )
		{
			float z0 = y0 / e0;
			float z1 = y1 / e1;
			float g = z0 * z0 + z1 * z1 - 1.0f;
			if ( g != 0.0f )
			{
				float r0 = ( e0 / e1 ) * ( e0 / e1 );
				float t = b3EllipseRoot( r0, z0, z1, g );
				*x0 = r0 * y0 / ( t + r0 - 1.0f );
				*x1 = y1 / t;
				return;
			}

			*x0 = y0;
			*x1 = y1;
			return;
		}

		*x0 = 0.0f;
		*x1 = e1;
		return;
	}

	float numer0 = e0 * y0;
	float denom0 = e0 * e0 - e1 * e1;
	if ( numer0 < denom0 )
	{
		float xde0 = numer0 / denom0;
		*x0 = e0 * xde0;
		*x1 = e1 * sqrtf( b3MaxFloat( 0.0f, 1.0f - xde0 * xde0 ) );
		return;
	}

	*x0 = e0;
	*x1 = 0.0f;
}

// How far the point (p0, p1) is inside the ellipse of semi-axes a and b (negative outside), and the ellipse's outward
// normal at the nearest point on it
static float b3GetEllipseDistance( float p0, float p1, float a, float b, float* n0, float* n1 )
{
	bool swap = a < b;
	float e0 = swap ? b : a;
	float e1 = swap ? a : b;
	float y0 = b3AbsFloat( swap ? p1 : p0 );
	float y1 = b3AbsFloat( swap ? p0 : p1 );

	float x0, x1;
	b3NearestOnEllipse( e0, e1, y0, y1, &x0, &x1 );

	float m0 = x0 / ( e0 * e0 );
	float m1 = x1 / ( e1 * e1 );
	float length = sqrtf( m0 * m0 + m1 * m1 );
	m0 = length > 0.0f ? m0 / length : 1.0f;
	m1 = length > 0.0f ? m1 / length : 0.0f;

	float d0 = x0 - y0;
	float d1 = x1 - y1;
	float distance = sqrtf( d0 * d0 + d1 * d1 );
	bool inside = ( y0 / e0 ) * ( y0 / e0 ) + ( y1 / e1 ) * ( y1 / e1 ) < 1.0f;

	float s0 = ( swap ? p1 : p0 ) < 0.0f ? -1.0f : 1.0f;
	float s1 = ( swap ? p0 : p1 ) < 0.0f ? -1.0f : 1.0f;
	*n0 = swap ? s1 * m1 : s0 * m0;
	*n1 = swap ? s0 * m0 : s1 * m1;
	return inside ? distance : -distance;
}

// How fast the swing's rotation vector changes with B's angular velocity relative to A, all in frame A: swing 1 at
// rate1 · w, swing 2 at rate2 · w. The swing takes frame A's x to frame B's, b = (cos φ, sin φ uz, -sin φ uy), so
// s1 = f by and s2 = -f bz with f = φ / sin φ, and b changes at w × b. Near no swing the rates are z and y.
static void b3GetSwingRates( b3Vec3 b, b3Vec3* rate1, b3Vec3* rate2 )
{
	float r = sqrtf( b.y * b.y + b.z * b.z );
	float phi = b3Atan2( r, b.x );
	float f = 1.0f;
	float g = 1.0f / 3.0f; // f'(φ) / sin φ
	if ( r > 1.0e-4f )
	{
		f = phi / r;
		g = ( r - phi * b.x ) / ( r * r * r );
	}

	// d(bx)/dt = w · (0, bz, -by), and φ' = -bx' / sin φ
	b3Vec3 tilt = { 0.0f, b.z, -b.y };
	*rate1 = b3MulSub( ( b3Vec3 ){ -f * b.z, 0.0f, f * b.x }, g * b.y, tilt );
	*rate2 = b3MulAdd( ( b3Vec3 ){ -f * b.y, f * b.x, 0.0f }, g * b.z, tilt );
}

// The swing rows. The swing's rotation vector is swing 1 about frame A's z and swing 2 about its y.
typedef struct b3SwingRows
{
	b3Vec3 coneAxis; // both limited as an ellipse: c within it grows at -coneAxis · w
	float cone;
	bool coneOut; // the ellipse's row has nothing to do: out of reach, and it holds no impulse to give up
	b3Vec3 swing1Axis; // otherwise each swing's angle grows at axis · w
	float swing1;
	b3Vec3 swing2Axis;
	float swing2;
} b3SwingRows;

// w is B's angular velocity relative to A, reach how long it may carry the swing before the rows are asked again (0: only
// how far past counts): an ellipse it cannot reach by then, whose row holds no impulse, is left out — a lower bound of its
// distance and no axis, the nearest point spared. Its row would push with nothing either way; with an impulse to give up it
// is asked in full, the last axis being any frame's.
static b3SwingRows b3GetSwingRows( const b3ConstraintJoint* joint, b3Quat quatA, b3Vec3 xB, b3ConstraintAngles angles, b3Vec3 w,
								   float reach )
{
	const b3ConstraintJointSettings* s = &joint->settings;
	b3SwingRows rows = { 0 };
	b3Vec3 rate1, rate2;
	b3GetSwingRates( b3InvRotateVector( quatA, xB ), &rate1, &rate2 );
	rate1 = b3RotateVector( quatA, rate1 );
	rate2 = b3RotateVector( quatA, rate2 );

	if ( joint->swing1Limited && joint->swing2Limited && s->swingLimitShape == b3_swingEllipse )
	{
		float limit1 = b3MaxFloat( s->swing1Limit, B3_CONSTRAINT_MIN_ANGLE );
		float limit2 = b3MaxFloat( s->swing2Limit, B3_CONSTRAINT_MIN_ANGLE );
		if ( b3AbsFloat( limit1 - limit2 ) < 1.0e-3f )
		{
			// a circle: the swing's own axis, exactly
			b3Vec3 cross = b3Cross( b3RotateVector( quatA, b3Vec3_axisX ), xB );
			float sinSwing = b3Length( cross );
			rows.coneAxis = sinSwing > 1.0e-6f ? b3MulSV( 1.0f / sinSwing, cross ) : b3Vec3_zero;
			rows.cone = b3MinFloat( limit1, B3_CONSTRAINT_MAX_SWING ) - angles.swing;
		}
		else
		{
			// the ellipse is a norm's unit ball, so a point at r of it is at least (1 - r) times the smaller semi-axis inside,
			// and the swing's point moves no faster than |(rate1 · w, rate2 · w)|
			float q1 = angles.swing1 / limit1;
			float q2 = angles.swing2 / limit2;
			float r = sqrtf( q1 * q1 + q2 * q2 );
			if ( r < 1.0f && ( reach == 0.0f || joint->coneImpulse == 0.0f ) )
			{
				float gap = ( 1.0f - r ) * b3MinFloat( limit1, limit2 );
				float speed1 = b3Dot( rate1, w );
				float speed2 = b3Dot( rate2, w );
				if ( reach * sqrtf( speed1 * speed1 + speed2 * speed2 ) < gap )
				{
					rows.cone = gap;
					rows.coneOut = true;
					return rows;
				}
			}

			// UE's elliptical cone: along the ellipse's normal at the nearest point
			float n1, n2;
			rows.cone = b3GetEllipseDistance( angles.swing1, angles.swing2, limit1, limit2, &n1, &n2 );
			rows.coneAxis = b3MulAdd( b3MulSV( n1, rate1 ), n2, rate2 );
		}
		return rows;
	}

	bool swing1Free = ( joint->angularLocked & B3_LOCK_Z ) == 0 && joint->swing1Limited == false;
	bool swing2Free = ( joint->angularLocked & B3_LOCK_Y ) == 0 && joint->swing2Limited == false;
	if ( joint->swing1Limited )
	{
		if ( swing2Free )
		{
			rows.swing1 = b3GetDualConeAngle( xB, b3RotateVector( quatA, b3Vec3_axisY ), true, &rows.swing1Axis );
		}
		else
		{
			rows.swing1 = angles.swing1;
			rows.swing1Axis = rate1;
		}
	}
	if ( joint->swing2Limited )
	{
		if ( swing1Free )
		{
			rows.swing2 = b3GetDualConeAngle( xB, b3RotateVector( quatA, b3Vec3_axisZ ), false, &rows.swing2Axis );
		}
		else
		{
			rows.swing2 = angles.swing2;
			rows.swing2Axis = rate2;
		}
	}
	return rows;
}

static float b3InverseMassAlong( b3Matrix3 invInertiaSum, b3Vec3 axis )
{
	return b3Dot( axis, b3MulMV( invInertiaSum, axis ) );
}

static float b3LinearInverseMass( float mA, float mB, b3Matrix3 iA, b3Matrix3 iB, b3Vec3 rA, b3Vec3 rB, b3Vec3 u, b3Vec3 v )
{
	b3Vec3 au = b3Cross( rA, u );
	b3Vec3 av = b3Cross( rA, v );
	b3Vec3 bu = b3Cross( rB, u );
	b3Vec3 bv = b3Cross( rB, v );
	return ( mA + mB ) * b3Dot( u, v ) + b3Dot( au, b3MulMV( iA, av ) ) + b3Dot( bu, b3MulMV( iB, bv ) );
}

// The smallest and largest eigenvalues of a symmetric matrix, in closed form
static void b3GetSymmetricEigenRange( b3Matrix3 m, float* lo, float* hi )
{
	float a00 = m.cx.x, a11 = m.cy.y, a22 = m.cz.z;
	float a01 = m.cy.x, a02 = m.cz.x, a12 = m.cz.y;
	float off = a01 * a01 + a02 * a02 + a12 * a12;
	if ( off == 0.0f )
	{
		*lo = b3MinFloat( a00, b3MinFloat( a11, a22 ) );
		*hi = b3MaxFloat( a00, b3MaxFloat( a11, a22 ) );
		return;
	}

	float q = ( a00 + a11 + a22 ) / 3.0f;
	float d0 = a00 - q, d1 = a11 - q, d2 = a22 - q;
	float p = sqrtf( ( d0 * d0 + d1 * d1 + d2 * d2 + 2.0f * off ) / 6.0f );
	float k = 1.0f / p;
	float b00 = k * d0, b11 = k * d1, b22 = k * d2, b01 = k * a01, b02 = k * a02, b12 = k * a12;
	float det = b00 * ( b11 * b22 - b12 * b12 ) - b01 * ( b01 * b22 - b12 * b02 ) + b02 * ( b01 * b12 - b11 * b02 );
	float r = b3ClampFloat( 0.5f * det, -1.0f, 1.0f );
	float phi = b3Atan2( sqrtf( 1.0f - r * r ), r ) / 3.0f;
	*hi = q + 2.0f * p * b3Cos( phi );
	*lo = q + 2.0f * p * b3Cos( phi + ( 2.0f / 3.0f ) * B3_PI );
}

// UE's ConditionInertia on a whole tensor: the principal values mapped from [lo, hi] onto [hi / 5, hi] by one map a·I + b,
// which keeps the principal axes
static b3Matrix3 b3ConditionInertia( b3Matrix3 inertia, float lo, float hi )
{
	if ( lo > 0.0f && hi > B3_CONSTRAINT_MAX_INERTIA_RATIO * lo )
	{
		float floor = hi / B3_CONSTRAINT_MAX_INERTIA_RATIO;
		float a = ( hi - floor ) / ( hi - lo );
		float b = floor - a * lo;
		inertia = b3MulSM( a, inertia );
		inertia.cx.x += b;
		inertia.cy.y += b;
		inertia.cz.z += b;
	}

	return inertia;
}

// UE's FPBDJointUtilities::ConditionInverseMassAndInertia, on this joint's own copies of the masses
static void b3ConditionConstraintMasses( float* invMassA, b3Matrix3* invIA, float* invMassB, b3Matrix3* invIB )
{
	bool turnsA = *invMassA > 0.0f && b3Det( *invIA ) > 1000.0f * FLT_MIN;
	bool turnsB = *invMassB > 0.0f && b3Det( *invIB ) > 1000.0f * FLT_MIN;
	b3Matrix3 inertiaA = b3Mat3_zero;
	b3Matrix3 inertiaB = b3Mat3_zero;
	float largestA = 0.0f;
	float largestB = 0.0f;
	float smallest;

	if ( turnsA )
	{
		inertiaA = b3InvertMatrix( *invIA );
		b3GetSymmetricEigenRange( inertiaA, &smallest, &largestA );
		inertiaA = b3ConditionInertia( inertiaA, smallest, largestA );
	}

	if ( turnsB )
	{
		inertiaB = b3InvertMatrix( *invIB );
		b3GetSymmetricEigenRange( inertiaB, &smallest, &largestB );
		inertiaB = b3ConditionInertia( inertiaB, smallest, largestB );
	}

	if ( *invMassA > 0.0f && *invMassB > 0.0f )
	{
		if ( *invMassB < B3_CONSTRAINT_MIN_PARENT_MASS_RATIO * *invMassA )
		{
			*invMassA = *invMassB / B3_CONSTRAINT_MIN_PARENT_MASS_RATIO;
		}

		if ( turnsA && turnsB && largestA < B3_CONSTRAINT_MIN_PARENT_MASS_RATIO * largestB )
		{
			inertiaA = b3MulSM( B3_CONSTRAINT_MIN_PARENT_MASS_RATIO * largestB / largestA, inertiaA );
		}
	}

	if ( turnsA )
	{
		*invIA = b3InvertMatrix( inertiaA );
	}

	if ( turnsB )
	{
		*invIB = b3InvertMatrix( inertiaB );
	}
}

static bool b3SameSpring( b3ConstraintSpring a, b3ConstraintSpring b )
{
	return a.accelerationMode == b.accelerationMode && ( a.stiffness > 0.0f ) == ( b.stiffness > 0.0f ) &&
		   ( a.damping > 0.0f ) == ( b.damping > 0.0f );
}

static bool b3SameDriveRows( b3ConstraintDrive a, b3ConstraintDrive b )
{
	return a.positionDrive == b.positionDrive && a.velocityDrive == b.velocityDrive && b3SameSpring( a.spring, b.spring );
}

void b3ConstraintJoint_SetSettings( b3JointId jointId, const b3ConstraintJointSettings* settings )
{
	B3_ASSERT( settings != NULL );
	b3JointSim* base = b3GetJointSimCheckType( jointId, b3_constraintJoint );
	b3ConstraintJoint* joint = &base->constraintJoint;

	b3ConstraintJoint before = *joint;
	joint->settings = b3ValidConstraintSettings( settings );
	b3UpdateConstraintMotions( joint );
	const b3ConstraintJointSettings* s = &joint->settings;
	const b3ConstraintJointSettings* was = &before.settings;

	// A row that changed what it holds starts from nothing; the rest keep their impulses, so a profile that only retunes
	// does not jolt the bodies
	bool anglesChanged = joint->angularLocked != before.angularLocked;
	if ( joint->linearLocked != before.linearLocked )
	{
		joint->linearLockImpulse = b3Vec3_zero;
	}
	if ( joint->linearLimited != before.linearLimited || s->linearLimitResponse.soft != was->linearLimitResponse.soft )
	{
		joint->linearLimitImpulse = 0.0f;
	}
	if ( anglesChanged )
	{
		joint->angularLockImpulse = b3Vec3_zero;
	}
	if ( joint->twistLimited != before.twistLimited || s->twistLimitResponse.soft != was->twistLimitResponse.soft )
	{
		joint->lowerTwistImpulse = 0.0f;
		joint->upperTwistImpulse = 0.0f;
	}
	if ( anglesChanged || joint->swing1Limited != before.swing1Limited || joint->swing2Limited != before.swing2Limited ||
		 s->swingLimitShape != was->swingLimitShape || s->swingLimitResponse.soft != was->swingLimitResponse.soft )
	{
		joint->coneImpulse = 0.0f;
		joint->lowerSwing1Impulse = 0.0f;
		joint->upperSwing1Impulse = 0.0f;
		joint->lowerSwing2Impulse = 0.0f;
		joint->upperSwing2Impulse = 0.0f;
	}

	b3ConstraintDrive drives[3] = { s->linearDriveX, s->linearDriveY, s->linearDriveZ };
	b3ConstraintDrive wasDrives[3] = { was->linearDriveX, was->linearDriveY, was->linearDriveZ };
	float driveImpulses[3] = { joint->linearDriveImpulse.x, joint->linearDriveImpulse.y, joint->linearDriveImpulse.z };
	for ( int i = 0; i < 3; ++i )
	{
		bool lockChanged = ( ( joint->linearLocked ^ before.linearLocked ) & ( 1 << i ) ) != 0;
		if ( lockChanged || b3SameDriveRows( drives[i], wasDrives[i] ) == false )
		{
			driveImpulses[i] = 0.0f;
		}
	}
	joint->linearDriveImpulse = ( b3Vec3 ){ driveImpulses[0], driveImpulses[1], driveImpulses[2] };

	if ( anglesChanged || s->angularDriveMode != was->angularDriveMode || b3SameDriveRows( s->slerpDrive, was->slerpDrive ) == false ||
		 b3SameDriveRows( s->twistDrive, was->twistDrive ) == false || b3SameDriveRows( s->swingDrive, was->swingDrive ) == false )
	{
		joint->angularDriveImpulse = b3Vec3_zero;
	}
}

b3ConstraintJointSettings b3ConstraintJoint_GetSettings( b3JointId jointId )
{
	b3JointSim* base = b3GetJointSimCheckType( jointId, b3_constraintJoint );
	return base->constraintJoint.settings;
}

void b3ConstraintJoint_SetLinearDriveTarget( b3JointId jointId, b3Vec3 position, b3Vec3 velocity )
{
	B3_ASSERT( b3IsValidVec3( position ) && b3IsValidVec3( velocity ) );
	b3JointSim* base = b3GetJointSimCheckType( jointId, b3_constraintJoint );
	base->constraintJoint.settings.linearPositionTarget = position;
	base->constraintJoint.settings.linearVelocityTarget = velocity;
}

void b3ConstraintJoint_SetAngularDriveTarget( b3JointId jointId, b3Quat orientation, b3Vec3 angularVelocity )
{
	B3_ASSERT( b3IsValidQuat( orientation ) && b3IsValidVec3( angularVelocity ) );
	b3JointSim* base = b3GetJointSimCheckType( jointId, b3_constraintJoint );
	base->constraintJoint.settings.angularOrientationTarget = b3NormalizeQuat( orientation );
	base->constraintJoint.settings.angularVelocityTarget = angularVelocity;
}

// The two joint frames as they are now: frame A's rotation, B relative to A (the near one of B's two signs), and B's
// anchor from A's
static b3Quat b3GetConstraintFrames( b3World* world, b3JointSim* base, b3Quat* quatA, b3Vec3* separation )
{
	b3WorldTransform xfA = b3GetBodyTransform( world, base->bodyIdA );
	b3WorldTransform xfB = b3GetBodyTransform( world, base->bodyIdB );
	b3Quat qA = b3MulQuat( xfA.q, base->localFrameA.q );
	b3Quat qB = b3MulQuat( xfB.q, base->localFrameB.q );
	if ( b3DotQuat( qA, qB ) < 0.0f )
	{
		qB = b3NegateQuat( qB );
	}

	*quatA = qA;
	if ( separation != NULL )
	{
		b3Pos pA = b3TransformWorldPoint( xfA, base->localFrameA.p );
		b3Pos pB = b3TransformWorldPoint( xfB, base->localFrameB.p );
		*separation = b3SubPos( pB, pA );
	}

	return b3InvMulQuat( qA, qB );
}

// Twist, swing 1 and swing 2 as the limits measure them: swing-twist, except a swing limited with the other swing free,
// which is its dual cone angle
static b3Vec3 b3MeasureConstraintAngles( const b3ConstraintJoint* joint, b3Quat quatA, b3Quat relQ )
{
	b3ConstraintAngles angles = b3GetConstraintAngles( relQ );
	b3Vec3 result = { angles.twist, angles.swing1, angles.swing2 };
	b3Vec3 xB = b3RotateVector( b3MulQuat( quatA, relQ ), b3Vec3_axisX );
	b3Vec3 unused;
	bool swing1Free = ( joint->angularLocked & B3_LOCK_Z ) == 0 && joint->swing1Limited == false;
	bool swing2Free = ( joint->angularLocked & B3_LOCK_Y ) == 0 && joint->swing2Limited == false;
	if ( joint->swing1Limited && swing2Free )
	{
		result.y = b3GetDualConeAngle( xB, b3RotateVector( quatA, b3Vec3_axisY ), true, &unused );
	}
	if ( joint->swing2Limited && swing1Free )
	{
		result.z = b3GetDualConeAngle( xB, b3RotateVector( quatA, b3Vec3_axisZ ), false, &unused );
	}
	return result;
}

b3Vec3 b3ConstraintJoint_GetAngles( b3JointId jointId )
{
	b3World* world = b3GetWorld( jointId.world0 );
	b3JointSim* base = b3GetJointSimCheckType( jointId, b3_constraintJoint );
	b3Quat quatA;
	b3Quat relQ = b3GetConstraintFrames( world, base, &quatA, NULL );
	return b3MeasureConstraintAngles( &base->constraintJoint, quatA, relQ );
}

b3Vec3 b3ConstraintJoint_GetLinearOffset( b3JointId jointId )
{
	b3World* world = b3GetWorld( jointId.world0 );
	b3JointSim* base = b3GetJointSimCheckType( jointId, b3_constraintJoint );
	b3Quat quatA;
	b3Vec3 separation;
	b3GetConstraintFrames( world, base, &quatA, &separation );
	return b3InvRotateVector( quatA, separation );
}

// The linear impulse as world vectors, along the directions it was last applied, in two: the drives', which push at A's
// anchor, and the limit's and locks', which push at B's on both bodies (UE's lever arms) — but for all three axes
// locked, a point, which each body takes at its own anchor
static void b3GetConstraintLinearImpulses( const b3ConstraintJoint* joint, b3Vec3* drive, b3Vec3* held )
{
	b3Vec3 xA = b3RotateVector( joint->linearQuat, b3Vec3_axisX );
	b3Vec3 yA = b3RotateVector( joint->linearQuat, b3Vec3_axisY );
	b3Vec3 zA = b3RotateVector( joint->linearQuat, b3Vec3_axisZ );
	b3Vec3 d = joint->linearDriveImpulse;
	b3Vec3 lock = joint->linearLockImpulse;
	*drive = b3Blend3( d.x, xA, d.y, yA, d.z, zA );
	b3Vec3 locked = joint->linearLocked == B3_LOCK_ALL ? lock : b3Blend3( lock.x, xA, lock.y, yA, lock.z, zA );
	*held = b3MulSub( locked, joint->linearLimitImpulse, joint->linearLimitAxis );
}

// All the impulses as world vectors, along the directions they were last applied
static void b3GetConstraintImpulses( const b3ConstraintJoint* joint, b3Vec3* linear, b3Vec3* angular )
{
	b3Vec3 pull, held;
	b3GetConstraintLinearImpulses( joint, &pull, &held );
	*linear = b3Add( pull, held );

	b3Vec3 a;
	if ( joint->angularLocked == B3_LOCK_ALL )
	{
		a = joint->angularLockImpulse;
	}
	else
	{
		b3Vec3 lock = joint->angularLockImpulse;
		a = b3Blend3( lock.x, joint->lockAxes[0], lock.y, joint->lockAxes[1], lock.z, joint->lockAxes[2] );
	}
	a = b3MulAdd( a, joint->lowerTwistImpulse - joint->upperTwistImpulse, joint->twistAxis );
	a = b3MulSub( a, joint->coneImpulse, joint->coneAxis );
	a = b3MulAdd( a, joint->lowerSwing1Impulse - joint->upperSwing1Impulse, joint->swing1Axis );
	a = b3MulAdd( a, joint->lowerSwing2Impulse - joint->upperSwing2Impulse, joint->swing2Axis );
	b3Vec3 drive = joint->angularDriveImpulse;
	b3Vec3 xB = b3RotateVector( joint->driveQuat, b3Vec3_axisX );
	b3Vec3 yB = b3RotateVector( joint->driveQuat, b3Vec3_axisY );
	b3Vec3 zB = b3RotateVector( joint->driveQuat, b3Vec3_axisZ );
	*angular = b3Add( a, b3Blend3( drive.x, xB, drive.y, yB, drive.z, zB ) );
}

b3Vec3 b3GetConstraintJointForce( b3World* world, b3JointSim* base )
{
	b3Vec3 linear, angular;
	b3GetConstraintImpulses( &base->constraintJoint, &linear, &angular );
	return b3MulSV( world->inv_h, linear );
}

b3Vec3 b3GetConstraintJointTorque( b3World* world, b3JointSim* base )
{
	b3Vec3 linear, angular;
	b3GetConstraintImpulses( &base->constraintJoint, &linear, &angular );
	return b3MulSV( world->inv_h, angular );
}

void b3GetConstraintJointReaction( b3JointSim* base, float* linearImpulse, float* angularImpulse )
{
	b3Vec3 linear, angular;
	b3GetConstraintImpulses( &base->constraintJoint, &linear, &angular );
	*linearImpulse = b3Length( linear );
	*angularImpulse = b3Length( angular );
}

float b3GetConstraintJointLinearSeparation( b3World* world, b3JointSim* base )
{
	const b3ConstraintJoint* joint = &base->constraintJoint;
	b3Quat quatA;
	b3Vec3 separation;
	b3GetConstraintFrames( world, base, &quatA, &separation );
	b3Vec3 local = b3InvRotateVector( quatA, separation );
	float values[3] = { local.x, local.y, local.z };

	float locked = 0.0f;
	float limited = 0.0f;
	for ( int i = 0; i < 3; ++i )
	{
		if ( joint->linearLocked & ( 1 << i ) )
		{
			locked += values[i] * values[i];
		}
		else if ( joint->linearLimited & ( 1 << i ) )
		{
			limited += values[i] * values[i];
		}
	}

	float past = b3MaxFloat( 0.0f, sqrtf( limited ) - joint->settings.linearLimit );
	return sqrtf( locked + past * past );
}

float b3GetConstraintJointAngularSeparation( b3World* world, b3JointSim* base )
{
	const b3ConstraintJoint* joint = &base->constraintJoint;
	const b3ConstraintJointSettings* s = &joint->settings;
	b3Quat quatA;
	b3Quat relQ = b3GetConstraintFrames( world, base, &quatA, NULL );
	b3ConstraintAngles angles = b3GetConstraintAngles( relQ );
	b3Vec3 xB = b3RotateVector( b3MulQuat( quatA, relQ ), b3Vec3_axisX );

	uint8_t locked = joint->angularLocked;
	if ( locked == B3_LOCK_ALL )
	{
		return b3GetQuatAngle( relQ );
	}

	float sum = 0.0f;
	if ( locked == ( B3_LOCK_Y | B3_LOCK_Z ) )
	{
		sum += angles.swing;
	}
	else if ( locked == B3_LOCK_Y || locked == B3_LOCK_Z )
	{
		b3Vec3 toward = b3RotateVector( quatA, locked == B3_LOCK_Z ? b3Vec3_axisY : b3Vec3_axisZ );
		b3Vec3 unused;
		sum += b3AbsFloat( b3GetDualConeAngle( xB, toward, locked == B3_LOCK_Z, &unused ) );
	}
	else
	{
		sum += ( locked & B3_LOCK_X ) ? b3AbsFloat( angles.twist ) : 0.0f;
		sum += ( locked & B3_LOCK_Y ) ? b3AbsFloat( angles.swing2 ) : 0.0f;
		sum += ( locked & B3_LOCK_Z ) ? b3AbsFloat( angles.swing1 ) : 0.0f;
	}

	if ( joint->twistLimited )
	{
		sum += b3MaxFloat( 0.0f, s->lowerTwistLimit - angles.twist );
		sum += b3MaxFloat( 0.0f, angles.twist - s->upperTwistLimit );
	}

	// only how far past counts, so no reach
	b3SwingRows swing = b3GetSwingRows( joint, quatA, xB, angles, b3Vec3_zero, 0.0f );
	if ( joint->swing1Limited && joint->swing2Limited && s->swingLimitShape == b3_swingEllipse )
	{
		sum += b3MaxFloat( 0.0f, -swing.cone );
	}
	else
	{
		sum += joint->swing1Limited ? b3MaxFloat( 0.0f, b3AbsFloat( swing.swing1 ) - s->swing1Limit ) : 0.0f;
		sum += joint->swing2Limited ? b3MaxFloat( 0.0f, b3AbsFloat( swing.swing2 ) - s->swing2Limit ) : 0.0f;
	}

	return sum;
}

void b3PrepareConstraintJoint( b3JointSim* base, b3StepContext* context )
{
	B3_ASSERT( base->type == b3_constraintJoint );

	b3World* world = context->world;

	b3Body* bodyA = b3Array_Get( world->bodies, base->bodyIdA );
	b3Body* bodyB = b3Array_Get( world->bodies, base->bodyIdB );

	B3_ASSERT( bodyA->setIndex == b3_awakeSet || bodyB->setIndex == b3_awakeSet );
	b3SolverSet* setA = b3Array_Get( world->solverSets, bodyA->setIndex );
	b3SolverSet* setB = b3Array_Get( world->solverSets, bodyB->setIndex );

	int localIndexA = bodyA->localIndex;
	int localIndexB = bodyB->localIndex;

	b3BodySim* bodySimA = b3Array_Get( setA->bodySims, localIndexA );
	b3BodySim* bodySimB = b3Array_Get( setB->bodySims, localIndexB );

	b3ConstraintJoint* joint = &base->constraintJoint;
	const b3ConstraintJointSettings* s = &joint->settings;

	float invMassA = bodySimA->invMass;
	float invMassB = bodySimB->invMass;
	b3Matrix3 invIA = bodySimA->invInertiaWorld;
	b3Matrix3 invIB = bodySimB->invInertiaWorld;
	if ( s->massConditioning )
	{
		b3ConditionConstraintMasses( &invMassA, &invIA, &invMassB, &invIB );
	}

	// parent dominates: for this joint the parent is heavier by as much as the scale takes off
	base->invMassA = s->parentInverseMassScale * invMassA;
	base->invMassB = invMassB;
	base->invIA = b3MulSM( s->parentInverseMassScale, invIA );
	base->invIB = invIB;

	b3Matrix3 invInertiaSum = b3AddMM( base->invIA, base->invIB );
	base->fixedRotation = b3Det( invInertiaSum ) < 1000.0f * FLT_MIN;

	joint->indexA = bodyA->setIndex == b3_awakeSet ? localIndexA : B3_NULL_INDEX;
	joint->indexB = bodyB->setIndex == b3_awakeSet ? localIndexB : B3_NULL_INDEX;

	// Joint anchor frames with world space rotation, relative to center of mass
	joint->frameA.q = b3MulQuat( bodySimA->transform.q, base->localFrameA.q );
	joint->frameA.p = b3RotateVector( bodySimA->transform.q, b3Sub( base->localFrameA.p, bodySimA->localCenter ) );
	joint->frameB.q = b3MulQuat( bodySimB->transform.q, base->localFrameB.q );
	joint->frameB.p = b3RotateVector( bodySimB->transform.q, b3Sub( base->localFrameB.p, bodySimB->localCenter ) );

	joint->deltaCenter = b3SubPos( bodySimB->center, bodySimA->center );

	joint->rotationMass = base->fixedRotation ? b3Mat3_zero : b3InvertMatrix( invInertiaSum );

	// the rows' directions as the frames are now, for warm starting
	b3Quat quatA = joint->frameA.q;
	b3Quat quatB = joint->frameB.q;
	if ( b3DotQuat( quatA, quatB ) < 0.0f )
	{
		quatB = b3NegateQuat( quatB );
	}
	b3Quat relQ = b3InvMulQuat( quatA, quatB );
	b3Vec3 xA = b3RotateVector( quatA, b3Vec3_axisX );
	b3Vec3 yA = b3RotateVector( quatA, b3Vec3_axisY );
	b3Vec3 zA = b3RotateVector( quatA, b3Vec3_axisZ );
	b3Vec3 xB = b3RotateVector( quatB, b3Vec3_axisX );
	joint->linearQuat = quatA;
	joint->driveQuat = quatB;

	float xDot = b3Dot( xA, xB );
	if ( xDot >= B3_CONSTRAINT_SINGULAR_DOT )
	{
		joint->twistAxis = b3MulSV( 1.0f / ( 1.0f + xDot ), b3Add( xA, xB ) );
	}

	b3BodyState dummyState = b3_identityBodyState;
	b3BodyState* stateA = joint->indexA == B3_NULL_INDEX ? &dummyState : context->states + joint->indexA;
	b3BodyState* stateB = joint->indexB == B3_NULL_INDEX ? &dummyState : context->states + joint->indexB;
	b3Vec3 w = b3Sub( stateB->angularVelocity, stateA->angularVelocity );

	// a whole step's reach, so a limit hit this step bounces along its own normal
	b3SwingRows swing = b3GetSwingRows( joint, quatA, xB, b3GetConstraintAngles( relQ ), w, context->dt );
	if ( b3LengthSquared( swing.coneAxis ) > 0.0f )
	{
		joint->coneAxis = swing.coneAxis;
	}
	if ( b3LengthSquared( swing.swing1Axis ) > 0.0f )
	{
		joint->swing1Axis = swing.swing1Axis;
	}
	if ( b3LengthSquared( swing.swing2Axis ) > 0.0f )
	{
		joint->swing2Axis = swing.swing2Axis;
	}

	b3Vec3 axis;
	uint8_t locked = joint->angularLocked;
	if ( locked == B3_LOCK_Y || locked == B3_LOCK_Z )
	{
		int index = locked == B3_LOCK_Y ? 1 : 2;
		b3GetDualConeAngle( xB, locked == B3_LOCK_Y ? zA : yA, locked == B3_LOCK_Z, &axis );
		if ( b3LengthSquared( axis ) > 0.0f )
		{
			joint->lockAxes[index] = axis;
		}
	}
	else if ( locked != B3_LOCK_ALL )
	{
		for ( int i = 0; i < 3; ++i )
		{
			if ( locked & ( 1 << i ) )
			{
				joint->lockAxes[i] = b3QuatComponentJacobian( quatA, relQ, b3AxisOf( i ) );
			}
		}
	}

	if ( joint->linearLimited != 0 )
	{
		b3Vec3 separation = b3Add( b3Sub( joint->frameB.p, joint->frameA.p ), joint->deltaCenter );
		b3Vec3 axes[3] = { xA, yA, zA };
		b3Vec3 limited = b3Vec3_zero;
		for ( int i = 0; i < 3; ++i )
		{
			if ( joint->linearLimited & ( 1 << i ) )
			{
				limited = b3MulAdd( limited, b3Dot( separation, axes[i] ), axes[i] );
			}
		}
		float distance = b3Length( limited );
		if ( distance > 1.0e-6f )
		{
			joint->linearLimitAxis = b3MulSV( 1.0f / distance, limited );
		}
	}

	// how fast each limit's row moves as the step starts, the speed a bounce gives back (Box3D's contacts sample theirs here)
	joint->twistSpeed = 0.0f;
	joint->coneSpeed = 0.0f;
	joint->swing1Speed = 0.0f;
	joint->swing2Speed = 0.0f;
	joint->linearLimitSpeed = 0.0f;
	if ( s->linearLimitResponse.restitution > 0.0f || s->twistLimitResponse.restitution > 0.0f ||
		 s->swingLimitResponse.restitution > 0.0f )
	{
		// the limit's row turns with A about B's anchor
		b3Vec3 armA = b3Add( joint->frameB.p, joint->deltaCenter );
		b3Vec3 v = b3Sub( b3Add( stateB->linearVelocity, b3Cross( stateB->angularVelocity, joint->frameB.p ) ),
						  b3Add( stateA->linearVelocity, b3Cross( stateA->angularVelocity, armA ) ) );
		joint->twistSpeed = b3Dot( joint->twistAxis, w );
		// left out, the ellipse is not reached this step: no axis to measure along, nothing to bounce off
		joint->coneSpeed = swing.coneOut ? 0.0f : b3Dot( joint->coneAxis, w );
		joint->swing1Speed = b3Dot( joint->swing1Axis, w );
		joint->swing2Speed = b3Dot( joint->swing2Axis, w );
		joint->linearLimitSpeed = b3Dot( joint->linearLimitAxis, v );
	}

	if ( context->enableWarmStarting == false )
	{
		joint->linearLockImpulse = b3Vec3_zero;
		joint->linearLimitImpulse = 0.0f;
		joint->linearDriveImpulse = b3Vec3_zero;
		joint->angularLockImpulse = b3Vec3_zero;
		joint->lowerTwistImpulse = 0.0f;
		joint->upperTwistImpulse = 0.0f;
		joint->coneImpulse = 0.0f;
		joint->lowerSwing1Impulse = 0.0f;
		joint->upperSwing1Impulse = 0.0f;
		joint->lowerSwing2Impulse = 0.0f;
		joint->upperSwing2Impulse = 0.0f;
		joint->angularDriveImpulse = b3Vec3_zero;
	}
}

void b3WarmStartConstraintJoint( b3JointSim* base, b3StepContext* context )
{
	B3_ASSERT( base->type == b3_constraintJoint );

	float mA = base->invMassA;
	float mB = base->invMassB;
	b3Matrix3 iA = base->invIA;
	b3Matrix3 iB = base->invIB;

	// dummy state for static bodies
	b3BodyState dummyState = b3_identityBodyState;

	b3ConstraintJoint* joint = &base->constraintJoint;

	b3BodyState* stateA = joint->indexA == B3_NULL_INDEX ? &dummyState : context->states + joint->indexA;
	b3BodyState* stateB = joint->indexB == B3_NULL_INDEX ? &dummyState : context->states + joint->indexB;

	b3Vec3 rA = b3RotateVector( stateA->deltaRotation, joint->frameA.p );
	b3Vec3 rB = b3RotateVector( stateB->deltaRotation, joint->frameB.p );
	b3Vec3 separation =
		b3Add( b3Add( b3Sub( stateB->deltaPosition, stateA->deltaPosition ), b3Sub( rB, rA ) ), joint->deltaCenter );

	b3Vec3 linearImpulse, angularImpulse;
	b3GetConstraintImpulses( joint, &linearImpulse, &angularImpulse );
	b3Vec3 driveImpulse, heldImpulse;
	b3GetConstraintLinearImpulses( joint, &driveImpulse, &heldImpulse );
	b3Vec3 heldAt = joint->linearLocked == B3_LOCK_ALL ? rA : b3Add( rA, separation );
	b3Vec3 momentA = b3Add( b3Cross( rA, driveImpulse ), b3Cross( heldAt, heldImpulse ) );

	b3Vec3 vA = b3MulSub( stateA->linearVelocity, mA, linearImpulse );
	b3Vec3 wA = b3Sub( stateA->angularVelocity, b3MulMV( iA, b3Add( momentA, angularImpulse ) ) );

	b3Vec3 vB = b3MulAdd( stateB->linearVelocity, mB, linearImpulse );
	b3Vec3 wB = b3Add( stateB->angularVelocity, b3MulMV( iB, b3Add( b3Cross( rB, linearImpulse ), angularImpulse ) ) );

	if ( stateA->flags & b3_dynamicFlag )
	{
		stateA->linearVelocity = vA;
		stateA->angularVelocity = wA;
	}

	if ( stateB->flags & b3_dynamicFlag )
	{
		stateB->linearVelocity = vB;
		stateB->angularVelocity = wB;
	}
}

// B's angular velocity relative to A as the angular rows leave it, and the impulse on B they have added
typedef struct b3AngularRows
{
	b3Matrix3 invInertiaSum;
	b3Vec3 cdot;
	b3Vec3 impulse;
} b3AngularRows;

static void b3ApplyAngular( b3AngularRows* rows, b3Vec3 impulse )
{
	rows->cdot = b3Add( rows->cdot, b3MulMV( rows->invInertiaSum, impulse ) );
	rows->impulse = b3Add( rows->impulse, impulse );
}

// A row giving up what it pushed with along axis
static void b3ReleaseAngular( b3AngularRows* rows, b3Vec3 axis, float* accumulated )
{
	if ( *accumulated != 0.0f )
	{
		b3ApplyAngular( rows, b3MulSV( -*accumulated, axis ) );
		*accumulated = 0.0f;
	}
}

// One side of a limit: c ≥ 0 within it, growing at sign · (axis · relative velocity); its impulse pushes along sign · axis
typedef struct b3LimitSide
{
	float c;
	float sign;
	const b3ConstraintSpring* soft; // NULL for a hard limit
	float restitution;
	float speed;	   // the axis speed at the start of the step
	float bounceSpeed; // the slowest approach that bounces
} b3LimitSide;

static float b3SolveLimitSide( b3LimitSide side, float rate, float inverseMass, float* accumulated, b3Softness hard, float h,
							   float inv_h, bool useBias )
{
	float old = *accumulated;
	if ( inverseMass <= 0.0f )
	{
		*accumulated = 0.0f;
		return -old;
	}

	float mass = 1.0f / inverseMass;
	if ( side.soft != NULL )
	{
		b3Softness softness =
			b3MakeSpringSoftness( side.soft->stiffness, side.soft->damping, side.soft->accelerationMode, inverseMass, h );
		if ( side.c > 0.0f || softness.massScale == 0.0f )
		{
			// within the limit, or no spring: a soft limit holds nothing
			*accumulated = 0.0f;
			return -old;
		}

		float delta = b3MaxFloat( -softness.massScale * mass * ( rate + softness.biasRate * side.c ) - softness.impulseScale * old, -old );
		*accumulated = old + delta;
		return delta;
	}

	float bias = 0.0f;
	float massScale = 1.0f;
	float impulseScale = 0.0f;
	if ( side.c > 0.0f )
	{
		// speculation
		bias = side.c * inv_h;
	}
	else if ( useBias )
	{
		bias = hard.biasRate * side.c;
		massScale = hard.massScale;
		impulseScale = hard.impulseScale;
	}

	float delta = b3MaxFloat( -massScale * mass * ( rate + bias ) - impulseScale * old, -old );
	float approach = side.sign * side.speed;
	if ( useBias == false && side.restitution > 0.0f && approach < -side.bounceSpeed && old + delta > 0.0f )
	{
		// it came in fast this step and the limit holds it: the relax sends it back at that part of the speed
		delta = b3MaxFloat( -mass * ( rate + side.restitution * approach ), -old );
	}

	*accumulated = old + delta;
	return delta;
}

static void b3SolveAngularLimitSide( b3AngularRows* rows, b3Vec3 axis, b3LimitSide side, float* accumulated, b3Softness hard,
									 float h, float inv_h, bool useBias )
{
	float rate = side.sign * b3Dot( axis, rows->cdot );
	float inverseMass = b3InverseMassAlong( rows->invInertiaSum, axis );
	float delta = b3SolveLimitSide( side, rate, inverseMass, accumulated, hard, h, inv_h, useBias );
	if ( delta != 0.0f )
	{
		b3ApplyAngular( rows, b3MulSV( side.sign * delta, axis ) );
	}
}

// A drive's row pulling error to nothing and the rate to the velocity target; drive NULL for none. Returns the impulse change.
static float b3SolveDriveRow( const b3ConstraintDrive* drive, float error, float rate, float velocityTarget, float inverseMass,
							  float* accumulated, float h )
{
	float old = *accumulated;
	b3Softness softness = { 0.0f, 0.0f, 0.0f };
	if ( drive != NULL && inverseMass > 0.0f )
	{
		float stiffness = drive->positionDrive ? drive->spring.stiffness : 0.0f;
		float damping = drive->velocityDrive ? drive->spring.damping : 0.0f;
		softness = b3MakeSpringSoftness( stiffness, damping, drive->spring.accelerationMode, inverseMass, h );
	}

	if ( softness.massScale == 0.0f )
	{
		*accumulated = 0.0f;
		return -old;
	}

	float mass = 1.0f / inverseMass;
	float target = drive->velocityDrive ? velocityTarget : 0.0f;
	float next = old - softness.massScale * mass * ( rate - target + softness.biasRate * error ) - softness.impulseScale * old;
	if ( drive->maxForce > 0.0f )
	{
		// in acceleration mode the cap is per unit of the row's mass too (UE's default solver, FAxisConstraintDatas::SetMaxForce)
		float maxImpulse = drive->maxForce * h * ( drive->spring.accelerationMode ? mass : 1.0f );
		next = b3ClampFloat( next, -maxImpulse, maxImpulse );
	}

	*accumulated = next;
	return next - old;
}

static bool b3DriveIsOn( const b3ConstraintDrive* drive )
{
	return ( drive->positionDrive && drive->spring.stiffness > 0.0f ) || ( drive->velocityDrive && drive->spring.damping > 0.0f );
}

static bool b3AngularDriveIsOn( const b3ConstraintJointSettings* s, uint8_t locked )
{
	if ( s->angularDriveMode == b3_angularDriveSlerp )
	{
		return locked == 0 && b3DriveIsOn( &s->slerpDrive );
	}
	return ( ( locked & B3_LOCK_X ) == 0 && b3DriveIsOn( &s->twistDrive ) ) ||
		   ( ( locked & ( B3_LOCK_Y | B3_LOCK_Z ) ) != ( B3_LOCK_Y | B3_LOCK_Z ) && b3DriveIsOn( &s->swingDrive ) );
}

// UE's angular drive: three rows about frame B's axes, toward where the target would have frame B
static void b3SolveConstraintAngularDrive( b3ConstraintJoint* joint, b3AngularRows* rows, b3Quat quatA, b3Quat quatB, b3Quat relQ,
										   float h )
{
	const b3ConstraintJointSettings* s = &joint->settings;
	uint8_t locked = joint->angularLocked;
	b3Vec3 held = joint->angularDriveImpulse;
	if ( held.x == 0.0f && held.y == 0.0f && held.z == 0.0f && b3AngularDriveIsOn( s, locked ) == false )
	{
		// most joints have no drive: nothing to pull and nothing to let go of
		joint->driveQuat = quatB;
		return;
	}

	const b3ConstraintDrive* drives[3] = { NULL, NULL, NULL };
	float errors[3] = { 0.0f, 0.0f, 0.0f };
	float targets[3] = { 0.0f, 0.0f, 0.0f };
	b3Vec3 axes[3] = {
		b3RotateVector( quatB, b3Vec3_axisX ),
		b3RotateVector( quatB, b3Vec3_axisY ),
		b3RotateVector( quatB, b3Vec3_axisZ ),
	};

	// frame B relative to where the target puts it; its rotation vector reads the same in frame B
	b3Quat error = b3InvMulQuat( s->angularOrientationTarget, relQ );

	if ( s->angularDriveMode == b3_angularDriveSlerp )
	{
		if ( locked == 0 )
		{
			b3Vec3 rotation = b3GetRotationVector( error );
			b3Vec3 velocity = b3RotateVector( quatA, s->angularVelocityTarget );
			float values[3] = { rotation.x, rotation.y, rotation.z };
			for ( int i = 0; i < 3; ++i )
			{
				drives[i] = &s->slerpDrive;
				errors[i] = values[i];
				targets[i] = b3Dot( velocity, axes[i] );
			}
		}
	}
	else
	{
		b3ConstraintAngles angles = b3GetConstraintAngles( error );
		if ( ( locked & B3_LOCK_X ) == 0 )
		{
			drives[0] = &s->twistDrive;
			errors[0] = angles.twist;
			targets[0] = s->angularVelocityTarget.x;
		}
		if ( ( locked & B3_LOCK_Y ) == 0 )
		{
			drives[1] = &s->swingDrive;
			errors[1] = angles.swing2;
			targets[1] = s->angularVelocityTarget.y;
		}
		if ( ( locked & B3_LOCK_Z ) == 0 )
		{
			drives[2] = &s->swingDrive;
			errors[2] = angles.swing1;
			targets[2] = s->angularVelocityTarget.z;
		}
	}

	b3Vec3 oldAxes[3] = {
		b3RotateVector( joint->driveQuat, b3Vec3_axisX ),
		b3RotateVector( joint->driveQuat, b3Vec3_axisY ),
		b3RotateVector( joint->driveQuat, b3Vec3_axisZ ),
	};
	float accumulated[3] = { joint->angularDriveImpulse.x, joint->angularDriveImpulse.y, joint->angularDriveImpulse.z };
	for ( int i = 0; i < 3; ++i )
	{
		if ( drives[i] == NULL )
		{
			// warm started along the old axes, so let go along them
			b3ReleaseAngular( rows, oldAxes[i], accumulated + i );
			continue;
		}

		float rate = b3Dot( axes[i], rows->cdot );
		float inverseMass = b3InverseMassAlong( rows->invInertiaSum, axes[i] );
		float delta = b3SolveDriveRow( drives[i], errors[i], rate, targets[i], inverseMass, accumulated + i, h );
		if ( delta != 0.0f )
		{
			b3ApplyAngular( rows, b3MulSV( delta, axes[i] ) );
		}
	}

	joint->angularDriveImpulse = ( b3Vec3 ){ accumulated[0], accumulated[1], accumulated[2] };
	joint->driveQuat = quatB;
}

static void b3SolveConstraintAngularLimits( b3ConstraintJoint* joint, b3AngularRows* rows, b3Quat quatA, b3Quat quatB, b3Quat relQ,
											b3Softness hard, float h, float inv_h, bool useBias )
{
	const b3ConstraintJointSettings* s = &joint->settings;
	b3Vec3 xA = b3RotateVector( quatA, b3Vec3_axisX );
	b3Vec3 xB = b3RotateVector( quatB, b3Vec3_axisX );
	b3ConstraintAngles angles = b3GetConstraintAngles( relQ );
	float xDot = b3Dot( xA, xB );
	bool singular = xDot < B3_CONSTRAINT_SINGULAR_DOT;
	float bounceSpeed = B3_CONSTRAINT_ANGULAR_BOUNCE_SPEED;

	if ( joint->twistLimited )
	{
		if ( singular )
		{
			b3ReleaseAngular( rows, joint->twistAxis, &joint->lowerTwistImpulse );
			b3ReleaseAngular( rows, b3Neg( joint->twistAxis ), &joint->upperTwistImpulse );
		}
		else
		{
			// the twist rate's direction in the swing-twist split: (xA + xB) / (1 + xA·xB)
			joint->twistAxis = b3MulSV( 1.0f / ( 1.0f + xDot ), b3Add( xA, xB ) );
			const b3ConstraintSpring* soft = s->twistLimitResponse.soft ? &s->twistLimitResponse.spring : NULL;
			float e = s->twistLimitResponse.restitution;
			b3LimitSide lower = { angles.twist - s->lowerTwistLimit, 1.0f, soft, e, joint->twistSpeed, bounceSpeed };
			b3LimitSide upper = { s->upperTwistLimit - angles.twist, -1.0f, soft, e, joint->twistSpeed, bounceSpeed };
			b3SolveAngularLimitSide( rows, joint->twistAxis, lower, &joint->lowerTwistImpulse, hard, h, inv_h, useBias );
			b3SolveAngularLimitSide( rows, joint->twistAxis, upper, &joint->upperTwistImpulse, hard, h, inv_h, useBias );
		}
	}

	if ( joint->swing1Limited == false && joint->swing2Limited == false )
	{
		return;
	}

	const b3ConstraintSpring* soft = s->swingLimitResponse.soft ? &s->swingLimitResponse.spring : NULL;
	float e = s->swingLimitResponse.restitution;
	b3SwingRows swing = b3GetSwingRows( joint, quatA, xB, angles, rows->cdot, h );

	if ( joint->swing1Limited && joint->swing2Limited && s->swingLimitShape == b3_swingEllipse )
	{
		if ( swing.coneOut )
		{
			// out of reach and holding nothing: the row would push with nothing
			return;
		}
		if ( b3LengthSquared( swing.coneAxis ) > 0.0f )
		{
			joint->coneAxis = swing.coneAxis;
		}
		b3LimitSide side = { swing.cone, -1.0f, soft, e, joint->coneSpeed, bounceSpeed };
		b3SolveAngularLimitSide( rows, joint->coneAxis, side, &joint->coneImpulse, hard, h, inv_h, useBias );
		return;
	}

	bool swing1Free = ( joint->angularLocked & B3_LOCK_Z ) == 0 && joint->swing1Limited == false;
	bool swing2Free = ( joint->angularLocked & B3_LOCK_Y ) == 0 && joint->swing2Limited == false;

	if ( joint->swing1Limited )
	{
		// the dual cone's lean is defined however far it swings; the swing-twist split is not near a half turn
		if ( singular && swing2Free == false )
		{
			b3ReleaseAngular( rows, joint->swing1Axis, &joint->lowerSwing1Impulse );
			b3ReleaseAngular( rows, b3Neg( joint->swing1Axis ), &joint->upperSwing1Impulse );
		}
		else
		{
			if ( b3LengthSquared( swing.swing1Axis ) > 0.0f )
			{
				joint->swing1Axis = swing.swing1Axis;
			}
			b3LimitSide lower = { swing.swing1 + s->swing1Limit, 1.0f, soft, e, joint->swing1Speed, bounceSpeed };
			b3LimitSide upper = { s->swing1Limit - swing.swing1, -1.0f, soft, e, joint->swing1Speed, bounceSpeed };
			b3SolveAngularLimitSide( rows, joint->swing1Axis, lower, &joint->lowerSwing1Impulse, hard, h, inv_h, useBias );
			b3SolveAngularLimitSide( rows, joint->swing1Axis, upper, &joint->upperSwing1Impulse, hard, h, inv_h, useBias );
		}
	}

	if ( joint->swing2Limited )
	{
		if ( singular && swing1Free == false )
		{
			b3ReleaseAngular( rows, joint->swing2Axis, &joint->lowerSwing2Impulse );
			b3ReleaseAngular( rows, b3Neg( joint->swing2Axis ), &joint->upperSwing2Impulse );
		}
		else
		{
			if ( b3LengthSquared( swing.swing2Axis ) > 0.0f )
			{
				joint->swing2Axis = swing.swing2Axis;
			}
			b3LimitSide lower = { swing.swing2 + s->swing2Limit, 1.0f, soft, e, joint->swing2Speed, bounceSpeed };
			b3LimitSide upper = { s->swing2Limit - swing.swing2, -1.0f, soft, e, joint->swing2Speed, bounceSpeed };
			b3SolveAngularLimitSide( rows, joint->swing2Axis, lower, &joint->lowerSwing2Impulse, hard, h, inv_h, useBias );
			b3SolveAngularLimitSide( rows, joint->swing2Axis, upper, &joint->upperSwing2Impulse, hard, h, inv_h, useBias );
		}
	}
}

static void b3SolveConstraintAngularLocks( b3ConstraintJoint* joint, b3AngularRows* rows, b3Quat quatA, b3Quat quatB, b3Quat relQ,
										   b3Softness hard, bool useBias )
{
	uint8_t locked = joint->angularLocked;
	if ( locked == 0 )
	{
		return;
	}

	float massScale = useBias ? hard.massScale : 1.0f;
	float impulseScale = useBias ? hard.impulseScale : 0.0f;
	float biasRate = useBias ? hard.biasRate : 0.0f;

	if ( locked == B3_LOCK_ALL )
	{
		b3Vec3 deltaRotation = b3DeltaQuatToRotation( relQ, b3Quat_identity );
		b3Vec3 bias = b3MulSV( biasRate, b3Neg( b3RotateVector( quatA, deltaRotation ) ) );
		b3Vec3 impulse = b3MulSub( b3MulSV( -massScale, b3MulMV( joint->rotationMass, b3Add( rows->cdot, bias ) ) ), impulseScale,
								   joint->angularLockImpulse );
		joint->angularLockImpulse = b3Add( joint->angularLockImpulse, impulse );
		b3ApplyAngular( rows, impulse );
		return;
	}

	float accumulated[3] = { joint->angularLockImpulse.x, joint->angularLockImpulse.y, joint->angularLockImpulse.z };
	float c[3] = { 0.0f, 0.0f, 0.0f };
	int index[2] = { 0, 0 };
	int count = 0;

	if ( locked == B3_LOCK_Y || locked == B3_LOCK_Z )
	{
		// one swing locked with the twist free: that swing is nothing, frame B's x axis held in the plane the other swing
		// turns it in (a component of q would mix the twist in)
		int i = locked == B3_LOCK_Y ? 1 : 2;
		b3Vec3 xB = b3RotateVector( quatB, b3Vec3_axisX );
		b3Vec3 toward = b3RotateVector( quatA, i == 2 ? b3Vec3_axisY : b3Vec3_axisZ );
		b3Vec3 axis;
		c[i] = b3GetDualConeAngle( xB, toward, i == 2, &axis );
		if ( b3LengthSquared( axis ) > 0.0f )
		{
			joint->lockAxes[i] = axis;
		}
		index[count++] = i;
	}
	else
	{
		for ( int i = 0; i < 3; ++i )
		{
			if ( locked & ( 1 << i ) )
			{
				joint->lockAxes[i] = b3QuatComponentJacobian( quatA, relQ, b3AxisOf( i ) );
				c[i] = b3QuatComponent( relQ, i );
				index[count++] = i;
			}
		}
	}

	if ( count == 1 )
	{
		int i = index[0];
		b3Vec3 axis = joint->lockAxes[i];
		float k = b3InverseMassAlong( rows->invInertiaSum, axis );
		float mass = k > 0.0f ? 1.0f / k : 0.0f;
		float delta = -massScale * mass * ( b3Dot( axis, rows->cdot ) + biasRate * c[i] ) - impulseScale * accumulated[i];
		accumulated[i] += delta;
		b3ApplyAngular( rows, b3MulSV( delta, axis ) );
	}
	else
	{
		int i0 = index[0];
		int i1 = index[1];
		b3Vec3 axis0 = joint->lockAxes[i0];
		b3Vec3 axis1 = joint->lockAxes[i1];
		float k00 = b3InverseMassAlong( rows->invInertiaSum, axis0 );
		float k11 = b3InverseMassAlong( rows->invInertiaSum, axis1 );
		float k01 = b3Dot( axis0, b3MulMV( rows->invInertiaSum, axis1 ) );
		b3Matrix2 k = { { k00, k01 }, { k01, k11 } };
		b3Vec2 rhs = { b3Dot( axis0, rows->cdot ) + biasRate * c[i0], b3Dot( axis1, rows->cdot ) + biasRate * c[i1] };
		b3Vec2 solution = b3Solve2( k, rhs );
		float delta0 = -massScale * solution.x - impulseScale * accumulated[i0];
		float delta1 = -massScale * solution.y - impulseScale * accumulated[i1];
		accumulated[i0] += delta0;
		accumulated[i1] += delta1;
		b3ApplyAngular( rows, b3Add( b3MulSV( delta0, axis0 ), b3MulSV( delta1, axis1 ) ) );
	}

	joint->angularLockImpulse = ( b3Vec3 ){ accumulated[0], accumulated[1], accumulated[2] };
}

// The bodies' velocities as the linear rows leave them
typedef struct b3LinearRows
{
	float mA, mB;
	b3Matrix3 iA, iB;
	b3Vec3 rA, rB;
	b3Vec3 vA, wA, vB, wB;
} b3LinearRows;

static b3Vec3 b3LinearRelativeVelocity( const b3LinearRows* rows )
{
	return b3Sub( b3Add( rows->vB, b3Cross( rows->wB, rows->rB ) ), b3Add( rows->vA, b3Cross( rows->wA, rows->rA ) ) );
}

static void b3ApplyLinear( b3LinearRows* rows, b3Vec3 impulse )
{
	rows->vA = b3MulSub( rows->vA, rows->mA, impulse );
	rows->wA = b3Sub( rows->wA, b3MulMV( rows->iA, b3Cross( rows->rA, impulse ) ) );
	rows->vB = b3MulAdd( rows->vB, rows->mB, impulse );
	rows->wB = b3Add( rows->wB, b3MulMV( rows->iB, b3Cross( rows->rB, impulse ) ) );
}

static void b3SolveConstraintLinear( b3ConstraintJoint* joint, b3LinearRows* rows, b3Vec3 separation, const b3Vec3 axes[3],
									 b3Softness hard, float h, float inv_h, bool useBias )
{
	const b3ConstraintJointSettings* s = &joint->settings;
	float mA = rows->mA, mB = rows->mB;
	b3Matrix3 iA = rows->iA, iB = rows->iB;
	b3Vec3 rA = rows->rA, rB = rows->rB;

	// drives along frame A's axes
	{
		const b3ConstraintDrive* drives[3] = { &s->linearDriveX, &s->linearDriveY, &s->linearDriveZ };
		float positionTargets[3] = { s->linearPositionTarget.x, s->linearPositionTarget.y, s->linearPositionTarget.z };
		float velocityTargets[3] = { s->linearVelocityTarget.x, s->linearVelocityTarget.y, s->linearVelocityTarget.z };
		float accumulated[3] = { joint->linearDriveImpulse.x, joint->linearDriveImpulse.y, joint->linearDriveImpulse.z };
		for ( int i = 0; i < 3; ++i )
		{
			const b3ConstraintDrive* drive = drives[i];
			bool on = ( joint->linearLocked & ( 1 << i ) ) == 0 && ( drive->positionDrive || drive->velocityDrive );
			if ( on == false && accumulated[i] == 0.0f )
			{
				continue;
			}

			b3Vec3 u = axes[i];
			float inverseMass = b3LinearInverseMass( mA, mB, iA, iB, rA, rB, u, u );
			float rate = b3Dot( b3LinearRelativeVelocity( rows ), u );
			float error = b3Dot( separation, u ) - positionTargets[i];
			float delta = b3SolveDriveRow( on ? drive : NULL, error, rate, velocityTargets[i], inverseMass, accumulated + i, h );
			if ( delta != 0.0f )
			{
				b3ApplyLinear( rows, b3MulSV( delta, u ) );
			}
		}
		joint->linearDriveImpulse = ( b3Vec3 ){ accumulated[0], accumulated[1], accumulated[2] };
	}

	// the limit and the locks hold B's anchor along axes turning with A, so they push A at B's anchor too (UE's
	// ConnectorXs[1] - CurrentPs[0], Box3D's prismatic rA + d): the rate then counts A's turn carrying the axes round
	if ( joint->linearLocked != B3_LOCK_ALL )
	{
		rows->rA = b3Add( rows->rA, separation );
		rA = rows->rA;
	}

	// the limit: the limited axes' part of the separation within the limit
	if ( joint->linearLimited != 0 )
	{
		b3Vec3 limited = b3Vec3_zero;
		for ( int i = 0; i < 3; ++i )
		{
			if ( joint->linearLimited & ( 1 << i ) )
			{
				limited = b3MulAdd( limited, b3Dot( separation, axes[i] ), axes[i] );
			}
		}

		float distance = b3Length( limited );
		if ( distance > 1.0e-6f )
		{
			joint->linearLimitAxis = b3MulSV( 1.0f / distance, limited );
		}

		b3Vec3 n = joint->linearLimitAxis;
		const b3ConstraintLimitResponse* response = &s->linearLimitResponse;
		b3LimitSide side = {
			s->linearLimit - distance, -1.0f, response->soft ? &response->spring : NULL, response->restitution, joint->linearLimitSpeed,
			B3_CONSTRAINT_LINEAR_BOUNCE_SPEED,
		};
		float inverseMass = b3LinearInverseMass( mA, mB, iA, iB, rA, rB, n, n );
		float rate = -b3Dot( b3LinearRelativeVelocity( rows ), n );
		float delta = b3SolveLimitSide( side, rate, inverseMass, &joint->linearLimitImpulse, hard, h, inv_h, useBias );
		if ( delta != 0.0f )
		{
			b3ApplyLinear( rows, b3MulSV( -delta, n ) );
		}
	}

	uint8_t locked = joint->linearLocked;
	if ( locked == 0 )
	{
		return;
	}

	float massScale = useBias ? hard.massScale : 1.0f;
	float impulseScale = useBias ? hard.impulseScale : 0.0f;
	float biasRate = useBias ? hard.biasRate : 0.0f;
	b3Vec3 relative = b3LinearRelativeVelocity( rows );

	if ( locked == B3_LOCK_ALL )
	{
		// a world vector, as Box3D's spherical joint keeps it: kept along A's axes it turned with A between sub-steps, and a
		// link spinning about its own length pushed sideways what held it up — spinning it faster, until the step gave out
		b3Vec3 b = b3SolvePointConstraint( mA, mB, iA, iB, rA, rB, b3MulAdd( relative, biasRate, separation ) );
		b3Vec3 impulse = b3MulSub( b3MulSV( -massScale, b ), impulseScale, joint->linearLockImpulse );
		joint->linearLockImpulse = b3Add( joint->linearLockImpulse, impulse );
		b3ApplyLinear( rows, impulse );
		return;
	}

	float accumulated[3] = { joint->linearLockImpulse.x, joint->linearLockImpulse.y, joint->linearLockImpulse.z };
	b3Vec3 impulse;
	int index[2] = { 0, 0 };
	int count = 0;
	for ( int i = 0; i < 3; ++i )
	{
		if ( locked & ( 1 << i ) )
		{
			index[count++] = i;
		}
	}

	if ( count == 1 )
	{
		int i = index[0];
		b3Vec3 u = axes[i];
		float k = b3LinearInverseMass( mA, mB, iA, iB, rA, rB, u, u );
		float mass = k > 0.0f ? 1.0f / k : 0.0f;
		float delta = -massScale * mass * ( b3Dot( relative, u ) + biasRate * b3Dot( separation, u ) ) - impulseScale * accumulated[i];
		accumulated[i] += delta;
		impulse = b3MulSV( delta, u );
	}
	else
	{
		int i0 = index[0];
		int i1 = index[1];
		b3Vec3 u0 = axes[i0];
		b3Vec3 u1 = axes[i1];
		float k00 = b3LinearInverseMass( mA, mB, iA, iB, rA, rB, u0, u0 );
		float k11 = b3LinearInverseMass( mA, mB, iA, iB, rA, rB, u1, u1 );
		float k01 = b3LinearInverseMass( mA, mB, iA, iB, rA, rB, u0, u1 );
		b3Matrix2 k = { { k00, k01 }, { k01, k11 } };
		b3Vec2 rhs = {
			b3Dot( relative, u0 ) + biasRate * b3Dot( separation, u0 ),
			b3Dot( relative, u1 ) + biasRate * b3Dot( separation, u1 ),
		};
		b3Vec2 solution = b3Solve2( k, rhs );
		float delta0 = -massScale * solution.x - impulseScale * accumulated[i0];
		float delta1 = -massScale * solution.y - impulseScale * accumulated[i1];
		accumulated[i0] += delta0;
		accumulated[i1] += delta1;
		impulse = b3Add( b3MulSV( delta0, u0 ), b3MulSV( delta1, u1 ) );
	}

	joint->linearLockImpulse = ( b3Vec3 ){ accumulated[0], accumulated[1], accumulated[2] };
	b3ApplyLinear( rows, impulse );
}

void b3SolveConstraintJoint( b3JointSim* base, b3StepContext* context, bool useBias )
{
	B3_ASSERT( base->type == b3_constraintJoint );

	b3Matrix3 iA = base->invIA;
	b3Matrix3 iB = base->invIB;
	float h = context->h;
	float inv_h = context->inv_h;
	b3Softness hard = base->constraintSoftness;

	// dummy state for static bodies
	b3BodyState dummyState = b3_identityBodyState;

	b3ConstraintJoint* joint = &base->constraintJoint;
	b3BodyState* stateA = joint->indexA == B3_NULL_INDEX ? &dummyState : context->states + joint->indexA;
	b3BodyState* stateB = joint->indexB == B3_NULL_INDEX ? &dummyState : context->states + joint->indexB;

	b3Vec3 wA = stateA->angularVelocity;
	b3Vec3 wB = stateB->angularVelocity;

	b3Quat quatA = b3MulQuat( stateA->deltaRotation, joint->frameA.q );
	b3Quat quatB = b3MulQuat( stateB->deltaRotation, joint->frameB.q );
	if ( b3DotQuat( quatA, quatB ) < 0.0f )
	{
		// keeps the angles in range
		quatB = b3NegateQuat( quatB );
	}
	b3Quat relQ = b3InvMulQuat( quatA, quatB );

	if ( base->fixedRotation == false )
	{
		b3AngularRows rows = { b3AddMM( iA, iB ), b3Sub( wB, wA ), b3Vec3_zero };
		b3SolveConstraintAngularDrive( joint, &rows, quatA, quatB, relQ, h );
		b3SolveConstraintAngularLimits( joint, &rows, quatA, quatB, relQ, hard, h, inv_h, useBias );
		b3SolveConstraintAngularLocks( joint, &rows, quatA, quatB, relQ, hard, useBias );
		wA = b3Sub( wA, b3MulMV( iA, rows.impulse ) );
		wB = b3Add( wB, b3MulMV( iB, rows.impulse ) );
	}

	b3LinearRows rows = {
		.mA = base->invMassA,
		.mB = base->invMassB,
		.iA = iA,
		.iB = iB,
		.rA = b3RotateVector( stateA->deltaRotation, joint->frameA.p ),
		.rB = b3RotateVector( stateB->deltaRotation, joint->frameB.p ),
		.vA = stateA->linearVelocity,
		.wA = wA,
		.vB = stateB->linearVelocity,
		.wB = wB,
	};
	b3Vec3 separation =
		b3Add( b3Add( b3Sub( stateB->deltaPosition, stateA->deltaPosition ), b3Sub( rows.rB, rows.rA ) ), joint->deltaCenter );
	b3Vec3 axes[3] = {
		b3RotateVector( quatA, b3Vec3_axisX ),
		b3RotateVector( quatA, b3Vec3_axisY ),
		b3RotateVector( quatA, b3Vec3_axisZ ),
	};
	joint->linearQuat = quatA;
	b3SolveConstraintLinear( joint, &rows, separation, axes, hard, h, inv_h, useBias );

	if ( stateA->flags & b3_dynamicFlag )
	{
		stateA->linearVelocity = rows.vA;
		stateA->angularVelocity = rows.wA;
	}

	if ( stateB->flags & b3_dynamicFlag )
	{
		stateB->linearVelocity = rows.vB;
		stateB->angularVelocity = rows.wB;
	}
}

void b3DrawConstraintJoint( b3DebugDraw* draw, b3JointSim* base, b3WorldTransform transformA, b3WorldTransform transformB, float scale )
{
	b3WorldTransform frameA = b3MulWorldTransforms( transformA, base->localFrameA );
	b3WorldTransform frameB = b3MulWorldTransforms( transformB, base->localFrameB );

	float length = 0.1f * scale;
	draw->DrawSegmentFcn( frameA.p, b3OffsetPos( frameA.p, b3MulSV( length, b3RotateVector( frameA.q, b3Vec3_axisX ) ) ), b3_colorRed,
						  draw->context );
	draw->DrawSegmentFcn( frameA.p, b3OffsetPos( frameA.p, b3MulSV( length, b3RotateVector( frameA.q, b3Vec3_axisY ) ) ), b3_colorGreen,
						  draw->context );
	draw->DrawSegmentFcn( frameA.p, b3OffsetPos( frameA.p, b3MulSV( length, b3RotateVector( frameA.q, b3Vec3_axisZ ) ) ), b3_colorBlue,
						  draw->context );
	draw->DrawSegmentFcn( frameB.p, b3OffsetPos( frameB.p, b3MulSV( 2.0f * length, b3RotateVector( frameB.q, b3Vec3_axisX ) ) ),
						  b3_colorOrange, draw->context );
}
