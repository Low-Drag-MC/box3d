// SPDX-FileCopyrightText: 2026 Low-Drag-MC
// SPDX-License-Identifier: MIT

// MineBox3D: voxel terrain. See include/box3d/voxel.h and MineBox3D docs/design/01-voxel-terrain.md.

#include "voxel.h"

#include "body.h"
#include "contact.h"
#include "core.h"
#include "manifold.h"
#include "physics_world.h"
#include "shape.h"

#include "box3d/box3d.h"

#include <float.h>
#include <math.h>
#include <string.h>

// Box coordinates are binary fractions of the unit cell (Minecraft shapes are in 1/16 steps), so
// faces either meet exactly or are clearly apart.
#define B3_VOXEL_EPSILON 1.0e-5f

// The most rectangles one face's exposed part is split into. Each may be cut into B3_VOXEL_MAX_PIECES pieces for
// contacts, numbered rect * 16 + piece: 0 to 239, below the rescue number 255.
#define B3_VOXEL_MAX_RECTS 15

// How far a body buried in a fully enclosed cell looks for open space along each axis
#define B3_VOXEL_RESCUE_SEARCH 4

static bool s_warnedRects = false;

static b3VoxelSection* b3FindSection( const b3VoxelGrid* grid, int sx, int sy, int sz );

// A section's corner in world space, whole-numbered and exact in either precision
static inline b3Pos b3SectionOrigin( int sx, int sy, int sz )
{
#if defined( BOX3D_DOUBLE_PRECISION )
	return (b3Pos){ 16.0 * sx, 16.0 * sy, 16.0 * sz };
#else
	return (b3Pos){ 16.0f * (float)sx, 16.0f * (float)sy, 16.0f * (float)sz };
#endif
}

static inline float b3VoxelAxis( b3Vec3 v, int axis )
{
	return axis == 0 ? v.x : ( axis == 1 ? v.y : v.z );
}

static inline void b3VoxelSetAxis( b3Vec3* v, int axis, float value )
{
	if ( axis == 0 )
	{
		v->x = value;
	}
	else if ( axis == 1 )
	{
		v->y = value;
	}
	else
	{
		v->z = value;
	}
}

static inline int b3VoxelCellIndex( int x, int y, int z )
{
	return x + 16 * z + 256 * y;
}

static inline int b3VoxelFloor( float x )
{
	return (int)floorf( x );
}

static inline int b3FloorDiv16( int x )
{
	return x >= 0 ? x / 16 : -( ( -x + 15 ) / 16 );
}

// The collider of a cell given relative to a section, -16 to 31 on each axis.
static inline uint16_t b3VoxelCellAt( const b3VoxelSection* section, int x, int y, int z )
{
	int index = 13;
	if ( x < 0 )
	{
		index -= 1;
		x += 16;
	}
	else if ( x > 15 )
	{
		index += 1;
		x -= 16;
	}

	if ( y < 0 )
	{
		index -= 3;
		y += 16;
	}
	else if ( y > 15 )
	{
		index += 3;
		y -= 16;
	}

	if ( z < 0 )
	{
		index -= 9;
		z += 16;
	}
	else if ( z > 15 )
	{
		index += 9;
		z -= 16;
	}

	const b3VoxelSection* neighbor = section->neighbors[index];
	return neighbor != NULL ? neighbor->cells[b3VoxelCellIndex( x, y, z )] : 0;
}

// Whether a point in section units is in the cells b3VoxelCellAt reaches; false for NaN too
static inline bool b3VoxelInReach( b3Vec3 q )
{
	return q.x >= -16.0f && q.x < 32.0f && q.y >= -16.0f && q.y < 32.0f && q.z >= -16.0f && q.z < 32.0f;
}

static inline b3VoxelRect b3BoxFaceRect( const b3VoxelBox* box, int axis )
{
	int u = ( axis + 1 ) % 3;
	int v = ( axis + 2 ) % 3;
	return (b3VoxelRect){ b3VoxelAxis( box->lower, u ), b3VoxelAxis( box->lower, v ), b3VoxelAxis( box->upper, u ),
						  b3VoxelAxis( box->upper, v ) };
}

// The plane of a box face in cell coordinates: d = 2 * axis + (1 if the face points along +axis)
static inline float b3BoxFacePlane( const b3VoxelBox* box, int d )
{
	return ( d & 1 ) ? b3VoxelAxis( box->upper, d >> 1 ) : b3VoxelAxis( box->lower, d >> 1 );
}

static inline bool b3IsBoundaryPlane( float w, int d )
{
	return ( d & 1 ) ? w >= 1.0f - B3_VOXEL_EPSILON : w <= B3_VOXEL_EPSILON;
}

// r minus s, up to four rectangles: full height strips left and right, then bottom and top between.
static int b3SubtractRect( b3VoxelRect r, b3VoxelRect s, b3VoxelRect* out )
{
	const float e = B3_VOXEL_EPSILON;
	if ( s.u0 >= r.u1 - e || s.u1 <= r.u0 + e || s.v0 >= r.v1 - e || s.v1 <= r.v0 + e )
	{
		out[0] = r;
		return 1;
	}

	int count = 0;
	if ( s.u0 > r.u0 + e )
	{
		out[count++] = (b3VoxelRect){ r.u0, r.v0, s.u0, r.v1 };
	}

	if ( s.u1 < r.u1 - e )
	{
		out[count++] = (b3VoxelRect){ s.u1, r.v0, r.u1, r.v1 };
	}

	float u0 = b3MaxFloat( r.u0, s.u0 );
	float u1 = b3MinFloat( r.u1, s.u1 );
	if ( s.v0 > r.v0 + e )
	{
		out[count++] = (b3VoxelRect){ u0, r.v0, u1, s.v0 };
	}

	if ( s.v1 < r.v1 - e )
	{
		out[count++] = (b3VoxelRect){ u0, s.v1, u1, r.v1 };
	}

	return count;
}

// What of face no rectangle of subtract covers. If it takes more than B3_VOXEL_MAX_RECTS pieces the
// whole face is returned: a possible ghost contact is better than a hole.
static int b3SubtractRects( b3VoxelRect face, const b3VoxelRect* subtract, int subtractCount, b3VoxelRect* out )
{
	b3VoxelRect buffers[2][4 * B3_VOXEL_MAX_RECTS];
	b3VoxelRect* current = buffers[0];
	b3VoxelRect* next = buffers[1];
	current[0] = face;
	int count = 1;

	for ( int i = 0; i < subtractCount && count > 0; ++i )
	{
		int nextCount = 0;
		for ( int j = 0; j < count; ++j )
		{
			if ( nextCount + 4 > 4 * B3_VOXEL_MAX_RECTS )
			{
				nextCount = -1;
				break;
			}

			nextCount += b3SubtractRect( current[j], subtract[i], next + nextCount );
		}

		if ( nextCount < 0 )
		{
			count = -1;
			break;
		}

		b3VoxelRect* swap = current;
		current = next;
		next = swap;
		count = nextCount;
	}

	if ( count < 0 || count > B3_VOXEL_MAX_RECTS )
	{
		if ( s_warnedRects == false )
		{
			b3Log( "WARNING: voxel face split into more than %d rectangles, treated as fully exposed", B3_VOXEL_MAX_RECTS );
			s_warnedRects = true;
		}

		out[0] = face;
		return 1;
	}

	memcpy( out, current, count * sizeof( b3VoxelRect ) );
	return count;
}

// The exposed part of face d of box k of the collider in the cell at (x, y, z), relative to the section.
static int b3ComputeExposure( const b3VoxelSection* section, int x, int y, int z, const b3VoxelCollider* collider, int k, int d,
							  b3VoxelRect* out )
{
	const b3VoxelGrid* grid = section->grid;
	const b3VoxelBox* box = grid->boxes.data + collider->boxStart + k;
	float w = b3BoxFacePlane( box, d );

	if ( b3IsBoundaryPlane( w, d ) == false )
	{
		// Inside the cell only boxes of the same collider can touch it
		b3VoxelRange range = grid->selfRanges.data[collider->selfStart + 6 * k + d];
		memcpy( out, grid->rects.data + range.start, range.count * sizeof( b3VoxelRect ) );
		return range.count;
	}

	int axis = d >> 1;
	int step = ( d & 1 ) ? 1 : -1;
	uint16_t neighborId = b3VoxelCellAt( section, x + ( axis == 0 ? step : 0 ), y + ( axis == 1 ? step : 0 ),
										 z + ( axis == 2 ? step : 0 ) );
	b3VoxelRect face = b3BoxFaceRect( box, axis );
	if ( neighborId == 0 )
	{
		out[0] = face;
		return 1;
	}

	const b3VoxelCollider* neighbor = grid->colliders.data + neighborId;
	int opposite = d ^ 1;
	if ( neighbor->fullFaces & ( 1 << opposite ) )
	{
		return 0;
	}

	b3VoxelRange footprint = neighbor->footprints[opposite];
	if ( footprint.count == 0 )
	{
		out[0] = face;
		return 1;
	}

	return b3SubtractRects( face, grid->rects.data + footprint.start, footprint.count, out );
}

typedef struct b3VoxelInterval
{
	float lower, upper;
} b3VoxelInterval;

// Coverage intervals kept per rectangle side; more than this and the side counts as not flat anywhere
#define B3_VOXEL_MAX_INTERVALS 64

// Where along this side of rect does the plane carry on as exposed surface facing the same way, right across
// the side? side: 0 the u0 side, 1 the u1 side, 2 the v0 side, 3 the v1 side. Writes the stretches, merged and
// sorted, clipped to the side, and returns how many.
static int b3SideCoverage( const b3VoxelSection* section, int x, int y, int z, int d, float w, b3VoxelRect rect, int side,
						   b3VoxelInterval* out )
{
	const b3VoxelGrid* grid = section->grid;
	const float e = B3_VOXEL_EPSILON;
	int axis = d >> 1;
	bool constantU = side < 2;
	int acrossAxis = constantU ? ( axis + 1 ) % 3 : ( axis + 2 ) % 3;
	bool positive = ( side & 1 ) != 0;
	float line = side == 0 ? rect.u0 : ( side == 1 ? rect.u1 : ( side == 2 ? rect.v0 : rect.v1 ) );
	float lower = constantU ? rect.v0 : rect.u0;
	float upper = constantU ? rect.v1 : rect.u1;

	int cx = x, cy = y, cz = z;
	float acrossLine = line;
	bool inside = positive ? line < 1.0f - e : line > e;
	if ( inside == false )
	{
		int step = positive ? 1 : -1;
		cx += acrossAxis == 0 ? step : 0;
		cy += acrossAxis == 1 ? step : 0;
		cz += acrossAxis == 2 ? step : 0;
		acrossLine = positive ? 0.0f : 1.0f;
	}

	uint16_t id = b3VoxelCellAt( section, cx, cy, cz );
	if ( id == 0 )
	{
		return 0;
	}

	const b3VoxelCollider* collider = grid->colliders.data + id;
	b3VoxelInterval raw[B3_VOXEL_MAX_INTERVALS];
	int rawCount = 0;
	b3VoxelRect rects[B3_VOXEL_MAX_RECTS];

	for ( int k = 0; k < collider->boxCount; ++k )
	{
		const b3VoxelBox* box = grid->boxes.data + collider->boxStart + k;
		if ( b3AbsFloat( b3BoxFacePlane( box, d ) - w ) > e )
		{
			continue;
		}

		int rectCount = b3ComputeExposure( section, cx, cy, cz, collider, k, d, rects );
		for ( int i = 0; i < rectCount; ++i )
		{
			// Does r cover the strip just across the line? Starting on it, or reaching over it (a rectangle
			// that the line cuts through, the other piece of a split face)
			b3VoxelRect r = rects[i];
			float r0 = constantU ? r.u0 : r.v0;
			float r1 = constantU ? r.u1 : r.v1;
			bool across = positive ? ( r0 <= acrossLine + e && r1 > acrossLine + e ) : ( r1 >= acrossLine - e && r0 < acrossLine - e );
			if ( across == false )
			{
				continue;
			}

			float a = b3MaxFloat( lower, constantU ? r.v0 : r.u0 );
			float b = b3MinFloat( upper, constantU ? r.v1 : r.u1 );
			if ( b > a + e )
			{
				if ( rawCount == B3_VOXEL_MAX_INTERVALS )
				{
					return 0;
				}
				raw[rawCount++] = (b3VoxelInterval){ a, b };
			}
		}
	}

	// Insertion sort, there are few
	for ( int i = 1; i < rawCount; ++i )
	{
		b3VoxelInterval value = raw[i];
		int j = i - 1;
		while ( j >= 0 && raw[j].lower > value.lower )
		{
			raw[j + 1] = raw[j];
			j -= 1;
		}
		raw[j + 1] = value;
	}

	int count = 0;
	for ( int i = 0; i < rawCount; ++i )
	{
		if ( count > 0 && raw[i].lower <= out[count - 1].upper + e )
		{
			out[count - 1].upper = b3MaxFloat( out[count - 1].upper, raw[i].upper );
		}
		else
		{
			out[count++] = raw[i];
		}
	}
	return count;
}

// Is [a, b] inside one of the merged intervals?
static bool b3IsCovered( const b3VoxelInterval* intervals, int count, float a, float b )
{
	for ( int i = 0; i < count; ++i )
	{
		if ( intervals[i].lower <= a + B3_VOXEL_EPSILON && intervals[i].upper >= b - B3_VOXEL_EPSILON )
		{
			return true;
		}
	}
	return false;
}

// Adds the ends of the intervals strictly inside (a, b) to cuts, keeping them sorted and unique. False if full.
static bool b3AddCuts( float* cuts, int* cutCount, int capacity, const b3VoxelInterval* intervals, int count, float a, float b )
{
	for ( int i = 0; i < count; ++i )
	{
		float ends[2] = { intervals[i].lower, intervals[i].upper };
		for ( int j = 0; j < 2; ++j )
		{
			float c = ends[j];
			if ( c <= a + B3_VOXEL_EPSILON || c >= b - B3_VOXEL_EPSILON )
			{
				continue;
			}

			int at = 0;
			while ( at < *cutCount && cuts[at] < c - B3_VOXEL_EPSILON )
			{
				at += 1;
			}
			if ( at < *cutCount && b3AbsFloat( cuts[at] - c ) <= B3_VOXEL_EPSILON )
			{
				continue;
			}
			if ( *cutCount == capacity )
			{
				return false;
			}
			memmove( cuts + at + 1, cuts + at, ( *cutCount - at ) * sizeof( float ) );
			cuts[at] = c;
			*cutCount += 1;
		}
	}
	return true;
}

static inline b3Vec3 b3VoxelFacePoint( int x, int y, int z, int axis, float u, float v, float w )
{
	b3Vec3 p = { (float)x, (float)y, (float)z };
	int uAxis = ( axis + 1 ) % 3;
	int vAxis = ( axis + 2 ) % 3;
	b3VoxelSetAxis( &p, axis, b3VoxelAxis( p, axis ) + w );
	b3VoxelSetAxis( &p, uAxis, b3VoxelAxis( p, uAxis ) + u );
	b3VoxelSetAxis( &p, vAxis, b3VoxelAxis( p, vAxis ) + v );
	return p;
}

static inline bool b3VoxelOverlaps( b3Vec3 lower, b3Vec3 upper, b3AABB bounds )
{
	return lower.x <= bounds.upperBound.x && upper.x >= bounds.lowerBound.x && lower.y <= bounds.upperBound.y &&
		   upper.y >= bounds.lowerBound.y && lower.z <= bounds.upperBound.z && upper.z >= bounds.lowerBound.z;
}

// Called for every exposed rectangle overlapping the bounds, in feature key order, with which of its sides
// (u0, u1, v0, v1) are flat when the query asked for them, NULL otherwise. Return false to stop.
typedef bool b3VoxelRectFcn( const b3VoxelSection* section, int x, int y, int z, int k, int d, int r, float w, b3VoxelRect rect,
							 const bool* flat, void* context );

#define B3_VOXEL_MAX_CUTS 16

// The most pieces one exposed rectangle is cut into; piece numbers are rect * this + piece, the same whatever
// part of the face a query covers
#define B3_VOXEL_MAX_PIECES 16

// An exposed rectangle cut where the flatness of its sides changes, so every piece's side is flat all along or
// not at all: a stone top next to a stair's upper half is flat where the stair continues it and a real edge
// where the stair drops to its tread. Only pieces overlapping bounds are passed on, numbered as if all were, so the
// numbers do not depend on the query. False to stop.
static bool b3SplitRect( const b3VoxelSection* section, int x, int y, int z, int k, int d, float w, b3VoxelRect rect, int r,
						 b3AABB bounds, b3VoxelRectFcn* fcn, void* context )
{
	int number = r * B3_VOXEL_MAX_PIECES;
	b3VoxelInterval coverage[4][B3_VOXEL_MAX_INTERVALS];
	int coverageCount[4];
	for ( int side = 0; side < 4; ++side )
	{
		coverageCount[side] = b3SideCoverage( section, x, y, z, d, w, rect, side, coverage[side] );
	}

	// Cuts across v come from the u sides, cuts across u from the v sides
	float vCuts[B3_VOXEL_MAX_CUTS + 2], uCuts[B3_VOXEL_MAX_CUTS + 2];
	int vCount = 0, uCount = 0;
	bool fits = b3AddCuts( vCuts, &vCount, B3_VOXEL_MAX_CUTS, coverage[0], coverageCount[0], rect.v0, rect.v1 ) &&
				b3AddCuts( vCuts, &vCount, B3_VOXEL_MAX_CUTS, coverage[1], coverageCount[1], rect.v0, rect.v1 ) &&
				b3AddCuts( uCuts, &uCount, B3_VOXEL_MAX_CUTS, coverage[2], coverageCount[2], rect.u0, rect.u1 ) &&
				b3AddCuts( uCuts, &uCount, B3_VOXEL_MAX_CUTS, coverage[3], coverageCount[3], rect.u0, rect.u1 );
	if ( fits == false || ( vCount + 1 ) * ( uCount + 1 ) > B3_VOXEL_MAX_PIECES )
	{
		// Too many pieces: one rectangle, a side flat only if it is flat all along (may leave a ghost bump)
		bool flat[4] = {
			b3IsCovered( coverage[0], coverageCount[0], rect.v0, rect.v1 ),
			b3IsCovered( coverage[1], coverageCount[1], rect.v0, rect.v1 ),
			b3IsCovered( coverage[2], coverageCount[2], rect.u0, rect.u1 ),
			b3IsCovered( coverage[3], coverageCount[3], rect.u0, rect.u1 ),
		};
		return fcn( section, x, y, z, k, d, number, w, rect, flat, context );
	}

	// Bounds of the pieces: the rectangle's own sides with the cuts between
	float vs[B3_VOXEL_MAX_CUTS + 2], us[B3_VOXEL_MAX_CUTS + 2];
	vs[0] = rect.v0;
	memcpy( vs + 1, vCuts, vCount * sizeof( float ) );
	vs[vCount + 1] = rect.v1;
	us[0] = rect.u0;
	memcpy( us + 1, uCuts, uCount * sizeof( float ) );
	us[uCount + 1] = rect.u1;

	for ( int i = 0; i <= vCount; ++i )
	{
		for ( int j = 0; j <= uCount; ++j )
		{
			b3VoxelRect piece = { us[j], vs[i], us[j + 1], vs[i + 1] };
			b3Vec3 pieceLower = b3VoxelFacePoint( x, y, z, d >> 1, piece.u0, piece.v0, w );
			b3Vec3 pieceUpper = b3VoxelFacePoint( x, y, z, d >> 1, piece.u1, piece.v1, w );
			if ( b3VoxelOverlaps( pieceLower, pieceUpper, bounds ) == false )
			{
				// Not wanted, and not taking room in a capped candidate list
				number += 1;
				continue;
			}

			// A side made by a cut has the same face carrying on past it
			bool flat[4] = {
				j > 0 || b3IsCovered( coverage[0], coverageCount[0], piece.v0, piece.v1 ),
				j < uCount || b3IsCovered( coverage[1], coverageCount[1], piece.v0, piece.v1 ),
				i > 0 || b3IsCovered( coverage[2], coverageCount[2], piece.u0, piece.u1 ),
				i < vCount || b3IsCovered( coverage[3], coverageCount[3], piece.u0, piece.u1 ),
			};
			if ( fcn( section, x, y, z, k, d, number++, w, piece, flat, context ) == false )
			{
				return false;
			}
		}
	}
	return true;
}

// split: work out side flatness and cut rectangles where it changes (contacts, debug); queries only need the
// faces.
static void b3QueryVoxelRects( const b3VoxelSection* section, b3AABB bounds, bool split, b3VoxelRectFcn* fcn, void* context )
{
	int x0 = b3MaxInt( 0, b3VoxelFloor( bounds.lowerBound.x ) );
	int y0 = b3MaxInt( 0, b3VoxelFloor( bounds.lowerBound.y ) );
	int z0 = b3MaxInt( 0, b3VoxelFloor( bounds.lowerBound.z ) );
	int x1 = b3MinInt( 15, b3VoxelFloor( bounds.upperBound.x ) );
	int y1 = b3MinInt( 15, b3VoxelFloor( bounds.upperBound.y ) );
	int z1 = b3MinInt( 15, b3VoxelFloor( bounds.upperBound.z ) );

	const b3VoxelGrid* grid = section->grid;
	b3VoxelRect rects[B3_VOXEL_MAX_RECTS];

	// y, z, x matches the cell index order, so keys come out ascending
	for ( int y = y0; y <= y1; ++y )
	{
		for ( int z = z0; z <= z1; ++z )
		{
			for ( int x = x0; x <= x1; ++x )
			{
				uint16_t id = section->cells[b3VoxelCellIndex( x, y, z )];
				if ( id == 0 )
				{
					continue;
				}

				const b3VoxelCollider* collider = grid->colliders.data + id;
				b3Vec3 cell = { (float)x, (float)y, (float)z };
				for ( int k = 0; k < collider->boxCount; ++k )
				{
					const b3VoxelBox* box = grid->boxes.data + collider->boxStart + k;
					b3Vec3 lower = b3Add( cell, box->lower );
					b3Vec3 upper = b3Add( cell, box->upper );
					if ( b3VoxelOverlaps( lower, upper, bounds ) == false )
					{
						continue;
					}

					for ( int d = 0; d < 6; ++d )
					{
						int axis = d >> 1;
						float w = b3BoxFacePlane( box, d );
						float plane = b3VoxelAxis( cell, axis ) + w;
						if ( plane < b3VoxelAxis( bounds.lowerBound, axis ) || plane > b3VoxelAxis( bounds.upperBound, axis ) )
						{
							continue;
						}

						int rectCount = b3ComputeExposure( section, x, y, z, collider, k, d, rects );
						for ( int r = 0; r < rectCount; ++r )
						{
							b3Vec3 rectLower = b3VoxelFacePoint( x, y, z, axis, rects[r].u0, rects[r].v0, w );
							b3Vec3 rectUpper = b3VoxelFacePoint( x, y, z, axis, rects[r].u1, rects[r].v1, w );
							if ( b3VoxelOverlaps( rectLower, rectUpper, bounds ) == false )
							{
								continue;
							}

							bool more = split ? b3SplitRect( section, x, y, z, k, d, w, rects[r], r, bounds, fcn, context )
											  : fcn( section, x, y, z, k, d, r * B3_VOXEL_MAX_PIECES, w, rects[r], NULL, context );
							if ( more == false )
							{
								return;
							}
						}
					}
				}
			}
		}
	}
}

// The two triangles of an exposed rectangle, wound so the normal points out of the box. Edge i of a
// triangle runs from vertex i to vertex i + 1. sides[t][e] is the rectangle side under edge e of triangle
// t, -1 for the diagonal.
static void b3MakeRectTriangles( int x, int y, int z, int d, float w, b3VoxelRect rect, b3Vec3 out[2][3], int sides[2][3] )
{
	int axis = d >> 1;
	b3Vec3 p00 = b3VoxelFacePoint( x, y, z, axis, rect.u0, rect.v0, w );
	b3Vec3 p10 = b3VoxelFacePoint( x, y, z, axis, rect.u1, rect.v0, w );
	b3Vec3 p11 = b3VoxelFacePoint( x, y, z, axis, rect.u1, rect.v1, w );
	b3Vec3 p01 = b3VoxelFacePoint( x, y, z, axis, rect.u0, rect.v1, w );

	if ( d & 1 )
	{
		// u x v = +axis
		out[0][0] = p00, out[0][1] = p10, out[0][2] = p11;
		sides[0][0] = 2, sides[0][1] = 1, sides[0][2] = -1;
		out[1][0] = p00, out[1][1] = p11, out[1][2] = p01;
		sides[1][0] = -1, sides[1][1] = 3, sides[1][2] = 0;
	}
	else
	{
		out[0][0] = p00, out[0][1] = p11, out[0][2] = p10;
		sides[0][0] = -1, sides[0][1] = 1, sides[0][2] = 2;
		out[1][0] = p00, out[1][1] = p01, out[1][2] = p11;
		sides[1][0] = 0, sides[1][1] = 3, sides[1][2] = -1;
	}
}

static const int b3_voxelFlatEdges[3] = { b3_flatEdge1, b3_flatEdge2, b3_flatEdge3 };

// How far off an edge or a vertex its surroundings are looked at, in cells
#define B3_VOXEL_NEIGHBOR_PROBE 1.0e-4f

// Whether a box covers any stretch of the axis aligned segment from a to b moved by offset. The segment is the side of
// a piece of one cell's face, so it stays in one cell.
static bool b3VoxelSolidAlong( const b3VoxelSection* section, b3Vec3 a, b3Vec3 b, b3Vec3 offset )
{
	b3Vec3 mid = b3Add( b3Lerp( a, b, 0.5f ), offset );
	if ( b3VoxelInReach( mid ) == false )
	{
		return false;
	}

	int x = b3VoxelFloor( mid.x ), y = b3VoxelFloor( mid.y ), z = b3VoxelFloor( mid.z );
	uint16_t id = b3VoxelCellAt( section, x, y, z );
	if ( id == 0 )
	{
		return false;
	}

	b3Vec3 cell = { (float)x, (float)y, (float)z };
	b3Vec3 d = b3Abs( b3Sub( b, a ) );
	int along = d.x >= d.y && d.x >= d.z ? 0 : ( d.y >= d.z ? 1 : 2 );
	float lower = b3MinFloat( b3VoxelAxis( a, along ), b3VoxelAxis( b, along ) ) - b3VoxelAxis( cell, along );
	float upper = b3MaxFloat( b3VoxelAxis( a, along ), b3VoxelAxis( b, along ) ) - b3VoxelAxis( cell, along );
	b3Vec3 local = b3Sub( mid, cell );

	const b3VoxelGrid* grid = section->grid;
	const b3VoxelCollider* collider = grid->colliders.data + id;
	for ( int k = 0; k < collider->boxCount; ++k )
	{
		const b3VoxelBox* box = grid->boxes.data + collider->boxStart + k;
		bool across = true;
		for ( int axis = 0; axis < 3; ++axis )
		{
			float p = b3VoxelAxis( local, axis );
			if ( axis != along && ( p < b3VoxelAxis( box->lower, axis ) || p > b3VoxelAxis( box->upper, axis ) ) )
			{
				across = false;
			}
		}

		float overlap = b3MinFloat( upper, b3VoxelAxis( box->upper, along ) ) -
						b3MaxFloat( lower, b3VoxelAxis( box->lower, along ) );
		if ( across && overlap > B3_VOXEL_EPSILON )
		{
			return true;
		}
	}

	return false;
}

// The outward normal of the surface across the edge from a to b of a face with this normal. A wall rising along any
// of the edge makes it concave: the faces own every normal there.
static b3Vec3 b3VoxelNeighborNormal( const b3VoxelSection* section, b3Vec3 a, b3Vec3 b, b3Vec3 normal )
{
	b3Vec3 outward = b3Normalize( b3Cross( b3Sub( b, a ), normal ) );
	if ( b3VoxelSolidAlong( section, a, b, b3MulSV( B3_VOXEL_NEIGHBOR_PROBE, b3Add( outward, normal ) ) ) )
	{
		return b3Neg( outward );
	}

	b3Vec3 across = b3MulAdd( b3Lerp( a, b, 0.5f ), B3_VOXEL_NEIGHBOR_PROBE, outward );

	if ( b3VoxelSolidAt( section, b3MulSub( across, B3_VOXEL_NEIGHBOR_PROBE, normal ) ) )
	{
		// The face carries on
		return normal;
	}

	// The solid drops away
	return outward;
}

static uint8_t b3VoxelVertexOctants( const b3VoxelSection* section, b3Vec3 vertex )
{
	uint8_t octants = 0;
	for ( int octant = 0; octant < 8; ++octant )
	{
		b3Vec3 probe = {
			vertex.x + ( ( octant & 1 ) ? B3_VOXEL_NEIGHBOR_PROBE : -B3_VOXEL_NEIGHBOR_PROBE ),
			vertex.y + ( ( octant & 2 ) ? B3_VOXEL_NEIGHBOR_PROBE : -B3_VOXEL_NEIGHBOR_PROBE ),
			vertex.z + ( ( octant & 4 ) ? B3_VOXEL_NEIGHBOR_PROBE : -B3_VOXEL_NEIGHBOR_PROBE ),
		};
		if ( b3VoxelSolidAt( section, probe ) )
		{
			octants |= (uint8_t)( 1 << octant );
		}
	}
	return octants;
}

typedef struct b3VoxelCollectContext
{
	b3Arena* arena;
	int* keys;
	b3VoxelTriangle* triangles;
	int capacity;
	int count;
} b3VoxelCollectContext;

static bool b3CollectRectFcn( const b3VoxelSection* section, int x, int y, int z, int k, int d, int r, float w, b3VoxelRect rect,
							  const bool* flat, void* context )
{
	B3_UNUSED( flat );
	b3VoxelCollectContext* collect = context;
	if ( collect->count + 2 > collect->capacity )
	{
		int capacity = 2 * collect->capacity;
		int* keys = b3Bump( collect->arena, capacity * (int)sizeof( int ) );
		b3VoxelTriangle* triangles = b3Bump( collect->arena, capacity * (int)sizeof( b3VoxelTriangle ) );
		memcpy( keys, collect->keys, collect->count * sizeof( int ) );
		memcpy( triangles, collect->triangles, collect->count * sizeof( b3VoxelTriangle ) );
		collect->keys = keys;
		collect->triangles = triangles;
		collect->capacity = capacity;
	}

	b3Vec3 vertices[2][3];
	int sides[2][3];
	b3MakeRectTriangles( x, y, z, d, w, rect, vertices, sides );

	// The rectangle's four sides and corners are shared by its two triangles
	int axis = d >> 1;
	b3Vec3 normal = b3Vec3_zero;
	b3VoxelSetAxis( &normal, axis, ( d & 1 ) ? 1.0f : -1.0f );
	b3Vec3 sideNormals[4];
	bool sideDone[4] = { false, false, false, false };

	int cell = b3VoxelCellIndex( x, y, z );
	for ( int t = 0; t < 2; ++t )
	{
		b3VoxelTriangle* triangle = collect->triangles + collect->count;
		for ( int e = 0; e < 3; ++e )
		{
			b3Vec3 a = vertices[t][e], b = vertices[t][( e + 1 ) % 3];
			triangle->vertices[e] = a;
			triangle->vertexOctants[e] = b3VoxelVertexOctants( section, a );

			int side = sides[t][e];
			if ( side < 0 )
			{
				// The diagonal: the other triangle of the rectangle
				triangle->neighborNormals[e] = normal;
				continue;
			}

			if ( sideDone[side] == false )
			{
				sideNormals[side] = b3VoxelNeighborNormal( section, a, b, normal );
				sideDone[side] = true;
			}
			triangle->neighborNormals[e] = sideNormals[side];
		}

		collect->keys[collect->count] = B3_VOXEL_KEY( cell, k, d, r, t );
		collect->count += 1;
	}

	return true;
}

#define B3_VOXEL_INITIAL_TRIANGLE_CAPACITY 64

int b3CollectVoxelContactTriangles( const b3VoxelSection* section, b3AABB localBounds, b3Arena* arena, int** keys,
									b3VoxelTriangle** triangles )
{
	b3VoxelCollectContext context = {
		.arena = arena,
		.keys = b3Bump( arena, B3_VOXEL_INITIAL_TRIANGLE_CAPACITY * (int)sizeof( int ) ),
		.triangles = b3Bump( arena, B3_VOXEL_INITIAL_TRIANGLE_CAPACITY * (int)sizeof( b3VoxelTriangle ) ),
		.capacity = B3_VOXEL_INITIAL_TRIANGLE_CAPACITY,
		.count = 0,
	};
	b3QueryVoxelRects( section, localBounds, true, b3CollectRectFcn, &context );

	*keys = context.keys;
	*triangles = context.triangles;
	return context.count;
}

typedef struct b3VoxelDebugContext
{
	float* vertices;
	uint8_t* flags;
	int capacity;
	int count;
} b3VoxelDebugContext;

static bool b3DebugRectFcn( const b3VoxelSection* section, int x, int y, int z, int k, int d, int r, float w, b3VoxelRect rect,
							const bool* flat, void* context )
{
	B3_UNUSED( section, k, r );
	b3VoxelDebugContext* debug = context;

	b3Vec3 vertices[2][3];
	int sides[2][3];
	b3MakeRectTriangles( x, y, z, d, w, rect, vertices, sides );
	for ( int t = 0; t < 2; ++t )
	{
		if ( debug->count < debug->capacity )
		{
			float* v = debug->vertices + 9 * debug->count;
			int flags = 0;
			for ( int e = 0; e < 3; ++e )
			{
				v[3 * e + 0] = vertices[t][e].x;
				v[3 * e + 1] = vertices[t][e].y;
				v[3 * e + 2] = vertices[t][e].z;
				int side = sides[t][e];
				if ( side < 0 || flat[side] )
				{
					flags |= b3_voxelFlatEdges[e];
				}
			}
			debug->flags[debug->count] = (uint8_t)flags;
		}
		debug->count += 1;
	}
	return true;
}

int b3VoxelGrid_CollectTriangles( const b3VoxelGrid* grid, int sectionX, int sectionY, int sectionZ, b3AABB localBounds,
								  float* vertices, uint8_t* flags, int capacity )
{
	const b3VoxelSection* section = b3FindSection( grid, sectionX, sectionY, sectionZ );
	if ( section == NULL )
	{
		return 0;
	}

	b3VoxelDebugContext context = { vertices, flags, capacity, 0 };
	b3QueryVoxelRects( section, localBounds, true, b3DebugRectFcn, &context );
	return context.count;
}

typedef struct b3VoxelQueryContext
{
	b3MeshQueryFcn* fcn;
	void* context;
} b3VoxelQueryContext;

static bool b3QueryRectFcn( const b3VoxelSection* section, int x, int y, int z, int k, int d, int r, float w, b3VoxelRect rect,
							const bool* flat, void* context )
{
	B3_UNUSED( section, flat );
	b3VoxelQueryContext* query = context;
	b3Vec3 vertices[2][3];
	int sides[2][3];
	b3MakeRectTriangles( x, y, z, d, w, rect, vertices, sides );

	int cell = b3VoxelCellIndex( x, y, z );
	for ( int t = 0; t < 2; ++t )
	{
		if ( query->fcn( vertices[t][0], vertices[t][1], vertices[t][2], B3_VOXEL_KEY( cell, k, d, r, t ), query->context ) ==
			 false )
		{
			return false;
		}
	}

	return true;
}

void b3QueryVoxel( const b3VoxelSection* section, b3AABB localBounds, b3MeshQueryFcn* fcn, void* context )
{
	b3VoxelQueryContext query = { fcn, context };
	b3QueryVoxelRects( section, localBounds, false, b3QueryRectFcn, &query );
}

bool b3VoxelSolidAt( const b3VoxelSection* section, b3Vec3 q )
{
	if ( b3VoxelInReach( q ) == false )
	{
		return false;
	}

	int x = b3VoxelFloor( q.x ), y = b3VoxelFloor( q.y ), z = b3VoxelFloor( q.z );
	uint16_t id = b3VoxelCellAt( section, x, y, z );
	if ( id == 0 )
	{
		return false;
	}

	const b3VoxelGrid* grid = section->grid;
	const b3VoxelCollider* collider = grid->colliders.data + id;
	b3Vec3 local = { q.x - (float)x, q.y - (float)y, q.z - (float)z };
	for ( int k = 0; k < collider->boxCount; ++k )
	{
		const b3VoxelBox* box = grid->boxes.data + collider->boxStart + k;
		if ( local.x >= box->lower.x && local.x <= box->upper.x && local.y >= box->lower.y && local.y <= box->upper.y &&
			 local.z >= box->lower.z && local.z <= box->upper.z )
		{
			return true;
		}
	}

	return false;
}

// How far past a seam, in cells, its other side is looked at
#define B3_VOXEL_SEAM_PROBE 1.0e-3f

// A ray lying on a box face along an axis it does not move on runs along that face, which is no hit — unless what is
// across the face is solid as well: the seam between two solid boxes is no face, and a ray straight down onto a floor
// at a whole-numbered coordinate runs between two of its blocks. Asked just inside the box the ray enters at t0 and
// just across each seam, and across both where it runs along an edge.
static bool b3RunsAlongAFace( const b3VoxelSection* section, b3Vec3 origin, b3Vec3 translation, float t0, const int seam[3] )
{
	b3Vec3 inside = b3MulAdd( origin, t0 + B3_VOXEL_SEAM_PROBE / b3Length( translation ), translation );
	int axes[3];
	int count = 0;
	for ( int axis = 0; axis < 3; ++axis )
	{
		if ( seam[axis] != 0 )
		{
			axes[count++] = axis;
		}
	}

	for ( int across = 1; across < ( 1 << count ); ++across )
	{
		b3Vec3 probe = inside;
		for ( int i = 0; i < count; ++i )
		{
			if ( across & ( 1 << i ) )
			{
				int axis = axes[i];
				b3VoxelSetAxis( &probe, axis, b3VoxelAxis( probe, axis ) + (float)seam[axis] * B3_VOXEL_SEAM_PROBE );
			}
		}

		if ( b3VoxelSolidAt( section, probe ) == false )
		{
			return true;
		}
	}

	return false;
}

// Ray against the boxes, walking the cells along the ray. A box the ray starts inside or on is passed
// through: Box3D's closest ray drops a hit at fraction 0 by dropping the whole shape, and a whole section is
// one shape, so a ray starting on a block top would otherwise miss every block of the section below it. A
// ray skimming along a face does not hit it; one along a seam between solid boxes does (b3RunsAlongAFace).
b3CastOutput b3RayCastVoxel( const b3VoxelSection* section, const b3RayCastInput* input )
{
	b3CastOutput output = { 0 };
	b3Vec3 origin = input->origin;
	b3Vec3 translation = input->translation;

	// Clip to the section
	float tEnter = 0.0f;
	float tLeave = input->maxFraction;
	for ( int axis = 0; axis < 3; ++axis )
	{
		float o = b3VoxelAxis( origin, axis );
		float d = b3VoxelAxis( translation, axis );
		if ( b3AbsFloat( d ) < FLT_EPSILON )
		{
			if ( o < 0.0f || o > 16.0f )
			{
				return output;
			}
			continue;
		}

		float ta = ( 0.0f - o ) / d;
		float tb = ( 16.0f - o ) / d;
		tEnter = b3MaxFloat( tEnter, b3MinFloat( ta, tb ) );
		tLeave = b3MinFloat( tLeave, b3MaxFloat( ta, tb ) );
	}

	if ( tEnter > tLeave )
	{
		return output;
	}

	b3Vec3 start = b3MulAdd( origin, tEnter, translation );
	int cell[3] = {
		b3ClampInt( b3VoxelFloor( start.x ), 0, 15 ),
		b3ClampInt( b3VoxelFloor( start.y ), 0, 15 ),
		b3ClampInt( b3VoxelFloor( start.z ), 0, 15 ),
	};

	int step[3];
	float tMax[3], tDelta[3];
	for ( int axis = 0; axis < 3; ++axis )
	{
		float d = b3VoxelAxis( translation, axis );
		float o = b3VoxelAxis( origin, axis );
		if ( d > FLT_EPSILON )
		{
			step[axis] = 1;
			tDelta[axis] = 1.0f / d;
			tMax[axis] = ( (float)( cell[axis] + 1 ) - o ) / d;
		}
		else if ( d < -FLT_EPSILON )
		{
			step[axis] = -1;
			tDelta[axis] = -1.0f / d;
			tMax[axis] = ( (float)cell[axis] - o ) / d;
		}
		else
		{
			step[axis] = 0;
			tDelta[axis] = FLT_MAX;
			tMax[axis] = FLT_MAX;
		}
	}

	const b3VoxelGrid* grid = section->grid;
	float t = tEnter;
	while ( t <= tLeave )
	{
		int index = b3VoxelCellIndex( cell[0], cell[1], cell[2] );
		uint16_t id = section->cells[index];
		if ( id != 0 )
		{
			const b3VoxelCollider* collider = grid->colliders.data + id;
			float best = FLT_MAX;
			int bestBox = -1, bestFace = 0;
			for ( int k = 0; k < collider->boxCount; ++k )
			{
				const b3VoxelBox* box = grid->boxes.data + collider->boxStart + k;
				float t0 = -FLT_MAX, t1 = FLT_MAX;
				int face = 0;
				bool miss = false;
				int seam[3] = { 0, 0, 0 };
				for ( int axis = 0; axis < 3 && miss == false; ++axis )
				{
					float o = b3VoxelAxis( origin, axis );
					float d = b3VoxelAxis( translation, axis );
					float lower = (float)cell[axis] + b3VoxelAxis( box->lower, axis );
					float upper = (float)cell[axis] + b3VoxelAxis( box->upper, axis );
					if ( b3AbsFloat( d ) < FLT_EPSILON )
					{
						miss = o < lower || o > upper;
						seam[axis] = o == lower ? -1 : ( o == upper ? 1 : 0 );
						continue;
					}

					float ta = ( lower - o ) / d;
					float tb = ( upper - o ) / d;
					// Entering through the lower side means hitting the face pointing down the axis
					int enterFace = 2 * axis + ( ta < tb ? 0 : 1 );
					if ( ta > tb )
					{
						float swap = ta;
						ta = tb;
						tb = swap;
					}

					if ( ta > t0 )
					{
						t0 = ta;
						face = enterFace;
					}
					t1 = b3MinFloat( t1, tb );
					miss = t0 > t1;
				}

				// Started inside or on the box: pass through it
				if ( miss || t0 <= 0.0f || t0 > input->maxFraction )
				{
					continue;
				}

				if ( ( seam[0] | seam[1] | seam[2] ) != 0 && b3RunsAlongAFace( section, origin, translation, t0, seam ) )
				{
					continue;
				}

				if ( t0 < best )
				{
					best = t0;
					bestBox = k;
					bestFace = face;
				}
			}

			if ( bestBox >= 0 )
			{
				// Boxes stay inside their cell, so the first cell with a hit has the closest one
				output.fraction = best;
				output.point = b3MulAdd( origin, best, translation );
				output.normal = b3Vec3_zero;
				b3VoxelSetAxis( &output.normal, bestFace >> 1, ( bestFace & 1 ) ? 1.0f : -1.0f );
				output.triangleIndex = B3_VOXEL_KEY( index, bestBox, bestFace, 0, 0 );
				output.materialIndex = 0;
				output.hit = true;
				return output;
			}
		}

		int axis = tMax[0] < tMax[1] ? ( tMax[0] < tMax[2] ? 0 : 2 ) : ( tMax[1] < tMax[2] ? 1 : 2 );
		t = tMax[axis];
		tMax[axis] += tDelta[axis];
		cell[axis] += step[axis];
		if ( cell[axis] < 0 || cell[axis] > 15 )
		{
			break;
		}
		output.iterations += 1;
	}

	return output;
}

typedef struct b3VoxelShapeCastContext
{
	const b3ShapeCastInput* input;
	b3Vec3 center;
	b3CastOutput best;
} b3VoxelShapeCastContext;

static bool b3ShapeCastTriangleFcn( b3Vec3 a, b3Vec3 b, b3Vec3 c, int key, void* context )
{
	b3VoxelShapeCastContext* cast = context;
	if ( b3SignedVolume( a, b, c, cast->center ) < 0.0f )
	{
		// Behind the face
		return true;
	}

	// Same as a mesh triangle: shift to the triangle's first vertex for precision
	b3Vec3 triangle[3] = { b3Vec3_zero, b3Sub( b, a ), b3Sub( c, a ) };
	b3ShapeCastPairInput pairInput;
	pairInput.proxyA = (b3ShapeProxy){ triangle, 3, 0.0f };
	pairInput.proxyB = cast->input->proxy;
	pairInput.transform = (b3Transform){ b3Neg( a ), b3Quat_identity };
	pairInput.maxFraction = cast->best.fraction;
	pairInput.translationB = cast->input->translation;
	pairInput.canEncroach = cast->input->canEncroach;

	b3CastOutput output = b3ShapeCast( &pairInput );
	if ( output.hit )
	{
		output.point = b3Add( output.point, a );
		output.triangleIndex = key;
		output.materialIndex = 0;
		cast->best = output;
	}
	return true;
}

// A shape swept against the exposed faces, one sided like a mesh, so the seams between blocks do not
// stop it.
b3CastOutput b3ShapeCastVoxel( const b3VoxelSection* section, const b3ShapeCastInput* input )
{
	b3VoxelShapeCastContext context = { 0 };
	context.input = input;
	context.best.fraction = input->maxFraction;
	context.best.triangleIndex = B3_NULL_INDEX;

	b3AABB bounds = b3MakeAABB( input->proxy.points, input->proxy.count, input->proxy.radius );
	context.center = b3AABB_Center( bounds );
	b3Vec3 delta = b3MulSV( input->maxFraction, input->translation );
	b3AABB swept = {
		b3Min( bounds.lowerBound, b3Add( bounds.lowerBound, delta ) ),
		b3Max( bounds.upperBound, b3Add( bounds.upperBound, delta ) ),
	};

	b3QueryVoxel( section, swept, b3ShapeCastTriangleFcn, &context );
	return context.best;
}

typedef struct b3VoxelMoverContext
{
	b3PlaneResult* planes;
	int capacity;
	int count;
	float radius;
	b3Vec3 center;
	b3DistanceInput input;
} b3VoxelMoverContext;

static bool b3MoverTriangleFcn( b3Vec3 a, b3Vec3 b, b3Vec3 c, int key, void* context )
{
	b3VoxelMoverContext* mover = context;
	if ( b3SignedVolume( a, b, c, mover->center ) < 0.0f )
	{
		return true;
	}

	b3Vec3 triangle[3] = { a, b, c };
	mover->input.proxyA = (b3ShapeProxy){ triangle, 3, 0.0f };
	b3SimplexCache cache = { 0 };
	b3DistanceOutput output = b3ShapeDistance( &mover->input, &cache, NULL, 0 );

	// Distance 0 is deep overlap, which a plane cannot describe (as for a mesh)
	if ( output.distance > 0.0f && output.distance <= mover->radius )
	{
		b3Plane plane = { output.normal, mover->radius - output.distance };
		mover->planes[mover->count++] = (b3PlaneResult){ plane, output.pointA, key, 0, 0 };
	}
	return mover->count < mover->capacity;
}

// Character mover planes from the exposed faces, as for a mesh.
int b3CollideMoverAndVoxel( b3PlaneResult* planes, int capacity, const b3VoxelSection* section, const b3Capsule* mover )
{
	if ( capacity == 0 )
	{
		return 0;
	}

	b3VoxelMoverContext context = { 0 };
	context.planes = planes;
	context.capacity = capacity;
	context.radius = mover->radius;
	context.center = b3Lerp( mover->center1, mover->center2, 0.5f );
	context.input.proxyB = (b3ShapeProxy){ &mover->center1, 2, 0.0f };
	context.input.transform = b3Transform_identity;
	context.input.useRadii = false;

	b3Vec3 r = { mover->radius, mover->radius, mover->radius };
	b3AABB bounds = {
		b3Sub( b3Min( mover->center1, mover->center2 ), r ),
		b3Add( b3Max( mover->center1, mover->center2 ), r ),
	};
	b3QueryVoxel( section, bounds, b3MoverTriangleFcn, &context );
	return context.count;
}

// Solid: anything within a box counts.
bool b3OverlapVoxel( const b3VoxelSection* section, b3Transform shapeTransform, const b3ShapeProxy* proxy )
{
	b3Vec3 localPoints[B3_MAX_SHAPE_CAST_POINTS];
	int count = b3MinInt( proxy->count, B3_MAX_SHAPE_CAST_POINTS );
	b3AABB bounds = { { FLT_MAX, FLT_MAX, FLT_MAX }, { -FLT_MAX, -FLT_MAX, -FLT_MAX } };
	for ( int i = 0; i < count; ++i )
	{
		localPoints[i] = b3InvTransformPoint( shapeTransform, proxy->points[i] );
		bounds.lowerBound = b3Min( bounds.lowerBound, localPoints[i] );
		bounds.upperBound = b3Max( bounds.upperBound, localPoints[i] );
	}

	b3Vec3 r = { proxy->radius, proxy->radius, proxy->radius };
	bounds.lowerBound = b3Sub( bounds.lowerBound, r );
	bounds.upperBound = b3Add( bounds.upperBound, r );

	int x0 = b3MaxInt( 0, b3VoxelFloor( bounds.lowerBound.x ) );
	int y0 = b3MaxInt( 0, b3VoxelFloor( bounds.lowerBound.y ) );
	int z0 = b3MaxInt( 0, b3VoxelFloor( bounds.lowerBound.z ) );
	int x1 = b3MinInt( 15, b3VoxelFloor( bounds.upperBound.x ) );
	int y1 = b3MinInt( 15, b3VoxelFloor( bounds.upperBound.y ) );
	int z1 = b3MinInt( 15, b3VoxelFloor( bounds.upperBound.z ) );

	b3DistanceInput input = { 0 };
	input.proxyB = (b3ShapeProxy){ localPoints, count, proxy->radius };
	input.transform = b3Transform_identity;
	input.useRadii = true;

	const b3VoxelGrid* grid = section->grid;
	for ( int y = y0; y <= y1; ++y )
	{
		for ( int z = z0; z <= z1; ++z )
		{
			for ( int x = x0; x <= x1; ++x )
			{
				uint16_t id = section->cells[b3VoxelCellIndex( x, y, z )];
				if ( id == 0 )
				{
					continue;
				}

				const b3VoxelCollider* collider = grid->colliders.data + id;
				b3Vec3 cell = { (float)x, (float)y, (float)z };
				for ( int k = 0; k < collider->boxCount; ++k )
				{
					const b3VoxelBox* box = grid->boxes.data + collider->boxStart + k;
					b3Vec3 lower = b3Add( cell, box->lower );
					b3Vec3 upper = b3Add( cell, box->upper );
					if ( b3VoxelOverlaps( lower, upper, bounds ) == false )
					{
						continue;
					}

					b3Vec3 corners[8] = {
						{ lower.x, lower.y, lower.z }, { upper.x, lower.y, lower.z }, { lower.x, upper.y, lower.z },
						{ upper.x, upper.y, lower.z }, { lower.x, lower.y, upper.z }, { upper.x, lower.y, upper.z },
						{ lower.x, upper.y, upper.z }, { upper.x, upper.y, upper.z },
					};
					input.proxyA = (b3ShapeProxy){ corners, 8, 0.0f };

					b3SimplexCache cache = { 0 };
					b3DistanceOutput output = b3ShapeDistance( &input, &cache, NULL, 0 );
					if ( output.distance < 0.1f * B3_LINEAR_SLOP )
					{
						return true;
					}
				}
			}
		}
	}

	return false;
}

b3AABB b3ComputeVoxelAABB( const b3VoxelSection* section, b3Transform transform )
{
	B3_UNUSED( section );
	b3AABB local = { b3Vec3_zero, { 16.0f, 16.0f, 16.0f } };
	return b3AABB_Transform( transform, local );
}

const b3SurfaceMaterial* b3GetVoxelMaterial( const b3VoxelSection* section, int key, const b3SurfaceMaterial* fallback )
{
	int cell = B3_VOXEL_KEY_CELL( key );
	if ( cell < 0 || cell >= B3_VOXEL_SECTION_CELLS )
	{
		return fallback;
	}

	const b3VoxelGrid* grid = section->grid;
	uint16_t id = section->cells[cell];
	if ( id == 0 )
	{
		// The cell was emptied after this contact was computed
		return fallback;
	}

	int material = grid->colliders.data[id].material;
	return 0 <= material && material < grid->materials.count ? grid->materials.data + material : fallback;
}

// Push out of a body inside a box

static bool b3HasExposure( const b3VoxelSection* section, int x, int y, int z, const b3VoxelCollider* collider, int k, int d )
{
	b3VoxelRect rects[B3_VOXEL_MAX_RECTS];
	return b3ComputeExposure( section, x, y, z, collider, k, d, rects ) > 0;
}

bool b3ComputeVoxelRescueManifold( const b3VoxelSection* section, const b3Shape* shapeB, b3Transform transformAtoB,
								   b3LocalManifold* manifold, int capacity )
{
	B3_ASSERT( capacity >= 4 );

	b3Vec3 referenceB;
	switch ( shapeB->type )
	{
		case b3_sphereShape:
			referenceB = shapeB->sphere.center;
			break;
		case b3_capsuleShape:
			referenceB = b3Lerp( shapeB->capsule.center1, shapeB->capsule.center2, 0.5f );
			break;
		case b3_hullShape:
			referenceB = shapeB->hull->center;
			break;
		default:
			return false;
	}

	b3Vec3 p = b3InvTransformPoint( transformAtoB, referenceB );
	int x = b3VoxelFloor( p.x ), y = b3VoxelFloor( p.y ), z = b3VoxelFloor( p.z );
	if ( x < 0 || x > 15 || y < 0 || y > 15 || z < 0 || z > 15 )
	{
		// Another section's contact sees it
		return false;
	}

	uint16_t id = section->cells[b3VoxelCellIndex( x, y, z )];
	if ( id == 0 )
	{
		return false;
	}

	const b3VoxelGrid* grid = section->grid;
	const b3VoxelCollider* collider = grid->colliders.data + id;
	b3Vec3 cell = { (float)x, (float)y, (float)z };
	b3Vec3 q = b3Sub( p, cell );

	// Half open, like the cell: a body pushed one cell boundary at a time can stop on one exactly, and must not then be
	// in no box at all
	int boxIndex = -1;
	for ( int k = 0; k < collider->boxCount; ++k )
	{
		const b3VoxelBox* box = grid->boxes.data + collider->boxStart + k;
		if ( box->lower.x <= q.x && q.x < box->upper.x && box->lower.y <= q.y && q.y < box->upper.y && box->lower.z <= q.z &&
			 q.z < box->upper.z )
		{
			boxIndex = k;
			break;
		}
	}

	if ( boxIndex < 0 )
	{
		return false;
	}

	// Leave through the nearest face of this box that is open somewhere
	const b3VoxelBox* box = grid->boxes.data + collider->boxStart + boxIndex;
	int bestFace = -1;
	float bestDistance = FLT_MAX;
	float bestPlane = 0.0f;
	for ( int d = 0; d < 6; ++d )
	{
		int axis = d >> 1;
		float distance = ( d & 1 ) ? b3VoxelAxis( box->upper, axis ) - b3VoxelAxis( q, axis )
								   : b3VoxelAxis( q, axis ) - b3VoxelAxis( box->lower, axis );
		if ( distance < bestDistance && b3HasExposure( section, x, y, z, collider, boxIndex, d ) )
		{
			bestFace = d;
			bestDistance = distance;
			bestPlane = b3VoxelAxis( cell, axis ) + b3BoxFacePlane( box, d );
		}
	}

	if ( bestFace < 0 )
	{
		// Buried: head for the nearest empty cell along an axis
		for ( int d = 0; d < 6; ++d )
		{
			int axis = d >> 1;
			int step = ( d & 1 ) ? 1 : -1;
			for ( int n = 1; n <= B3_VOXEL_RESCUE_SEARCH; ++n )
			{
				int cx = x + ( axis == 0 ? n * step : 0 );
				int cy = y + ( axis == 1 ? n * step : 0 );
				int cz = z + ( axis == 2 ? n * step : 0 );
				if ( b3VoxelCellAt( section, cx, cy, cz ) != 0 )
				{
					continue;
				}

				// The near side of the empty cell
				float c = (float)( axis == 0 ? cx : ( axis == 1 ? cy : cz ) );
				float plane = ( d & 1 ) ? c : c + 1.0f;
				float distance = b3AbsFloat( plane - b3VoxelAxis( p, axis ) );
				if ( distance < bestDistance )
				{
					bestFace = d;
					bestDistance = distance;
					bestPlane = plane;
				}
				break;
			}
		}

		if ( bestFace < 0 )
		{
			bestFace = 3;
			bestPlane = (float)y + 1.0f;
		}
	}

	int axis = bestFace >> 1;
	b3Vec3 normalA = b3Vec3_zero;
	b3VoxelSetAxis( &normalA, axis, ( bestFace & 1 ) ? 1.0f : -1.0f );
	b3Vec3 planePointA = p;
	b3VoxelSetAxis( &planePointA, axis, bestPlane );

	b3Vec3 normal = b3RotateVector( transformAtoB.q, normalA );
	b3Vec3 planePoint = b3TransformPoint( transformAtoB, planePointA );

	// The deepest points of B under the plane
	b3Vec3 points[4];
	int pointIds[4];
	int pointCount = 0;
	switch ( shapeB->type )
	{
		case b3_sphereShape:
			points[0] = b3MulSub( shapeB->sphere.center, shapeB->sphere.radius, normal );
			pointIds[0] = 0;
			pointCount = 1;
			break;

		case b3_capsuleShape:
			points[0] = b3MulSub( shapeB->capsule.center1, shapeB->capsule.radius, normal );
			points[1] = b3MulSub( shapeB->capsule.center2, shapeB->capsule.radius, normal );
			pointIds[0] = 0;
			pointIds[1] = 1;
			pointCount = 2;
			break;

		case b3_hullShape:
		{
			const b3Vec3* hullPoints = b3GetHullPoints( shapeB->hull );
			int vertexCount = shapeB->hull->vertexCount;
			float depths[4];
			for ( int i = 0; i < vertexCount; ++i )
			{
				float depth = b3Dot( b3Sub( hullPoints[i], planePoint ), normal );
				if ( depth >= 0.0f )
				{
					continue;
				}

				// Keep the four deepest, sorted
				int slot = pointCount < 4 ? pointCount : 4;
				while ( slot > 0 && depths[slot - 1] > depth )
				{
					if ( slot < 4 )
					{
						depths[slot] = depths[slot - 1];
						points[slot] = points[slot - 1];
						pointIds[slot] = pointIds[slot - 1];
					}
					slot -= 1;
				}

				if ( slot < 4 )
				{
					depths[slot] = depth;
					points[slot] = hullPoints[i];
					pointIds[slot] = b3MinInt( i, UINT8_MAX );
					pointCount = b3MinInt( pointCount + 1, 4 );
				}
			}
		}
		break;

		default:
			break;
	}

	if ( pointCount == 0 )
	{
		return false;
	}

	manifold->normal = normal;
	manifold->triangleNormal = normal;
	manifold->pointCount = pointCount;
	manifold->triangleIndex = B3_VOXEL_KEY( b3VoxelCellIndex( x, y, z ), boxIndex, bestFace, B3_VOXEL_RESCUE_RECT, 1 );
	manifold->feature = b3_featureTriangleFace;

	for ( int i = 0; i < pointCount; ++i )
	{
		b3LocalManifoldPoint* mp = manifold->points + i;
		mp->point = points[i];
		mp->separation = b3Dot( b3Sub( points[i], planePoint ), normal );
		mp->pair = b3MakeFeaturePair( b3_featureShapeB, pointIds[i], b3_featureShapeA, bestFace );
		mp->triangleIndex = manifold->triangleIndex;
		mp->triangleFeature = b3_featureTriangleFace;
		mp->meshFlags = 0;
	}

	return true;
}

// Grid

b3VoxelGridDef b3DefaultVoxelGridDef( void )
{
	b3VoxelGridDef def = { 0 };
	def.shapeDef = b3DefaultShapeDef();
	def.internalValue = B3_SECRET_COOKIE;
	return def;
}

b3VoxelGrid* b3CreateVoxelGrid( b3WorldId worldId, const b3VoxelGridDef* def )
{
	B3_CHECK_DEF( def );
	B3_ASSERT( def->shapeDef.isSensor == false );

	b3World* world = b3GetUnlockedWorldFromId( worldId );
	if ( world == NULL )
	{
		return NULL;
	}

	if ( world->recording != NULL )
	{
		// Recording and replay do not know voxel shapes
		B3_ASSERT( false );
		return NULL;
	}

	b3VoxelGrid* grid = b3AllocZero( sizeof( b3VoxelGrid ) );
	grid->worldId = worldId;
	grid->def = *def;
	grid->def.shapeDef.isSensor = false;
	// The definition is kept: nothing in it may point at the caller's memory
	grid->def.shapeDef.name = NULL;
	grid->def.shapeDef.materials = NULL;
	grid->def.shapeDef.materialCount = 0;
	grid->def.shapeDef.updateBodyMass = false;

	// Collider 0 is empty space
	b3Array_Push( grid->colliders, ( (b3VoxelCollider){ 0 } ) );
	return grid;
}

static uint64_t b3SectionKey( int sx, int sy, int sz )
{
	// 22 bits for x and z (Minecraft's border is 1.9 million sections out), 20 for y
	return ( (uint64_t)( sx & 0x3FFFFF ) << 42 ) | ( (uint64_t)( sz & 0x3FFFFF ) << 20 ) | (uint64_t)( sy & 0xFFFFF );
}

static int b3SectionSlot( uint64_t key, int capacity )
{
	uint64_t hash = key * 0x9E3779B97F4A7C15ull;
	return (int)( ( hash >> 32 ) & (uint64_t)( capacity - 1 ) );
}

static b3VoxelSection* b3FindSection( const b3VoxelGrid* grid, int sx, int sy, int sz )
{
	if ( grid->sectionCapacity == 0 )
	{
		return NULL;
	}

	uint64_t key = b3SectionKey( sx, sy, sz );
	int slot = b3SectionSlot( key, grid->sectionCapacity );
	while ( grid->sectionValues[slot] != NULL )
	{
		if ( grid->sectionKeys[slot] == key )
		{
			return grid->sectionValues[slot];
		}
		slot = ( slot + 1 ) & ( grid->sectionCapacity - 1 );
	}
	return NULL;
}

static void b3InsertSectionSlot( uint64_t* keys, b3VoxelSection** values, int capacity, uint64_t key, b3VoxelSection* section )
{
	int slot = b3SectionSlot( key, capacity );
	while ( values[slot] != NULL )
	{
		slot = ( slot + 1 ) & ( capacity - 1 );
	}
	keys[slot] = key;
	values[slot] = section;
}

static void b3InsertSection( b3VoxelGrid* grid, b3VoxelSection* section )
{
	if ( 2 * ( grid->sectionCount + 1 ) > grid->sectionCapacity )
	{
		int capacity = grid->sectionCapacity == 0 ? 64 : 2 * grid->sectionCapacity;
		uint64_t* keys = b3Alloc( capacity * sizeof( uint64_t ) );
		b3VoxelSection** values = b3AllocZero( capacity * sizeof( b3VoxelSection* ) );
		for ( int i = 0; i < grid->sectionCapacity; ++i )
		{
			if ( grid->sectionValues[i] != NULL )
			{
				b3InsertSectionSlot( keys, values, capacity, grid->sectionKeys[i], grid->sectionValues[i] );
			}
		}

		b3Free( grid->sectionKeys, grid->sectionCapacity * sizeof( uint64_t ) );
		b3Free( grid->sectionValues, grid->sectionCapacity * sizeof( b3VoxelSection* ) );
		grid->sectionKeys = keys;
		grid->sectionValues = values;
		grid->sectionCapacity = capacity;
	}

	b3InsertSectionSlot( grid->sectionKeys, grid->sectionValues, grid->sectionCapacity,
						 b3SectionKey( section->sx, section->sy, section->sz ), section );
	grid->sectionCount += 1;
}

static void b3RemoveSectionSlot( b3VoxelGrid* grid, const b3VoxelSection* section )
{
	uint64_t key = b3SectionKey( section->sx, section->sy, section->sz );
	int capacity = grid->sectionCapacity;
	int slot = b3SectionSlot( key, capacity );
	while ( grid->sectionValues[slot] != section )
	{
		B3_ASSERT( grid->sectionValues[slot] != NULL );
		slot = ( slot + 1 ) & ( capacity - 1 );
	}

	// Backward shift deletion keeps every probe chain unbroken
	int hole = slot;
	int next = ( hole + 1 ) & ( capacity - 1 );
	while ( grid->sectionValues[next] != NULL )
	{
		int home = b3SectionSlot( grid->sectionKeys[next], capacity );
		bool movable = ( next > hole ) ? ( home <= hole || home > next ) : ( home <= hole && home > next );
		if ( movable )
		{
			grid->sectionKeys[hole] = grid->sectionKeys[next];
			grid->sectionValues[hole] = grid->sectionValues[next];
			hole = next;
		}
		next = ( next + 1 ) & ( capacity - 1 );
	}

	grid->sectionValues[hole] = NULL;
	grid->sectionCount -= 1;
}

int b3VoxelGrid_AddMaterial( b3VoxelGrid* grid, b3SurfaceMaterial material )
{
	b3Array_Push( grid->materials, material );
	return grid->materials.count - 1;
}

int b3VoxelGrid_AddCollider( b3VoxelGrid* grid, const b3AABB* boxes, int boxCount, int materialIndex )
{
	if ( boxCount <= 0 || boxCount > B3_MAX_VOXEL_BOXES || grid->colliders.count > B3_MAX_VOXEL_COLLIDERS )
	{
		B3_ASSERT( false );
		return 0;
	}

	for ( int i = 0; i < boxCount; ++i )
	{
		b3AABB b = boxes[i];
		bool valid = 0.0f <= b.lowerBound.x && b.lowerBound.x < b.upperBound.x && b.upperBound.x <= 1.0f &&
					 0.0f <= b.lowerBound.y && b.lowerBound.y < b.upperBound.y && b.upperBound.y <= 1.0f &&
					 0.0f <= b.lowerBound.z && b.lowerBound.z < b.upperBound.z && b.upperBound.z <= 1.0f;
		if ( valid == false )
		{
			B3_ASSERT( false );
			return 0;
		}
	}

	b3VoxelCollider collider = { 0 };
	collider.boxStart = grid->boxes.count;
	collider.boxCount = boxCount;
	collider.material = materialIndex;

	for ( int i = 0; i < boxCount; ++i )
	{
		b3Array_Push( grid->boxes, ( (b3VoxelBox){ boxes[i].lowerBound, boxes[i].upperBound } ) );
	}

	const b3VoxelBox* colliderBoxes = grid->boxes.data + collider.boxStart;

	// What lies on each side of the cell
	for ( int d = 0; d < 6; ++d )
	{
		collider.footprints[d].start = grid->rects.count;
		for ( int k = 0; k < boxCount; ++k )
		{
			if ( b3IsBoundaryPlane( b3BoxFacePlane( colliderBoxes + k, d ), d ) )
			{
				b3Array_Push( grid->rects, b3BoxFaceRect( colliderBoxes + k, d >> 1 ) );
			}
		}
		collider.footprints[d].count = grid->rects.count - collider.footprints[d].start;

		b3VoxelRect remaining[B3_VOXEL_MAX_RECTS];
		b3VoxelRect unit = { 0.0f, 0.0f, 1.0f, 1.0f };
		int count = b3SubtractRects( unit, grid->rects.data + collider.footprints[d].start, collider.footprints[d].count, remaining );
		if ( count == 0 )
		{
			collider.fullFaces |= (uint8_t)( 1 << d );
		}
	}

	// What of each inner face the other boxes leave open
	collider.selfStart = grid->selfRanges.count;
	for ( int k = 0; k < boxCount; ++k )
	{
		for ( int d = 0; d < 6; ++d )
		{
			b3VoxelRange range = { grid->rects.count, 0 };
			float w = b3BoxFacePlane( colliderBoxes + k, d );
			if ( b3IsBoundaryPlane( w, d ) == false )
			{
				b3VoxelRect covering[B3_MAX_VOXEL_BOXES];
				int coveringCount = 0;
				for ( int j = 0; j < boxCount; ++j )
				{
					if ( j != k && b3AbsFloat( b3BoxFacePlane( colliderBoxes + j, d ^ 1 ) - w ) <= B3_VOXEL_EPSILON )
					{
						covering[coveringCount++] = b3BoxFaceRect( colliderBoxes + j, d >> 1 );
					}
				}

				b3VoxelRect open[B3_VOXEL_MAX_RECTS];
				int openCount = b3SubtractRects( b3BoxFaceRect( colliderBoxes + k, d >> 1 ), covering, coveringCount, open );
				for ( int i = 0; i < openCount; ++i )
				{
					b3Array_Push( grid->rects, open[i] );
				}
				range.count = openCount;
			}

			b3Array_Push( grid->selfRanges, range );
		}
	}

	b3Array_Push( grid->colliders, collider );
	return grid->colliders.count - 1;
}

int b3VoxelGrid_GetColliderCount( const b3VoxelGrid* grid )
{
	return grid->colliders.count;
}

// Bodies and contacts

// Make every contact on this section that a body near the local region has see the cells again, and
// wake those bodies. Their cached candidates, separating axes and recycled manifolds all describe the
// old cells.
static void b3InvalidateSectionContacts( b3World* world, b3VoxelSection* section, b3AABB localRegion )
{
	b3Body* body = b3GetBodyFullId( world, section->bodyId );
	b3Pos origin = b3SectionOrigin( section->sx, section->sy, section->sz );
	b3AABB region = b3OffsetAABB( localRegion, origin );

	int contactKey = body->headContactKey;
	while ( contactKey != B3_NULL_INDEX )
	{
		int contactId = contactKey >> 1;
		int edgeIndex = contactKey & 1;
		b3Contact* contact = b3Array_Get( world->contacts, contactId );
		contactKey = contact->edges[edgeIndex].nextKey;

		int otherEdge = edgeIndex ^ 1;
		int otherShapeId = otherEdge == 1 ? contact->shapeIdB : contact->shapeIdA;
		b3Shape* other = b3Array_Get( world->shapes, otherShapeId );
		// the cached triangles cover the query bounds, which can reach further than the shape now does
		bool cached = ( contact->flags & b3_simMeshContact ) != 0 &&
					  b3AABB_Overlaps( contact->meshContact.queryBounds, region );
		if ( b3AABB_Overlaps( other->aabb, region ) == false && cached == false )
		{
			continue;
		}

		contact->flags &= ~b3_relativeTransformValid;
		if ( contact->flags & b3_simMeshContact )
		{
			contact->meshContact.queryBounds =
				(b3AABB){ { FLT_MAX, FLT_MAX, FLT_MAX }, { -FLT_MAX, -FLT_MAX, -FLT_MAX } };
			b3Array_Clear( contact->meshContact.triangleCache );
			b3Array_Clear( contact->meshContact.voxelTriangles );
		}

		b3Body* otherBody = b3Array_Get( world->bodies, contact->edges[otherEdge].bodyId );
		b3WakeBody( world, otherBody );
	}
}

typedef struct b3WakeQueryContext
{
	b3World* world;
	b3Array( int ) bodyIds;
} b3WakeQueryContext;

static bool b3CollectBodyFcn( int proxyId, uint64_t userData, void* context )
{
	B3_UNUSED( proxyId );
	b3WakeQueryContext* query = context;
	b3Shape* shape = b3Array_Get( query->world->shapes, (int)userData );
	b3Array_Push( query->bodyIds, shape->bodyId );
	return true;
}

// Wake the bodies in a region of a section that has no contacts yet (it was just made).
static void b3WakeBodiesInRegion( b3World* world, b3VoxelSection* section, b3AABB localRegion )
{
	b3Pos origin = b3SectionOrigin( section->sx, section->sy, section->sz );
	b3AABB region = b3OffsetAABB( localRegion, origin );

	b3WakeQueryContext query = { world, { 0 } };
	b3DynamicTree_Query( world->broadPhase.trees + b3_dynamicBody, region, B3_DEFAULT_MASK_BITS, false, b3CollectBodyFcn, &query );
	for ( int i = 0; i < query.bodyIds.count; ++i )
	{
		b3WakeBody( world, b3Array_Get( world->bodies, query.bodyIds.data[i] ) );
	}
	b3Array_Destroy( query.bodyIds );
}

static b3VoxelSection* b3CreateSection( b3VoxelGrid* grid, int sx, int sy, int sz )
{
	b3VoxelSection* section = b3AllocZero( sizeof( b3VoxelSection ) );
	section->grid = grid;
	section->sx = sx;
	section->sy = sy;
	section->sz = sz;

	// Link the 26 neighbours both ways
	section->neighbors[13] = section;
	for ( int dz = -1; dz <= 1; ++dz )
	{
		for ( int dy = -1; dy <= 1; ++dy )
		{
			for ( int dx = -1; dx <= 1; ++dx )
			{
				int index = ( dx + 1 ) + 3 * ( dy + 1 ) + 9 * ( dz + 1 );
				if ( index == 13 )
				{
					continue;
				}

				b3VoxelSection* neighbor = b3FindSection( grid, sx + dx, sy + dy, sz + dz );
				section->neighbors[index] = neighbor;
				if ( neighbor != NULL )
				{
					neighbor->neighbors[26 - index] = section;
				}
			}
		}
	}

	b3InsertSection( grid, section );

	b3BodyDef bodyDef = b3DefaultBodyDef();
	bodyDef.type = b3_staticBody;
	bodyDef.position = b3SectionOrigin( sx, sy, sz );
	bodyDef.userData = grid->def.bodyUserData;
	section->bodyId = b3CreateBody( grid->worldId, &bodyDef );
	section->shapeId = b3CreateVoxelShape( section->bodyId, &grid->def.shapeDef, section );
	return section;
}

// The cells of other sections whose exposed surface depends on the cells of this one: one cell deep
// around it. Each neighbour gets the part of that shell inside it.
static void b3InvalidateNeighborShell( b3World* world, b3VoxelSection* section, b3AABB localRegion )
{
	for ( int index = 0; index < 27; ++index )
	{
		b3VoxelSection* neighbor = section->neighbors[index];
		if ( index == 13 || neighbor == NULL )
		{
			continue;
		}

		int dx = index % 3 - 1;
		int dy = ( index / 3 ) % 3 - 1;
		int dz = index / 9 - 1;
		b3Vec3 offset = { -16.0f * dx, -16.0f * dy, -16.0f * dz };
		b3AABB inNeighbor = { b3Add( localRegion.lowerBound, offset ), b3Add( localRegion.upperBound, offset ) };
		b3AABB clipped = {
			b3Max( inNeighbor.lowerBound, b3Vec3_zero ),
			b3Min( inNeighbor.upperBound, (b3Vec3){ 16.0f, 16.0f, 16.0f } ),
		};
		if ( clipped.lowerBound.x <= clipped.upperBound.x && clipped.lowerBound.y <= clipped.upperBound.y &&
			 clipped.lowerBound.z <= clipped.upperBound.z )
		{
			b3InvalidateSectionContacts( world, neighbor, clipped );
		}
	}
}

static void b3DestroySection( b3World* world, b3VoxelGrid* grid, b3VoxelSection* section )
{
	if ( world != NULL )
	{
		// Removing the cells changes what the neighbours expose along the shared sides
		b3AABB shell = { { -1.0f, -1.0f, -1.0f }, { 17.0f, 17.0f, 17.0f } };
		b3InvalidateNeighborShell( world, section, shell );

		// Destroys the contacts and wakes the bodies that were touching
		b3DestroyBody( section->bodyId );
	}

	for ( int index = 0; index < 27; ++index )
	{
		b3VoxelSection* neighbor = section->neighbors[index];
		if ( index != 13 && neighbor != NULL )
		{
			neighbor->neighbors[26 - index] = NULL;
		}
	}

	b3RemoveSectionSlot( grid, section );
	b3Free( section, sizeof( b3VoxelSection ) );
}

void b3DestroyVoxelGrid( b3VoxelGrid* grid )
{
	if ( grid == NULL )
	{
		return;
	}

	b3World* world = b3World_IsValid( grid->worldId ) ? b3GetUnlockedWorldFromId( grid->worldId ) : NULL;
	for ( int i = 0; i < grid->sectionCapacity; ++i )
	{
		b3VoxelSection* section = grid->sectionValues[i];
		if ( section == NULL )
		{
			continue;
		}

		if ( world != NULL )
		{
			b3DestroyBody( section->bodyId );
		}
		b3Free( section, sizeof( b3VoxelSection ) );
	}

	b3Free( grid->sectionKeys, grid->sectionCapacity * sizeof( uint64_t ) );
	b3Free( grid->sectionValues, grid->sectionCapacity * sizeof( b3VoxelSection* ) );
	b3Array_Destroy( grid->colliders );
	b3Array_Destroy( grid->boxes );
	b3Array_Destroy( grid->rects );
	b3Array_Destroy( grid->selfRanges );
	b3Array_Destroy( grid->materials );
	b3Free( grid, sizeof( b3VoxelGrid ) );
}

static uint16_t b3ValidCollider( const b3VoxelGrid* grid, uint16_t id )
{
	if ( id >= grid->colliders.count )
	{
		B3_ASSERT( false );
		return 0;
	}
	return id;
}

void b3VoxelGrid_SetSection( b3VoxelGrid* grid, int sectionX, int sectionY, int sectionZ, const uint16_t* cells )
{
	b3World* world = b3GetUnlockedWorldFromId( grid->worldId );
	if ( world == NULL )
	{
		return;
	}

	int filled = 0;
	if ( cells != NULL )
	{
		for ( int i = 0; i < B3_VOXEL_SECTION_CELLS; ++i )
		{
			filled += cells[i] != 0 ? 1 : 0;
		}
	}

	b3VoxelSection* section = b3FindSection( grid, sectionX, sectionY, sectionZ );
	if ( filled == 0 )
	{
		if ( section != NULL )
		{
			b3DestroySection( world, grid, section );
		}
		return;
	}

	bool created = section == NULL;
	if ( created )
	{
		section = b3CreateSection( grid, sectionX, sectionY, sectionZ );
	}

	for ( int i = 0; i < B3_VOXEL_SECTION_CELLS; ++i )
	{
		section->cells[i] = b3ValidCollider( grid, cells[i] );
	}
	section->filledCount = filled;

	b3AABB whole = { b3Vec3_zero, { 16.0f, 16.0f, 16.0f } };
	if ( created == false )
	{
		b3InvalidateSectionContacts( world, section, whole );
	}

	b3AABB shell = { { -1.0f, -1.0f, -1.0f }, { 17.0f, 17.0f, 17.0f } };
	b3InvalidateNeighborShell( world, section, shell );
}

typedef struct b3DirtySection
{
	b3VoxelSection* section;
	b3AABB region;
	bool created;
} b3DirtySection;

b3DeclareArray( b3DirtySection );

static void b3MarkDirty( b3Array( b3DirtySection ) * dirty, b3VoxelSection* section, b3AABB region, bool created )
{
	for ( int i = 0; i < dirty->count; ++i )
	{
		if ( dirty->data[i].section == section )
		{
			dirty->data[i].region = b3AABB_Union( dirty->data[i].region, region );
			dirty->data[i].created = dirty->data[i].created || created;
			return;
		}
	}

	b3Array_Push( *dirty, ( (b3DirtySection){ section, region, created } ) );
}

void b3VoxelGrid_SetCells( b3VoxelGrid* grid, const b3VoxelCellEdit* edits, int count )
{
	b3World* world = b3GetUnlockedWorldFromId( grid->worldId );
	if ( world == NULL )
	{
		return;
	}

	b3Array( b3DirtySection ) dirty = { 0 };

	for ( int i = 0; i < count; ++i )
	{
		b3VoxelCellEdit edit = edits[i];
		uint16_t id = b3ValidCollider( grid, edit.collider );
		int sx = b3FloorDiv16( edit.x ), sy = b3FloorDiv16( edit.y ), sz = b3FloorDiv16( edit.z );
		int x = edit.x - 16 * sx, y = edit.y - 16 * sy, z = edit.z - 16 * sz;

		b3VoxelSection* section = b3FindSection( grid, sx, sy, sz );
		bool created = false;
		if ( section == NULL )
		{
			if ( id == 0 )
			{
				continue;
			}

			section = b3CreateSection( grid, sx, sy, sz );
			created = true;
		}

		uint16_t* cell = section->cells + b3VoxelCellIndex( x, y, z );
		if ( *cell == id )
		{
			continue;
		}

		section->filledCount += ( id != 0 ? 1 : 0 ) - ( *cell != 0 ? 1 : 0 );
		*cell = id;

		// The cell and the cells around it whose open faces and flat edges it decides
		b3AABB region = { { (float)x - 1.0f, (float)y - 1.0f, (float)z - 1.0f }, { (float)x + 2.0f, (float)y + 2.0f, (float)z + 2.0f } };
		b3MarkDirty( &dirty, section, region, created );
	}

	// Sections emptied by the edits go away. Their neighbours learn through the shell.
	for ( int i = 0; i < dirty.count; ++i )
	{
		b3VoxelSection* section = dirty.data[i].section;
		if ( section->filledCount == 0 )
		{
			b3DestroySection( world, grid, section );
			dirty.data[i].section = NULL;
		}
	}

	for ( int i = 0; i < dirty.count; ++i )
	{
		b3VoxelSection* section = dirty.data[i].section;
		if ( section == NULL )
		{
			continue;
		}

		b3AABB region = dirty.data[i].region;
		b3AABB inside = {
			b3Max( region.lowerBound, b3Vec3_zero ),
			b3Min( region.upperBound, (b3Vec3){ 16.0f, 16.0f, 16.0f } ),
		};

		if ( dirty.data[i].created )
		{
			b3WakeBodiesInRegion( world, section, inside );
		}
		else
		{
			b3InvalidateSectionContacts( world, section, inside );
		}

		b3InvalidateNeighborShell( world, section, region );
	}

	b3Array_Destroy( dirty );
}

uint16_t b3VoxelGrid_GetCell( const b3VoxelGrid* grid, int x, int y, int z )
{
	int sx = b3FloorDiv16( x ), sy = b3FloorDiv16( y ), sz = b3FloorDiv16( z );
	const b3VoxelSection* section = b3FindSection( grid, sx, sy, sz );
	if ( section == NULL )
	{
		return 0;
	}
	return section->cells[b3VoxelCellIndex( x - 16 * sx, y - 16 * sy, z - 16 * sz )];
}

bool b3VoxelGrid_HasSection( const b3VoxelGrid* grid, int sectionX, int sectionY, int sectionZ )
{
	return b3FindSection( grid, sectionX, sectionY, sectionZ ) != NULL;
}

int b3VoxelGrid_GetSectionCount( const b3VoxelGrid* grid )
{
	return grid->sectionCount;
}

b3ShapeId b3VoxelGrid_GetSectionShape( const b3VoxelGrid* grid, int sectionX, int sectionY, int sectionZ )
{
	const b3VoxelSection* section = b3FindSection( grid, sectionX, sectionY, sectionZ );
	return section != NULL ? section->shapeId : b3_nullShapeId;
}

bool b3Shape_GetVoxelCell( b3ShapeId shapeId, int triangleIndex, int* x, int* y, int* z )
{
	// A destroyed section leaves its shape slot with the old type and pointer until the slot is reused, so the shape
	// must still exist
	if ( b3Shape_IsValid( shapeId ) == false )
	{
		return false;
	}

	b3World* world = b3GetWorld( shapeId.world0 );
	b3Shape* shape = b3Array_Get( world->shapes, shapeId.index1 - 1 );
	int cell = B3_VOXEL_KEY_CELL( triangleIndex );
	if ( shape->type != b3_voxelShape || cell < 0 || cell >= B3_VOXEL_SECTION_CELLS )
	{
		return false;
	}

	const b3VoxelSection* section = shape->voxel;
	*x = 16 * section->sx + ( cell & 15 );
	*z = 16 * section->sz + ( ( cell >> 4 ) & 15 );
	*y = 16 * section->sy + ( cell >> 8 );
	return true;
}
