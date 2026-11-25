// SPDX-FileCopyrightText: 2026 Low-Drag-MC
// SPDX-License-Identifier: MIT

// MineBox3D: voxel terrain internals. See include/box3d/voxel.h.

#pragma once

#include "arena_allocator.h"
#include "container.h"
#include "math_internal.h"

#include "box3d/collision.h"
#include "box3d/voxel.h"

typedef struct b3Shape b3Shape;
typedef struct b3MeshContact b3MeshContact;

// A rectangle on a box face, in the face's (u, v) coordinates. For a face along axis a the u axis is
// (a + 1) % 3 and the v axis (a + 2) % 3, the same for both faces of an axis.
typedef struct b3VoxelRect
{
	float u0, v0, u1, v1;
} b3VoxelRect;

typedef struct b3VoxelBox
{
	b3Vec3 lower, upper;
} b3VoxelBox;

typedef struct b3VoxelRange
{
	int start, count;
} b3VoxelRange;

typedef struct b3VoxelCollider
{
	int boxStart;
	int boxCount;
	int material;

	// Bit d: the boxes on the cell boundary in direction d cover that whole cell face
	uint8_t fullFaces;

	// Per direction: the rectangles of the box faces lying on the cell boundary, into grid rects
	b3VoxelRange footprints[6];

	// Per box and direction (box * 6 + d), into grid rects: what of an inner face no other box of
	// this collider covers. Unused for faces on the cell boundary.
	int selfStart;
} b3VoxelCollider;

b3DeclareArray( b3VoxelRect );
b3DeclareArray( b3VoxelBox );
b3DeclareArray( b3VoxelRange );
b3DeclareArray( b3VoxelCollider );
b3DeclareArray( b3SurfaceMaterial );

typedef struct b3VoxelSection
{
	b3VoxelGrid* grid;
	int sx, sy, sz;
	b3BodyId bodyId;
	b3ShapeId shapeId;

	// The 3 x 3 x 3 sections around this one, (dx + 1) + 3 * (dy + 1) + 9 * (dz + 1), this one at 13.
	// NULL where there is none: empty space.
	struct b3VoxelSection* neighbors[27];

	int filledCount;
	uint16_t cells[B3_VOXEL_SECTION_CELLS];
} b3VoxelSection;

struct b3VoxelGrid
{
	b3WorldId worldId;
	b3VoxelGridDef def;

	b3Array( b3VoxelCollider ) colliders;
	b3Array( b3VoxelBox ) boxes;
	b3Array( b3VoxelRect ) rects;
	b3Array( b3VoxelRange ) selfRanges;
	b3Array( b3SurfaceMaterial ) materials;

	// Open addressing map from packed section coordinates to sections
	uint64_t* sectionKeys;
	b3VoxelSection** sectionValues;
	int sectionCapacity;
	int sectionCount;
};

// Contact and query support, all in the section's local frame: the section body sits at the section's
// corner with no rotation, cells span [0, 16] on each axis.

// Feature key: cell (12 bits) | box (6) | face (3) | rect (8) | triangle (1). Ascending in cell order. The
// rect is the exposed rectangle * 16 + the piece it was cut into.
#define B3_VOXEL_KEY( cell, box, face, rect, triangle )                                                                    \
	( ( ( cell ) << 18 ) | ( ( box ) << 12 ) | ( ( face ) << 9 ) | ( ( rect ) << 1 ) | ( triangle ) )
#define B3_VOXEL_KEY_CELL( key ) ( ( key ) >> 18 )
#define B3_VOXEL_KEY_BOX( key ) ( ( ( key ) >> 12 ) & 63 )
#define B3_VOXEL_KEY_FACE( key ) ( ( ( key ) >> 9 ) & 7 )
// The rect number reserved for the push out of a body inside a box
#define B3_VOXEL_RESCUE_RECT 255

// The section's shape on its static body. In shape.c next to the other shape constructors.
b3ShapeId b3CreateVoxelShape( b3BodyId bodyId, const b3ShapeDef* def, const b3VoxelSection* section );

b3AABB b3ComputeVoxelAABB( const b3VoxelSection* section, b3Transform transform );

// A contact's triangle: half an exposed rectangle, in the section's frame, with what borders it, for the mesh ghost
// collision tests (mesh_contact.c). Edge i runs from vertex i to vertex i + 1.
typedef struct b3VoxelTriangle
{
	b3Vec3 vertices[3];

	// The outward normal of the surface across each edge: the face's own where it carries on flat, the outward tangent
	// where the solid drops away, its opposite where a wall rises
	b3Vec3 neighborNormals[3];

	// Per vertex, the solid octants around it: bit (x > 0) | (y > 0) << 1 | (z > 0) << 2
	uint8_t vertexOctants[3];
} b3VoxelTriangle;

// Is normal, in the section's frame, in the normal cone of a vertex with these solid octants? It may not lean into
// any of them by more than tolerance along an axis, the voxel form of a mesh vertex ring (b3IsInMeshVertexRing).
static inline bool b3IsInVoxelVertexCone( uint8_t octants, b3Vec3 normal, float tolerance )
{
	if ( octants == 0 )
	{
		return false;
	}

	for ( int octant = 0; octant < 8; ++octant )
	{
		if ( ( octants & ( 1 << octant ) ) == 0 )
		{
			continue;
		}

		float x = ( octant & 1 ) ? normal.x : -normal.x;
		float y = ( octant & 2 ) ? normal.y : -normal.y;
		float z = ( octant & 4 ) ? normal.z : -normal.z;
		if ( x > tolerance || y > tolerance || z > tolerance )
		{
			return false;
		}
	}

	return true;
}

// A corner (one solid octant) or a point on a straight edge (two that differ along one axis). Flat and concave
// vertices are not convex, as a mesh's (b3IsConvexVertex).
static inline bool b3IsVoxelVertexConvex( uint8_t octants )
{
	int count = 0;
	int first = -1, second = -1;
	for ( int octant = 0; octant < 8; ++octant )
	{
		if ( octants & ( 1 << octant ) )
		{
			first = count == 0 ? octant : first;
			second = count == 1 ? octant : second;
			count += 1;
		}
	}

	if ( count == 1 )
	{
		return true;
	}

	int differ = first ^ second;
	return count == 2 && ( differ & ( differ - 1 ) ) == 0;
}

// The exposed triangles overlapping local bounds, sorted by key, with their neighbors. The two arrays come from the
// arena, grown as needed. Returns the count.
int b3CollectVoxelContactTriangles( const b3VoxelSection* section, b3AABB localBounds, b3Arena* arena, int** keys,
									b3VoxelTriangle** triangles );

// The exposed triangles overlapping local bounds, for continuous collision and queries.
void b3QueryVoxel( const b3VoxelSection* section, b3AABB localBounds, b3MeshQueryFcn* fcn, void* context );

// Ray cast in the section's frame. The triangleIndex of a hit is a feature key.
b3CastOutput b3RayCastVoxel( const b3VoxelSection* section, const b3RayCastInput* input );

// Does the proxy, in the frame shapeTransform is relative to, touch a box?
bool b3OverlapVoxel( const b3VoxelSection* section, b3Transform shapeTransform, const b3ShapeProxy* proxy );

// Shape cast in the section's frame, against the exposed faces. The triangleIndex of a hit is a feature key.
b3CastOutput b3ShapeCastVoxel( const b3VoxelSection* section, const b3ShapeCastInput* input );

// Character mover planes in the section's frame, from the exposed faces.
int b3CollideMoverAndVoxel( b3PlaneResult* planes, int capacity, const b3VoxelSection* section, const b3Capsule* mover );

// If a reference point of shapeB is inside a box of this section, a manifold pushing it out through
// the nearest open face, in frame B like the mesh manifolds. Returns true if it wrote one.
bool b3ComputeVoxelRescueManifold( const b3VoxelSection* section, const b3Shape* shapeB, b3Transform transformAtoB,
								   b3LocalManifold* manifold, int capacity );

// Whether a point in the section's frame is inside a box of the cell it falls in: this section's or a neighbor's.
bool b3VoxelSolidAt( const b3VoxelSection* section, b3Vec3 point );

// The surface material of a feature key's cell.
const b3SurfaceMaterial* b3GetVoxelMaterial( const b3VoxelSection* section, int key, const b3SurfaceMaterial* fallback );
