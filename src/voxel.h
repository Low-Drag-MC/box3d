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

// The exposed triangles overlapping local bounds, sorted by key, with edge flags and vertex numbers
// that are consistent across the returned set. Returns the count.
int b3CollectVoxelContactTriangles( const b3VoxelSection* section, b3AABB localBounds, int* keys, b3Triangle* triangles,
									int capacity, b3Arena* arena );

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

// The surface material of a feature key's cell.
const b3SurfaceMaterial* b3GetVoxelMaterial( const b3VoxelSection* section, int key, const b3SurfaceMaterial* fallback );
