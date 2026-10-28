// SPDX-FileCopyrightText: 2026 Low-Drag-MC
// SPDX-License-Identifier: MIT

// MineBox3D: voxel terrain. Not part of upstream Box3D.
//
// A voxel grid is block terrain made of sections of 16 x 16 x 16 unit cells. Each cell holds a
// collider id; a collider is up to B3_MAX_VOXEL_BOXES axis aligned boxes inside the unit cell plus a
// surface material. Every section with something in it is one static body carrying one voxel shape.
// Collision only sees the parts of the box faces that no neighbouring box covers, so a floor of cubes
// behaves like one flat surface, and a body that ends up inside a box is pushed out of the nearest
// open face. Changing a cell is O(1): nothing is rebuilt.
//
// Design: MineBox3D docs/design/01-voxel-terrain.md

#pragma once

#include "base.h"
#include "id.h"
#include "types.h"

#include <stdbool.h>
#include <stdint.h>

/// Cells along one edge of a section.
#define B3_VOXEL_SECTION_SIZE 16

/// Cells in a section.
#define B3_VOXEL_SECTION_CELLS 4096

/// The most boxes a collider can have.
#define B3_MAX_VOXEL_BOXES 64

/// The most colliders a grid can have, collider 0 being empty.
#define B3_MAX_VOXEL_COLLIDERS 65535

/// A voxel grid. Belongs to one world and is only used from the thread that owns that world.
typedef struct b3VoxelGrid b3VoxelGrid;

/// One cell change, in grid cell coordinates.
typedef struct b3VoxelCellEdit
{
	int x, y, z;
	uint16_t collider;
} b3VoxelCellEdit;

typedef struct b3VoxelGridDef
{
	/// The template for every section's shape: filter, events, user data, base material. A section's
	/// own surface materials come from the grid's material table. Must not be a sensor.
	b3ShapeDef shapeDef;

	/// User data for every section's static body.
	void* bodyUserData;

	/// Used internally to detect a valid definition. DO NOT SET.
	int internalValue;
} b3VoxelGridDef;

/// The default grid definition.
B3_API b3VoxelGridDef b3DefaultVoxelGridDef( void );

/// Create a grid for a world. Destroy it with b3DestroyVoxelGrid, before or after the world.
B3_API b3VoxelGrid* b3CreateVoxelGrid( b3WorldId worldId, const b3VoxelGridDef* def );

/// Destroy a grid and, if its world still exists, every section body it made.
B3_API void b3DestroyVoxelGrid( b3VoxelGrid* grid );

/// Add a surface material and return its index.
B3_API int b3VoxelGrid_AddMaterial( b3VoxelGrid* grid, b3SurfaceMaterial material );

/// Add a collider and return its id, 1 or more. Boxes are in the unit cell, [0, 1] on each axis, and
/// must not overlap each other (they may touch). Returns 0 if the collider is invalid or the table is full.
B3_API int b3VoxelGrid_AddCollider( b3VoxelGrid* grid, const b3AABB* boxes, int boxCount, int materialIndex );

/// The number of colliders, counting the empty collider 0.
B3_API int b3VoxelGrid_GetColliderCount( const b3VoxelGrid* grid );

/// Replace a whole section. The cells are B3_VOXEL_SECTION_CELLS collider ids indexed
/// x + 16 * z + 256 * y. NULL or all empty removes the section. Not during a step.
B3_API void b3VoxelGrid_SetSection( b3VoxelGrid* grid, int sectionX, int sectionY, int sectionZ, const uint16_t* cells );

/// Change cells. A cell in a section that does not exist yet creates it. Bodies touching or resting on
/// changed cells are woken and see the change on the next step. Not during a step.
B3_API void b3VoxelGrid_SetCells( b3VoxelGrid* grid, const b3VoxelCellEdit* edits, int count );

/// The collider in a cell, 0 if empty or the section does not exist.
B3_API uint16_t b3VoxelGrid_GetCell( const b3VoxelGrid* grid, int x, int y, int z );

/// Does this section exist?
B3_API bool b3VoxelGrid_HasSection( const b3VoxelGrid* grid, int sectionX, int sectionY, int sectionZ );

/// The number of sections.
B3_API int b3VoxelGrid_GetSectionCount( const b3VoxelGrid* grid );

/// What contacts see of a section: the exposed triangles overlapping localBounds (section coordinates,
/// 0 to 16), nine floats each into vertices and b3MeshEdgeFlags into flags, up to capacity. Returns how many
/// there are, which may be more. For debug drawing and tests; it works the triangles out again each call.
B3_API int b3VoxelGrid_CollectTriangles( const b3VoxelGrid* grid, int sectionX, int sectionY, int sectionZ, b3AABB localBounds,
										 float* vertices, uint8_t* flags, int capacity );

/// The shape of a section, b3_nullShapeId if it does not exist.
B3_API b3ShapeId b3VoxelGrid_GetSectionShape( const b3VoxelGrid* grid, int sectionX, int sectionY, int sectionZ );

/// The grid cell a contact point, query result or event on a voxel shape refers to, from its triangleIndex. False for
/// a shape that is not voxel terrain or no longer exists. Like every call on a shape, only from the thread using its
/// world: ids from a query or event of the same world.
B3_API bool b3Shape_GetVoxelCell( b3ShapeId shapeId, int triangleIndex, int* x, int* y, int* z );
