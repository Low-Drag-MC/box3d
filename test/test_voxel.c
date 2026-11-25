// SPDX-FileCopyrightText: 2026 Low-Drag-MC
// SPDX-License-Identifier: MIT

// MineBox3D: voxel terrain internals. Collisions are tested from the Java side; these pin what they rest on.

#include "arena_allocator.h"
#include "physics_world.h"
#include "shape.h"
#include "test_macros.h"
#include "voxel.h"

#include "box3d/box3d.h"
#include "box3d/voxel.h"

#include <math.h>

static b3VoxelGrid* MakeGrid( b3WorldId worldId )
{
	b3VoxelGridDef def = b3DefaultVoxelGridDef();
	b3VoxelGrid* grid = b3CreateVoxelGrid( worldId, &def );
	b3VoxelGrid_AddMaterial( grid, b3DefaultSurfaceMaterial() );
	return grid;
}

static const b3VoxelSection* SectionOf( b3VoxelGrid* grid, int sx, int sy, int sz )
{
	b3ShapeId id = b3VoxelGrid_GetSectionShape( grid, sx, sy, sz );
	b3World* world = b3GetWorld( id.world0 );
	b3Shape* shape = b3Array_Get( world->shapes, id.index1 - 1 );
	return shape->voxel;
}

static int AddBox( b3VoxelGrid* grid, b3Vec3 lower, b3Vec3 upper )
{
	b3AABB box = { lower, upper };
	return b3VoxelGrid_AddCollider( grid, &box, 1, 0 );
}

static void Set( b3VoxelGrid* grid, int x, int y, int z, int collider )
{
	b3VoxelCellEdit edit = { x, y, z, (uint16_t)collider };
	b3VoxelGrid_SetCells( grid, &edit, 1 );
}

// Whether triangle t is on the top face of cell (x, z)
static bool OnTopOf( const b3VoxelTriangle* t, int x, int z )
{
	b3Vec3 n = b3MakeNormalFromPoints( t->vertices[0], t->vertices[1], t->vertices[2] );
	float cx = ( t->vertices[0].x + t->vertices[1].x + t->vertices[2].x ) / 3.0f;
	float cz = ( t->vertices[0].z + t->vertices[1].z + t->vertices[2].z ) / 3.0f;
	return n.y > 0.99f && x < cx && cx < x + 1 && z < cz && cz < z + 1;
}

// Far outside the sections the lookup reaches, and NaN, are not solid; next door is
static int SolidAtStaysInReach( void )
{
	b3WorldDef worldDef = b3DefaultWorldDef();
	b3WorldId worldId = b3CreateWorld( &worldDef );
	b3VoxelGrid* grid = MakeGrid( worldId );
	int full = AddBox( grid, b3Vec3_zero, b3Vec3_one );
	Set( grid, 8, 8, 8, full );
	Set( grid, 20, 8, 8, full );
	const b3VoxelSection* section = SectionOf( grid, 0, 0, 0 );

	ENSURE( b3VoxelSolidAt( section, ( b3Vec3 ){ 8.5f, 8.5f, 8.5f } ) );
	ENSURE( b3VoxelSolidAt( section, ( b3Vec3 ){ 20.5f, 8.5f, 8.5f } ) );
	ENSURE( b3VoxelSolidAt( section, ( b3Vec3 ){ 8.5f, -40.0f, 8.5f } ) == false );
	ENSURE( b3VoxelSolidAt( section, ( b3Vec3 ){ 1000.0f, 8.5f, 8.5f } ) == false );
	ENSURE( b3VoxelSolidAt( section, ( b3Vec3 ){ 8.5f, 8.5f, NAN } ) == false );

	b3DestroyVoxelGrid( grid );
	b3DestroyWorld( worldId );
	return 0;
}

// The +x edge of a floor top at a drop, with a box above the drop along a quarter of the edge, away from its middle: a
// wall rises along some of it, so the edge is concave
static int AWallAlongPartOfAnEdgeMakesItConcave( void )
{
	b3WorldDef worldDef = b3DefaultWorldDef();
	b3WorldId worldId = b3CreateWorld( &worldDef );
	b3VoxelGrid* grid = MakeGrid( worldId );
	int full = AddBox( grid, b3Vec3_zero, b3Vec3_one );
	int post = AddBox( grid, b3Vec3_zero, ( b3Vec3 ){ 0.5f, 1.0f, 0.25f } );
	Set( grid, 4, 4, 4, full );
	Set( grid, 5, 5, 4, post );
	const b3VoxelSection* section = SectionOf( grid, 0, 0, 0 );

	b3Arena arena = b3CreateArena( 1 << 16 );
	int* keys;
	b3VoxelTriangle* triangles;
	b3AABB bounds = { { 3.5f, 4.5f, 3.5f }, { 5.5f, 5.5f, 5.5f } };
	int count = b3CollectVoxelContactTriangles( section, bounds, &arena, &keys, &triangles );

	bool found = false;
	for ( int i = 0; i < count; ++i )
	{
		const b3VoxelTriangle* top = triangles + i;
		for ( int e = 0; e < 3 && OnTopOf( top, 4, 4 ); ++e )
		{
			if ( top->vertices[e].x == 5.0f && top->vertices[( e + 1 ) % 3].x == 5.0f )
			{
				b3Vec3 n = top->neighborNormals[e];
				ENSURE( n.x == -1.0f && n.y == 0.0f && n.z == 0.0f );
				found = true;
			}
		}
	}
	ENSURE( found );

	b3DestroyArena( &arena );
	b3DestroyVoxelGrid( grid );
	b3DestroyWorld( worldId );
	return 0;
}

// A lone block's top corners are convex; a point inside a floor is flat, not convex, with only the face's normal in its
// cone
static int VertexOctants( void )
{
	b3WorldDef worldDef = b3DefaultWorldDef();
	b3WorldId worldId = b3CreateWorld( &worldDef );
	b3VoxelGrid* grid = MakeGrid( worldId );
	int full = AddBox( grid, b3Vec3_zero, b3Vec3_one );
	Set( grid, 2, 2, 2, full );
	for ( int x = 6; x < 9; ++x )
	{
		for ( int z = 6; z < 9; ++z )
		{
			Set( grid, x, 2, z, full );
		}
	}
	const b3VoxelSection* section = SectionOf( grid, 0, 0, 0 );

	b3Arena arena = b3CreateArena( 1 << 16 );
	int* keys;
	b3VoxelTriangle* triangles;
	b3AABB bounds = { { 1.5f, 2.5f, 1.5f }, { 9.5f, 3.5f, 9.5f } };
	int count = b3CollectVoxelContactTriangles( section, bounds, &arena, &keys, &triangles );

	b3Vec3 tilted = b3Normalize( ( b3Vec3 ){ 0.2f, 1.0f, 0.0f } );
	int lone = 0, middle = 0;
	for ( int i = 0; i < count; ++i )
	{
		const b3VoxelTriangle* t = triangles + i;
		for ( int v = 0; v < 3 && OnTopOf( t, 2, 2 ); ++v )
		{
			ENSURE( b3IsVoxelVertexConvex( t->vertexOctants[v] ) );
			ENSURE( b3IsInVoxelVertexCone( t->vertexOctants[v], b3Vec3_axisY, 0.0175f ) );
			lone += 1;
		}
		for ( int v = 0; v < 3 && OnTopOf( t, 7, 7 ); ++v )
		{
			ENSURE( b3IsVoxelVertexConvex( t->vertexOctants[v] ) == false );
			ENSURE( b3IsInVoxelVertexCone( t->vertexOctants[v], b3Vec3_axisY, 0.0175f ) );
			ENSURE( b3IsInVoxelVertexCone( t->vertexOctants[v], tilted, 0.0175f ) == false );
			middle += 1;
		}
	}
	ENSURE( lone == 6 && middle == 6 );
	ENSURE( b3IsInVoxelVertexCone( 0, b3Vec3_axisY, 0.0175f ) == false );

	b3DestroyArena( &arena );
	b3DestroyVoxelGrid( grid );
	b3DestroyWorld( worldId );
	return 0;
}

int VoxelTest( void )
{
	RUN_SUBTEST( SolidAtStaysInReach );
	RUN_SUBTEST( AWallAlongPartOfAnEdgeMakesItConcave );
	RUN_SUBTEST( VertexOctants );
	return 0;
}
