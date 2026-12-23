# SDF Converter

A C++ library and command-line tool for converting triangle meshes to Signed
Distance Fields (SDFs) and extracting triangle meshes from SDFs. It uses an
adaptive octree for distance-field evaluation, a KD-tree (nanoflann) for
nearest-neighbor queries, VTK for mesh and image processing, and OpenMP for
parallel voxel evaluation.

## Features

- Mesh-to-SDF conversion on a uniform `vtkImageData` grid with a configurable
  `minVoxelSize`, optional coarsening up to `maxVoxelSize`, and a hard
  `maxGridCells` memory/size budget.
- Adaptive octree acceleration: voxels near the surface use full weighted
  signed-distance evaluation; far voxels use a single nearest-point distance
  and sign lookup.
- Parallel, lock-free voxel writes with deterministic results independent of
  thread count.
- SDF-to-mesh conversion using `vtkFlyingEdges3D`, optional upsampling,
  windowed-sinc smoothing, volume preservation, largest-component extraction,
  and optional cleanup against the original surface.
- Exact-coordinate distance caching for repeated conversions of the same mesh,
  with automatic invalidation when the mesh changes.
- Caller input is never mutated: preprocessing works on an internal copy.
- Command-line validation with clear errors and `--help`.

## Dependencies

- C++17 compiler with OpenMP support
- [Eigen 3](https://eigen.tuxfamily.org/) (`Eigen3::Eigen`)
- [VTK](https://vtk.org/) 9.x with the `CommonCore`, `CommonDataModel`,
  `FiltersCore`, `ImagingCore`, and `IOGeometry` modules (tests and benchmarks
  also use `FiltersSources`)
- [nanoflann](https://github.com/jlblancoc/nanoflann) (vendored in
  `SDFConverter/nanoflann.hpp`)

OpenVDB, TBB, HWLOC, and PkgConfig are **not** required by the project.

## Building

The build is location-independent: point CMake at your VTK and Eigen
installations instead of editing hard-coded paths.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="<your-prefix>" \
  -DVTK_DIR="<your-prefix>/lib/cmake/vtk-<version>"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Typical installations:

- **vcpkg** (Windows): pass
  `-DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake` after
  installing `vtk[eigen]`, `eigen3`, and the required VTK default features.
  The vcpkg toolchain is optional and no longer hard-coded.
- **Conda / micromamba**: install `vtk-base`, `eigen`, and their development
  dependencies (`libboost-devel`, `tbb-devel`, `liblzma-devel`, `expat`), then
  pass the environment's `Library` directory as `CMAKE_PREFIX_PATH` and the
  matching `VTK_DIR` on Windows.
- **Linux/macOS package managers**: install VTK and Eigen development
  packages and pass the normal `CMAKE_PREFIX_PATH` if they are not in a
  standard system location.

On Windows with the Visual Studio build tools, run CMake from a developer
prompt (or after `vcvars64.bat`). The included presets provide Ninja
debug/release configurations:

```bash
cmake --preset x64-release -DCMAKE_PREFIX_PATH="<your-prefix>" \
  -DVTK_DIR="<your-prefix>/lib/cmake/vtk-<version>"
cmake --build --preset x64-release
ctest --test-dir out/build/x64-release --output-on-failure
```

Build options:

- `-DBUILD_TESTING=ON|OFF` (default `ON`): build and register the CTest
  regression and CLI tests.
- `-DSDF_BUILD_BENCHMARKS=ON|OFF` (default `ON`): build
  `sdf_converter_bench`.

The build produces:

- `SDFConverterCore`: static library containing the reusable conversion code.
- `SDFConverter`: command-line executable.
- `sdf_converter_tests`: CTest regression suite.
- `sdf_converter_bench`: benchmark executable.

On Windows, runtime DLLs from linked targets are copied next to each
executable automatically.

## Command Line Usage

```bash
./SDFConverter <input_stl> <output_stl> [options]
```

Run `./SDFConverter --help` for the built-in option list. Numeric options are
validated and invalid values or unknown options fail with a non-zero exit code.

| Option | Default | Description |
| --- | --- | --- |
| `--upsample-factor <n>` | `1` | Integer magnification factor before isosurface extraction |
| `--min-voxel-size <n>` | `0.051` | Target SDF voxel spacing and minimum octree leaf size |
| `--max-voxel-size <n>` | `4.50` | Maximum spacing allowed when coarsening to satisfy `maxGridCells` |
| `--adaptivity-factor <n>` | `0.8` | Octree transition-band sensitivity in `(0, 1]` |
| `--num-threads <n>` | `10` | Number of OpenMP threads |
| `--max-depth <n>` | `18` | Maximum adaptive-octree depth |
| `--surface-band <n>` | `2.0` | Near-surface refinement band width multiplier |
| `--iso-value <n>` | `0.0` | Isosurface extraction threshold |
| `--surface-offset <n>` | `0.0` | Signed distance offset; positive values expand the zero surface outward |
| `--smoothing-iterations <n>` | `15` | Windowed-sinc smoothing passes (`0` disables smoothing) |
| `--no-preserve-volume` | off | Disable volume preservation after smoothing |
| `--feature-angle <n>` | `60` | Sharp feature angle in degrees |
| `--pass-band <n>` | `0.1` | Windowed-sinc pass band in `(0, 1]` |
| `--max-grid-cells <n>` | `64000000` | Maximum number of output grid points |
| `--no-surface-cleanup` | off | Disable final cleanup against the original surface |
| `--cache` | off | Enable exact-coordinate distance caching for repeated conversions |

The same defaults are defined by `SDFConverter::Parameters`; changing a default
in one place is not required to make the CLI behave differently.

## Library Usage

```cpp
#include "SDFConverter.h"

sdf::SDFConverter::Parameters params;
params.minVoxelSize = 0.05;
params.maxVoxelSize = 0.2;
params.adaptivityFactor = 0.8;
params.numThreads = 8;
params.surfaceOffset = 0.0;

sdf::SDFConverter converter(params);

// Input is copied internally; the caller's mesh is not modified.
vtkSmartPointer<vtkImageData> sdfImage = converter.polyDataToSDF(inputMesh);
vtkSmartPointer<vtkPolyData> outputMesh = converter.sdfToPolyData(sdfImage);
```

`polyDataToSDF` throws `std::invalid_argument` for invalid inputs or
parameters and `std::runtime_error` for processing failures (for example, a
grid that cannot fit within `maxGridCells` even at `maxVoxelSize`).
`sdfToPolyData` throws `std::invalid_argument` for null/invalid images and
`std::runtime_error` when the requested isosurface is absent.

### Parameter Notes

- **Grid sizing**: the grid uses `minVoxelSize` spacing and adds two voxels of
  padding on each side. If the resulting point count exceeds `maxGridCells`,
  spacing is increased up to `maxVoxelSize`; if it still does not fit, an error
  is raised. This avoids unexpectedly huge allocations from a large
  `maxVoxelSize`.
- **Signed distance convention**: values are negative inside a closed mesh and
  positive outside, matching outward point normals. `surfaceOffset` subtracts
  from the signed distance, so a positive offset moves the extracted zero level
  set outward by that distance.
- **Smoothing**: `smoothingIterations`, `featureAngle`, `passBand`, and
  `preserveVolume` are applied when `sdfToPolyData` builds the output mesh.
  `preserveVolume` rescales only closed, manifold meshes; open surfaces such as
  intra-oral scans have no well-defined enclosed volume and are left unscaled.
  `upsampleFactor > 1` resamples the SDF with cubic interpolation before
  extraction.
- **Caching**: `useCache` is disabled by default because a single conversion
  does not reuse samples. When enabled, cache entries are keyed by exact point
  coordinates and cleared automatically if the point/normal cloud changes.

## Testing and Benchmarking

```bash
ctest --test-dir build --output-on-failure
./build/bench/sdf_converter_bench 48 5 4
```

The benchmark runs a sphere-to-SDF-to-mesh round trip with configurable mesh
resolution, repetitions, and thread count, and reports the grid dimensions,
SDF time, meshing time, and total time in milliseconds.

## Performance Notes

- The voxel writer visits each output voxel once in a parallel loop and writes
  directly into the `vtkDoubleArray` storage without locks, atomics, or
  recovery passes.
- Far-from-surface octree leaves store a nearest point index and evaluate in
  O(1); near-surface leaves run the full KD-tree query.
- For repeat conversions, enable `--cache` / `params.useCache`. Leave it off
  for one-off conversions to avoid mutex overhead.
- Tune `minVoxelSize`, `maxVoxelSize`, and `maxGridCells` together to control
  accuracy and memory use.

## Limitations

- Distances are computed to the preprocessed mesh sample points via a KD-tree,
  so very coarse meshes near sharp features are approximated by vertex
  distance.
- Surface cleanup keeps triangles whose vertices are within
  `2 * minVoxelSize` (or offset-aware threshold) of the original mesh and
  discards components not connected to the largest extracted region.
- Only STL files and VTK `vtkImageData`/`vtkPolyData` objects are handled.

## License

See `LICENSE`. The project is distributed under the MIT License.
