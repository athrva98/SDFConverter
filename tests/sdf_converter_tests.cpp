#include "SDFConverter.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <vtkCellArray.h>
#include <vtkCleanPolyData.h>
#include <vtkCubeSource.h>
#include <vtkDoubleArray.h>
#include <vtkImageData.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkSphereSource.h>
#include <vtkTriangleFilter.h>

namespace {

int g_failures = 0;

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: "      \
                      << #condition << std::endl;                               \
            ++g_failures;                                                       \
        }                                                                       \
    } while (0)

#define CHECK_NEAR(actual, expected, tolerance)                                 \
    do {                                                                        \
        const double a_ = static_cast<double>(actual);                          \
        const double e_ = static_cast<double>(expected);                        \
        const double t_ = static_cast<double>(tolerance);                       \
        if (!(std::fabs(a_ - e_) <= t_)) {                                      \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK_NEAR failed: " \
                      << #actual << " = " << a_ << ", expected " << e_          \
                      << " +/- " << t_ << std::endl;                            \
            ++g_failures;                                                       \
        }                                                                       \
    } while (0)

template <typename Exception, typename Fn>
void checkThrows(const char* name, Fn&& fn) {
    try {
        fn();
        std::cerr << "Expected " << name << " to throw" << std::endl;
        ++g_failures;
    } catch (const Exception&) {
        // Expected.
    } catch (const std::exception& e) {
        std::cerr << "Expected " << name << ", got different exception: "
                  << e.what() << std::endl;
        ++g_failures;
    }
}

vtkSmartPointer<vtkPolyData> makeSphere(double radius = 1.0,
                                        int resolution = 24,
                                        double center[3] = nullptr) {
    auto sphere = vtkSmartPointer<vtkSphereSource>::New();
    sphere->SetRadius(radius);
    if (center) {
        sphere->SetCenter(center);
    } else {
        sphere->SetCenter(0.0, 0.0, 0.0);
    }
    sphere->SetThetaResolution(resolution);
    sphere->SetPhiResolution(resolution);
    sphere->Update();

    auto clean = vtkSmartPointer<vtkCleanPolyData>::New();
    clean->SetInputConnection(sphere->GetOutputPort());
    clean->Update();

    auto tri = vtkSmartPointer<vtkTriangleFilter>::New();
    tri->SetInputData(clean->GetOutput());
    tri->Update();

    auto mesh = vtkSmartPointer<vtkPolyData>::New();
    mesh->DeepCopy(tri->GetOutput());
    return mesh;
}

sdf::SDFConverter::Parameters testParams(double spacing = 0.1,
                                         int threads = 2) {
    sdf::SDFConverter::Parameters params;
    params.minVoxelSize = spacing;
    params.maxVoxelSize = spacing;
    params.numThreads = threads;
    params.maxDepth = 12;
    params.surfaceBand = 2.0;
    params.smoothingIterations = 5;
    params.preserveVolume = true;
    params.isSurfaceMesh = true;
    params.useCache = false;
    params.maxGridCells = 4000000;
    return params;
}

void testParameterValidation() {
    sdf::SDFConverter::Parameters params;
    params.minVoxelSize = 0.0;
    checkThrows<std::invalid_argument>("zero minVoxelSize",
        [&] { sdf::SDFConverter c(params); });

    params = sdf::SDFConverter::Parameters();
    params.maxVoxelSize = 0.01;
    params.minVoxelSize = 0.1;
    checkThrows<std::invalid_argument>("maxVoxelSize < minVoxelSize",
        [&] { sdf::SDFConverter c(params); });

    params = sdf::SDFConverter::Parameters();
    params.numThreads = 0;
    checkThrows<std::invalid_argument>("zero threads",
        [&] { sdf::SDFConverter c(params); });

    params = sdf::SDFConverter::Parameters();
    params.adaptivityFactor = 1.5;
    checkThrows<std::invalid_argument>("bad adaptivity",
        [&] { sdf::SDFConverter c(params); });

    params = sdf::SDFConverter::Parameters();
    params.surfaceBand = 0.0;
    checkThrows<std::invalid_argument>("zero surfaceBand",
        [&] { sdf::SDFConverter c(params); });

    params = sdf::SDFConverter::Parameters();
    params.passBand = 0.0;
    checkThrows<std::invalid_argument>("zero passBand",
        [&] { sdf::SDFConverter c(params); });

    params = sdf::SDFConverter::Parameters();
    params.maxGridCells = 0;
    checkThrows<std::invalid_argument>("zero maxGridCells",
        [&] { sdf::SDFConverter c(params); });
}

void testInvalidInputs() {
    auto params = testParams();
    sdf::SDFConverter converter(params);

    checkThrows<std::invalid_argument>("null mesh",
        [&] { converter.polyDataToSDF(nullptr); });

    auto empty = vtkSmartPointer<vtkPolyData>::New();
    checkThrows<std::invalid_argument>("empty mesh",
        [&] { converter.polyDataToSDF(empty); });

    auto noPolys = makeSphere(1.0, 12);
    auto pointsOnly = vtkSmartPointer<vtkPolyData>::New();
    pointsOnly->SetPoints(noPolys->GetPoints());
    checkThrows<std::runtime_error>("points without polygons",
        [&] { converter.polyDataToSDF(pointsOnly); });

    checkThrows<std::invalid_argument>("null image",
        [&] { converter.sdfToPolyData(nullptr); });

    auto noScalars = vtkSmartPointer<vtkImageData>::New();
    noScalars->SetDimensions(4, 4, 4);
    checkThrows<std::invalid_argument>("image without scalars",
        [&] { converter.sdfToPolyData(noScalars); });

    auto tooSmall = vtkSmartPointer<vtkImageData>::New();
    tooSmall->SetDimensions(1, 4, 4);
    auto scalars = vtkSmartPointer<vtkDoubleArray>::New();
    scalars->SetNumberOfTuples(16);
    tooSmall->GetPointData()->SetScalars(scalars);
    checkThrows<std::invalid_argument>("image dimensions too small",
        [&] { converter.sdfToPolyData(tooSmall); });

    auto constant = vtkSmartPointer<vtkImageData>::New();
    constant->SetDimensions(4, 4, 4);
    constant->SetOrigin(-1.0, -1.0, -1.0);
    constant->SetSpacing(2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0);
    auto ones = vtkSmartPointer<vtkDoubleArray>::New();
    ones->SetNumberOfTuples(64);
    ones->FillValue(1.0);
    constant->GetPointData()->SetScalars(ones);
    checkThrows<std::runtime_error>("isosurface not present",
        [&] { converter.sdfToPolyData(constant); });
}

void testSphereRoundTripAndSigns() {
    auto params = testParams(0.1);
    sdf::SDFConverter converter(params);
    auto sphere = makeSphere(1.0, 32);

    auto sdf = converter.polyDataToSDF(sphere);
    CHECK(sdf != nullptr);

    int dims[3] = {0, 0, 0};
    double origin[3] = {0, 0, 0};
    double spacing[3] = {0, 0, 0};
    sdf->GetDimensions(dims);
    sdf->GetOrigin(origin);
    sdf->GetSpacing(spacing);
    CHECK(dims[0] >= 2 && dims[1] >= 2 && dims[2] >= 2);
    CHECK_NEAR(spacing[0], 0.1, 1e-12);
    CHECK_NEAR(spacing[1], 0.1, 1e-12);
    CHECK_NEAR(spacing[2], 0.1, 1e-12);

    double bounds[6];
    sdf->GetBounds(bounds);
    CHECK(bounds[0] < -1.0 && bounds[1] > 1.0);
    CHECK(bounds[2] < -1.0 && bounds[3] > 1.0);
    CHECK(bounds[4] < -1.0 && bounds[5] > 1.0);

    auto* scalars = vtkDoubleArray::SafeDownCast(sdf->GetPointData()->GetScalars());
    CHECK(scalars != nullptr);
    CHECK(scalars->GetNumberOfTuples() ==
          static_cast<vtkIdType>(dims[0]) * dims[1] * dims[2]);

    const double centerValue = sdf->GetScalarComponentAsDouble(
        dims[0] / 2, dims[1] / 2, dims[2] / 2, 0);
    CHECK(centerValue < -0.8);

    const double outsideValue = sdf->GetScalarComponentAsDouble(0, 0, 0, 0);
    CHECK(outsideValue > 0.0);

    // Every sample must be finite.
    vtkIdType finiteCount = 0;
    for (vtkIdType i = 0; i < scalars->GetNumberOfTuples(); ++i) {
        if (std::isfinite(scalars->GetValue(i))) {
            ++finiteCount;
        }
    }
    CHECK(finiteCount == scalars->GetNumberOfTuples());

    auto mesh = converter.sdfToPolyData(sdf);
    CHECK(mesh != nullptr);
    CHECK(mesh->GetNumberOfPoints() > 0);
    CHECK(mesh->GetNumberOfPolys() > 0);
    CHECK(mesh->GetPointData()->GetNormals() != nullptr);

    double sumRadius = 0.0;
    const vtkIdType n = mesh->GetNumberOfPoints();
    for (vtkIdType i = 0; i < n; ++i) {
        double p[3];
        mesh->GetPoint(i, p);
        sumRadius += std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    }
    CHECK_NEAR(sumRadius / static_cast<double>(n), 1.0, 0.08);
}

void testSurfaceOffset() {
    auto params = testParams(0.1);
    params.surfaceOffset = 0.1;
    sdf::SDFConverter converter(params);
    auto sphere = makeSphere(1.0, 32);

    auto sdf = converter.polyDataToSDF(sphere);
    int dims[3];
    sdf->GetDimensions(dims);
    const double centerValue = sdf->GetScalarComponentAsDouble(
        dims[0] / 2, dims[1] / 2, dims[2] / 2, 0);
    CHECK_NEAR(centerValue, -1.1, 0.08);

    auto mesh = converter.sdfToPolyData(sdf);
    CHECK(mesh != nullptr && mesh->GetNumberOfPoints() > 0);
    double sumRadius = 0.0;
    const vtkIdType n = mesh->GetNumberOfPoints();
    for (vtkIdType i = 0; i < n; ++i) {
        double p[3];
        mesh->GetPoint(i, p);
        sumRadius += std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    }
    CHECK_NEAR(sumRadius / static_cast<double>(n), 1.1, 0.1);
}

void testCacheInvalidation() {
    auto params = testParams(0.12);
    params.useCache = true;
    sdf::SDFConverter cachedConverter(params);

    auto big = makeSphere(1.0, 24);
    auto bigSdf = cachedConverter.polyDataToSDF(big);
    int dims[3];
    bigSdf->GetDimensions(dims);
    const double bigCenter = bigSdf->GetScalarComponentAsDouble(
        dims[0] / 2, dims[1] / 2, dims[2] / 2, 0);
    CHECK(bigCenter < -0.8);

    auto small = makeSphere(0.5, 24);
    auto smallSdf = cachedConverter.polyDataToSDF(small);
    smallSdf->GetDimensions(dims);
    const double smallCenter = smallSdf->GetScalarComponentAsDouble(
        dims[0] / 2, dims[1] / 2, dims[2] / 2, 0);
    CHECK(smallCenter > -0.7);
    CHECK(smallCenter < -0.3);

    // Cache should not change results relative to the uncached computation.
    params.useCache = false;
    sdf::SDFConverter uncachedConverter(params);
    auto bigUncached = uncachedConverter.polyDataToSDF(big);
    bigUncached->GetDimensions(dims);
    CHECK_NEAR(bigCenter,
               bigUncached->GetScalarComponentAsDouble(
                   dims[0] / 2, dims[1] / 2, dims[2] / 2, 0),
               1e-9);
}

void testStaleBoundaryDataIsReplaced() {
    auto params = testParams(0.1);
    params.isSurfaceMesh = true;
    sdf::SDFConverter converter(params);

    auto big = makeSphere(1.0, 24);
    auto bigSdf = converter.polyDataToSDF(big);
    auto bigMesh = converter.sdfToPolyData(bigSdf);
    CHECK(bigMesh != nullptr && bigMesh->GetNumberOfPoints() > 0);

    auto small = makeSphere(0.5, 24);
    auto smallSdf = converter.polyDataToSDF(small);
    auto smallMesh = converter.sdfToPolyData(smallSdf);
    CHECK(smallMesh != nullptr && smallMesh->GetNumberOfPoints() > 0);

    double sumRadius = 0.0;
    const vtkIdType n = smallMesh->GetNumberOfPoints();
    for (vtkIdType i = 0; i < n; ++i) {
        double p[3];
        smallMesh->GetPoint(i, p);
        sumRadius += std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    }
    CHECK_NEAR(sumRadius / static_cast<double>(n), 0.5, 0.08);
}

void testCallerMeshIsNotMutated() {
    auto params = testParams(0.1);
    sdf::SDFConverter converter(params);
    auto sphere = makeSphere(1.0, 16);

    // Add deliberately unnormalized normals to detect in-place normalization.
    vtkDataArray* normals = sphere->GetPointData()->GetNormals();
    CHECK(normals != nullptr);
    for (vtkIdType i = 0; i < normals->GetNumberOfTuples(); ++i) {
        double n[3];
        normals->GetTuple(i, n);
        normals->SetTuple3(i, n[0] * 3.0, n[1] * 3.0, n[2] * 3.0);
    }
    sphere->Modified();

    std::vector<double> originalPoints;
    std::vector<double> originalNormals;
    for (vtkIdType i = 0; i < sphere->GetNumberOfPoints(); ++i) {
        double p[3];
        sphere->GetPoint(i, p);
        originalPoints.insert(originalPoints.end(), p, p + 3);
        double n[3];
        normals->GetTuple(i, n);
        originalNormals.insert(originalNormals.end(), n, n + 3);
    }

    auto sdf = converter.polyDataToSDF(sphere);
    CHECK(sdf != nullptr);

    CHECK(sphere->GetNumberOfPoints() * 3 ==
          static_cast<vtkIdType>(originalPoints.size()));
    CHECK(sphere->GetPointData()->GetNormals()->GetNumberOfTuples() ==
          sphere->GetNumberOfPoints());
    for (vtkIdType i = 0; i < sphere->GetNumberOfPoints(); ++i) {
        double p[3];
        sphere->GetPoint(i, p);
        for (int d = 0; d < 3; ++d) {
            CHECK_NEAR(p[d], originalPoints[static_cast<size_t>(i * 3 + d)], 1e-12);
        }
        double n[3];
        sphere->GetPointData()->GetNormals()->GetTuple(i, n);
        for (int d = 0; d < 3; ++d) {
            CHECK_NEAR(n[d],
                       originalNormals[static_cast<size_t>(i * 3 + d)],
                       1e-6);
        }
        const double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        // Original scaled normals must remain scaled (length ~3).
        CHECK_NEAR(len, 3.0, 1e-4);
    }
}

void testSmallTriangleAndFlatGeometry() {
    auto params = testParams(0.25);
    sdf::SDFConverter converter(params);

    auto polydata = vtkSmartPointer<vtkPolyData>::New();
    auto points = vtkSmartPointer<vtkPoints>::New();
    points->InsertNextPoint(0.0, 0.0, 0.0);
    points->InsertNextPoint(1.0, 0.0, 0.0);
    points->InsertNextPoint(0.0, 1.0, 0.0);
    auto polys = vtkSmartPointer<vtkCellArray>::New();
    const vtkIdType ids[3] = {0, 1, 2};
    polys->InsertNextCell(3, ids);
    polydata->SetPoints(points);
    polydata->SetPolys(polys);

    auto sdf = converter.polyDataToSDF(polydata);
    int dims[3];
    sdf->GetDimensions(dims);
    CHECK(dims[0] >= 2 && dims[1] >= 2 && dims[2] >= 2);

    auto* scalars = vtkDoubleArray::SafeDownCast(sdf->GetPointData()->GetScalars());
    CHECK(scalars != nullptr);
    for (vtkIdType i = 0; i < scalars->GetNumberOfTuples(); ++i) {
        CHECK(std::isfinite(scalars->GetValue(i)));
    }

    auto cube = vtkSmartPointer<vtkCubeSource>::New();
    cube->SetXLength(1.0);
    cube->SetYLength(1.0);
    cube->SetZLength(1.0);
    cube->Update();
    auto cubeSdf = converter.polyDataToSDF(cube->GetOutput());
    CHECK(cubeSdf != nullptr);
    cubeSdf->GetDimensions(dims);
    CHECK(dims[0] >= 2 && dims[1] >= 2 && dims[2] >= 2);
}

void testIsoValueUpsamplingAndNoSmoothing() {
    auto params = testParams(0.15);
    params.isoValue = 0.1;
    params.upsampleFactor = 2;
    params.smoothingIterations = 0;
    params.preserveVolume = false;
    params.isSurfaceMesh = false;
    sdf::SDFConverter converter(params);
    auto sphere = makeSphere(1.0, 24);

    auto sdf = converter.polyDataToSDF(sphere);
    CHECK(sdf != nullptr);
    auto mesh = converter.sdfToPolyData(sdf);
    CHECK(mesh != nullptr && mesh->GetNumberOfPoints() > 0);
    CHECK(mesh->GetNumberOfPolys() > 0);

    double sumRadius = 0.0;
    const vtkIdType n = mesh->GetNumberOfPoints();
    for (vtkIdType i = 0; i < n; ++i) {
        double p[3];
        mesh->GetPoint(i, p);
        sumRadius += std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    }
    CHECK_NEAR(sumRadius / static_cast<double>(n), 1.1, 0.12);
}

void testGridBudget() {
    auto params = testParams(0.01);
    params.maxVoxelSize = 0.25;
    params.maxGridCells = 5000;
    sdf::SDFConverter converter(params);
    auto sphere = makeSphere(1.0, 16);

    auto sdf = converter.polyDataToSDF(sphere);
    int dims[3];
    sdf->GetDimensions(dims);
    const size_t cells = static_cast<size_t>(dims[0]) *
                         static_cast<size_t>(dims[1]) *
                         static_cast<size_t>(dims[2]);
    CHECK(cells <= params.maxGridCells);

    auto impossible = testParams(0.01);
    impossible.maxVoxelSize = 0.25;
    impossible.maxGridCells = 8;
    sdf::SDFConverter impossibleConverter(impossible);
    checkThrows<std::runtime_error>("impossible grid budget",
        [&] { impossibleConverter.polyDataToSDF(sphere); });
}

vtkSmartPointer<vtkPolyData> makeOpenHemisphere(double radius = 1.0,
                                                int resolution = 24) {
    auto sphere = makeSphere(radius, resolution);
    auto open = vtkSmartPointer<vtkPolyData>::New();
    open->SetPoints(sphere->GetPoints());
    auto polys = vtkSmartPointer<vtkCellArray>::New();
    vtkCellArray* sourcePolys = sphere->GetPolys();
    sourcePolys->InitTraversal();
    vtkIdType npts = 0;
    const vtkIdType* ids = nullptr;
    while (sourcePolys->GetNextCell(npts, ids)) {
        bool upper = true;
        for (vtkIdType k = 0; k < npts; ++k) {
            double p[3];
            sphere->GetPoint(ids[k], p);
            if (p[2] < -1e-6) {
                upper = false;
                break;
            }
        }
        if (upper) {
            polys->InsertNextCell(npts, ids);
        }
    }
    open->SetPolys(polys);
    return open;
}

void testOpenMeshDoesNotGetVolumeRescaled() {
    auto params = testParams(0.15);
    params.smoothingIterations = 10;
    params.preserveVolume = true;
    params.isSurfaceMesh = false;
    auto open = makeOpenHemisphere(1.0, 24);

    sdf::SDFConverter preservedConverter(params);
    auto preservedMesh =
        preservedConverter.sdfToPolyData(preservedConverter.polyDataToSDF(open));
    CHECK(preservedMesh != nullptr && preservedMesh->GetNumberOfPoints() > 0);
    CHECK(preservedMesh->GetNumberOfPolys() > 0);

    params.preserveVolume = false;
    sdf::SDFConverter plainConverter(params);
    auto plainMesh =
        plainConverter.sdfToPolyData(plainConverter.polyDataToSDF(open));
    CHECK(plainMesh != nullptr && plainMesh->GetNumberOfPoints() > 0);

    // For an open surface, volume preservation must be a no-op.
    CHECK(preservedMesh->GetNumberOfPoints() == plainMesh->GetNumberOfPoints());
    const vtkIdType n = std::min(preservedMesh->GetNumberOfPoints(),
                                 plainMesh->GetNumberOfPoints());
    double maxDelta = 0.0;
    for (vtkIdType i = 0; i < n; ++i) {
        double a[3];
        double b[3];
        preservedMesh->GetPoint(i, a);
        plainMesh->GetPoint(i, b);
        for (int d = 0; d < 3; ++d) {
            maxDelta = std::max(maxDelta, std::fabs(a[d] - b[d]));
        }
    }
    CHECK_NEAR(maxDelta, 0.0, 1e-9);

    double sumRadius = 0.0;
    for (vtkIdType i = 0; i < n; ++i) {
        double p[3];
        preservedMesh->GetPoint(i, p);
        sumRadius += std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    }
    CHECK_NEAR(sumRadius / static_cast<double>(n), 0.98, 0.1);
}

void testThreadCountIndependence() {
    auto paramsSingle = testParams(0.15, 1);
    auto paramsMulti = testParams(0.15, 4);
    sdf::SDFConverter single(paramsSingle);
    sdf::SDFConverter multi(paramsMulti);
    auto sphere = makeSphere(1.0, 24);

    auto sdf1 = single.polyDataToSDF(sphere);
    auto sdf4 = multi.polyDataToSDF(sphere);
    int d1[3], d4[3];
    sdf1->GetDimensions(d1);
    sdf4->GetDimensions(d4);
    CHECK(d1[0] == d4[0] && d1[1] == d4[1] && d1[2] == d4[2]);

    auto* s1 = vtkDoubleArray::SafeDownCast(sdf1->GetPointData()->GetScalars());
    auto* s4 = vtkDoubleArray::SafeDownCast(sdf4->GetPointData()->GetScalars());
    CHECK(s1 != nullptr && s4 != nullptr);
    double maxDiff = 0.0;
    for (vtkIdType i = 0; i < s1->GetNumberOfTuples(); ++i) {
        maxDiff = std::max(maxDiff, std::fabs(s1->GetValue(i) - s4->GetValue(i)));
    }
    CHECK_NEAR(maxDiff, 0.0, 1e-9);
}

} // namespace

int main() {
    const std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"parameter validation", testParameterValidation},
        {"invalid inputs", testInvalidInputs},
        {"sphere roundtrip and signs", testSphereRoundTripAndSigns},
        {"surface offset", testSurfaceOffset},
        {"cache invalidation", testCacheInvalidation},
        {"stale boundary data replaced", testStaleBoundaryDataIsReplaced},
        {"caller mesh not mutated", testCallerMeshIsNotMutated},
        {"small triangle and flat geometry", testSmallTriangleAndFlatGeometry},
        {"iso value, upsampling, no smoothing",
         testIsoValueUpsamplingAndNoSmoothing},
        {"grid budget", testGridBudget},
        {"open mesh is not volume rescaled",
         testOpenMeshDoesNotGetVolumeRescaled},
        {"thread count independence", testThreadCountIndependence},
    };

    for (const auto& test : tests) {
        const int before = g_failures;
        try {
            test.second();
        } catch (const std::exception& e) {
            std::cerr << "Test '" << test.first << "' threw: " << e.what()
                      << std::endl;
            ++g_failures;
        } catch (...) {
            std::cerr << "Test '" << test.first << "' threw unknown exception"
                      << std::endl;
            ++g_failures;
        }
        std::cout << (g_failures == before ? "[PASS] " : "[FAIL] ")
                  << test.first << std::endl;
    }

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed" << std::endl;
        return 1;
    }
    std::cout << "All tests passed" << std::endl;
    return 0;
}
