#include "SDFConverter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <stdexcept>

#include <vtkCellArray.h>
#include <vtkCellLocator.h>
#include <vtkCleanPolyData.h>
#include <vtkDataArray.h>
#include <vtkDoubleArray.h>
#include <vtkFeatureEdges.h>
#include <vtkFlyingEdges3D.h>
#include <vtkImageResample.h>
#include <vtkMassProperties.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyDataConnectivityFilter.h>
#include <vtkPolyDataNormals.h>
#include <vtkTriangleFilter.h>
#include <vtkWindowedSincPolyDataFilter.h>

namespace sdf {

namespace {

DistanceCache::CacheKey makeCacheKey(const Eigen::Vector3d& point) {
    static_assert(sizeof(double) == sizeof(int64_t),
                  "DistanceCache requires 64-bit doubles");
    DistanceCache::CacheKey key{};
    const double coords[3] = {point.x(), point.y(), point.z()};
    int64_t* slots[3] = {&key.x, &key.y, &key.z};
    for (int i = 0; i < 3; ++i) {
        std::memcpy(slots[i], &coords[i], sizeof(double));
    }
    return key;
}

uint64_t cloudSignature(const PointCloudAdapter& cloud) {
    uint64_t hash = 1469598103934665603ULL;
    auto mix = [&hash](uint64_t value) {
        hash ^= value;
        hash *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(cloud.points.size()));
    for (const auto& point : cloud.points) {
        const double values[6] = {
            point.position.x(), point.position.y(), point.position.z(),
            point.normal.x(), point.normal.y(), point.normal.z()
        };
        for (double value : values) {
            uint64_t bits = 0;
            std::memcpy(&bits, &value, sizeof(double));
            mix(bits);
        }
    }
    return hash;
}

bool finitePoint(const double p[3]) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

bool validNormal(const double n[3]) {
    if (!finitePoint(n)) {
        return false;
    }
    const double length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    return std::isfinite(length) && length > 1e-12;
}

} // namespace

size_t DistanceCache::CacheKeyHash::operator()(const CacheKey& key) const noexcept {
    size_t h = std::hash<int64_t>()(key.x);
    h ^= std::hash<int64_t>()(key.y) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>()(key.z) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

bool DistanceCache::tryGet(const CacheKey& key, double& value) {
    std::lock_guard<std::mutex> lock(cacheMutex);
    const auto it = cache.find(key);
    if (it != cache.end()) {
        value = it->second;
        return true;
    }
    return false;
}

void DistanceCache::insert(const CacheKey& key, double value) {
    std::lock_guard<std::mutex> lock(cacheMutex);
    if (cache.size() >= MAX_CACHE_SIZE && cache.find(key) == cache.end()) {
        cache.clear();
    }
    cache[key] = value;
}

void DistanceCache::clear() {
    std::lock_guard<std::mutex> lock(cacheMutex);
    cache.clear();
}

SDFConverter::SDFConverter(const Parameters& parameters) {
    if (!std::isfinite(parameters.minVoxelSize) || parameters.minVoxelSize <= 0.0) {
        throw std::invalid_argument("minVoxelSize must be positive and finite");
    }
    if (!std::isfinite(parameters.maxVoxelSize) || parameters.maxVoxelSize <= 0.0) {
        throw std::invalid_argument("maxVoxelSize must be positive and finite");
    }
    if (parameters.maxVoxelSize < parameters.minVoxelSize) {
        throw std::invalid_argument("maxVoxelSize must be greater than or equal to minVoxelSize");
    }
    if (parameters.numThreads <= 0) {
        throw std::invalid_argument("Thread count must be positive");
    }
    if (!std::isfinite(parameters.adaptivityFactor) ||
        parameters.adaptivityFactor <= 0.0 ||
        parameters.adaptivityFactor > 1.0) {
        throw std::invalid_argument("Adaptivity factor must be in (0, 1]");
    }
    if (!std::isfinite(parameters.surfaceBand) || parameters.surfaceBand <= 0.0) {
        throw std::invalid_argument("surfaceBand must be positive and finite");
    }
    if (parameters.upsampleFactor < 1) {
        throw std::invalid_argument("upsampleFactor must be at least 1");
    }
    if (parameters.smoothingIterations < 0) {
        throw std::invalid_argument("smoothingIterations cannot be negative");
    }
    if (!std::isfinite(parameters.featureAngle) ||
        parameters.featureAngle < 0.0 ||
        parameters.featureAngle > 180.0) {
        throw std::invalid_argument("featureAngle must be between 0 and 180 degrees");
    }
    if (!std::isfinite(parameters.passBand) ||
        parameters.passBand <= 0.0 ||
        parameters.passBand > 1.0) {
        throw std::invalid_argument("passBand must be in (0, 1]");
    }
    if (!std::isfinite(parameters.isoValue)) {
        throw std::invalid_argument("isoValue must be finite");
    }
    if (!std::isfinite(parameters.surfaceOffset)) {
        throw std::invalid_argument("surfaceOffset must be finite");
    }
    if (parameters.maxDepth < 0) {
        throw std::invalid_argument("maxDepth cannot be negative");
    }
    if (parameters.maxGridCells == 0) {
        throw std::invalid_argument("maxGridCells must be positive");
    }

    params = parameters;
}

vtkSmartPointer<vtkImageData> SDFConverter::upsampleSDF(
    vtkSmartPointer<vtkImageData> inputSDF
) const {
    if (!inputSDF) {
        throw std::invalid_argument("Invalid input SDF for upsampling");
    }

    auto resampler = vtkSmartPointer<vtkImageResample>::New();
    resampler->SetInputData(inputSDF);
    resampler->SetAxisMagnificationFactor(0, static_cast<double>(params.upsampleFactor));
    resampler->SetAxisMagnificationFactor(1, static_cast<double>(params.upsampleFactor));
    resampler->SetAxisMagnificationFactor(2, static_cast<double>(params.upsampleFactor));
    resampler->SetInterpolationModeToCubic();
    resampler->Update();

    auto output = vtkSmartPointer<vtkImageData>::New();
    output->DeepCopy(resampler->GetOutput());
    return output;
}

vtkSmartPointer<vtkPolyData> SDFConverter::refineMesh(
    vtkSmartPointer<vtkPolyData> inputMesh
) const {
    if (!inputMesh || inputMesh->GetNumberOfPoints() == 0 || params.smoothingIterations == 0) {
        return inputMesh;
    }

    auto smoothFilter = vtkSmartPointer<vtkWindowedSincPolyDataFilter>::New();
    smoothFilter->SetInputData(inputMesh);
    smoothFilter->SetNumberOfIterations(params.smoothingIterations);
    smoothFilter->SetFeatureAngle(params.featureAngle);
    smoothFilter->SetPassBand(params.passBand);
    smoothFilter->SetBoundarySmoothing(!params.isSurfaceMesh);
    smoothFilter->Update();

    auto smoothed = vtkSmartPointer<vtkPolyData>::New();
    smoothed->DeepCopy(smoothFilter->GetOutput());

    if (params.preserveVolume && smoothed->GetNumberOfPoints() > 0) {
        // Open surfaces (such as intra-oral scans) have no well-defined
        // enclosed volume. Rescaling them around their bounds center would
        // distort the geometry, so only apply volume preservation to closed,
        // manifold meshes.
        auto featureEdges = vtkSmartPointer<vtkFeatureEdges>::New();
        featureEdges->SetInputData(smoothed);
        featureEdges->BoundaryEdgesOn();
        featureEdges->NonManifoldEdgesOn();
        featureEdges->FeatureEdgesOff();
        featureEdges->ManifoldEdgesOff();
        featureEdges->Update();
        const bool closed =
            featureEdges->GetOutput() &&
            featureEdges->GetOutput()->GetNumberOfCells() == 0;

        auto measureVolume = [](vtkPolyData* mesh, double& volume) {
            auto props = vtkSmartPointer<vtkMassProperties>::New();
            props->SetInputData(mesh);
            props->Update();
            volume = props->GetVolume();
            return std::isfinite(volume) && std::fabs(volume) > 1e-12;
        };

        double inputVolume = 0.0;
        double outputVolume = 0.0;
        if (closed &&
            measureVolume(inputMesh, inputVolume) &&
            measureVolume(smoothed, outputVolume)) {
            const double scale = std::cbrt(std::fabs(inputVolume) / std::fabs(outputVolume));
            if (std::isfinite(scale) && scale > 0.0 && scale < 10.0 && scale > 0.1) {
                double bounds[6];
                smoothed->GetBounds(bounds);
                const Eigen::Vector3d center(
                    0.5 * (bounds[0] + bounds[1]),
                    0.5 * (bounds[2] + bounds[3]),
                    0.5 * (bounds[4] + bounds[5])
                );
                vtkPoints* points = smoothed->GetPoints();
                for (vtkIdType i = 0; i < points->GetNumberOfPoints(); ++i) {
                    double p[3];
                    points->GetPoint(i, p);
                    const Eigen::Vector3d scaled =
                        center + scale * (Eigen::Vector3d(p[0], p[1], p[2]) - center);
                    points->SetPoint(i, scaled.x(), scaled.y(), scaled.z());
                }
                smoothed->Modified();
            }
        }
    }

    return smoothed;
}

void SDFConverter::preprocessMesh(vtkSmartPointer<vtkPolyData> polydata) {
    if (!polydata) {
        throw std::runtime_error("Null polydata input");
    }
    if (!polydata->GetPoints() || polydata->GetNumberOfPoints() == 0) {
        throw std::runtime_error("No points in mesh");
    }
    if (!polydata->GetPolys() || polydata->GetNumberOfPolys() == 0) {
        throw std::runtime_error("Mesh has no polygons");
    }

    auto cleaner = vtkSmartPointer<vtkCleanPolyData>::New();
    cleaner->SetInputData(polydata);
    cleaner->Update();
    if (!cleaner->GetOutput() || cleaner->GetOutput()->GetNumberOfPoints() == 0) {
        throw std::runtime_error("Cleaning resulted in empty mesh");
    }
    polydata->DeepCopy(cleaner->GetOutput());

    auto triangulator = vtkSmartPointer<vtkTriangleFilter>::New();
    triangulator->SetInputData(polydata);
    triangulator->Update();
    if (!triangulator->GetOutput() ||
        triangulator->GetOutput()->GetNumberOfPoints() == 0 ||
        triangulator->GetOutput()->GetNumberOfPolys() == 0) {
        throw std::runtime_error("Triangulation failed");
    }
    polydata->DeepCopy(triangulator->GetOutput());

    bool normalsValid = false;
    vtkDataArray* normals = polydata->GetPointData()
        ? polydata->GetPointData()->GetNormals()
        : nullptr;
    if (normals && normals->GetNumberOfTuples() == polydata->GetNumberOfPoints()) {
        normalsValid = true;
        for (vtkIdType i = 0; i < normals->GetNumberOfTuples(); ++i) {
            double n[3];
            normals->GetTuple(i, n);
            if (!validNormal(n)) {
                normalsValid = false;
                break;
            }
            const double length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            n[0] /= length;
            n[1] /= length;
            n[2] /= length;
            normals->SetTuple(i, n);
        }
    }

    if (!normalsValid) {
        auto normalGenerator = vtkSmartPointer<vtkPolyDataNormals>::New();
        normalGenerator->SetInputData(polydata);
        normalGenerator->ComputePointNormalsOn();
        normalGenerator->ComputeCellNormalsOff();
        normalGenerator->SplittingOff();
        normalGenerator->ConsistencyOn();
        normalGenerator->AutoOrientNormalsOff();
        normalGenerator->Update();
        if (!normalGenerator->GetOutput() ||
            !normalGenerator->GetOutput()->GetPointData() ||
            !normalGenerator->GetOutput()->GetPointData()->GetNormals()) {
            throw std::runtime_error("Normal generation failed");
        }
        polydata->DeepCopy(normalGenerator->GetOutput());

        normals = polydata->GetPointData()->GetNormals();
        for (vtkIdType i = 0; i < normals->GetNumberOfTuples(); ++i) {
            double n[3];
            normals->GetTuple(i, n);
            const double length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if (!validNormal(n)) {
                throw std::runtime_error("Normal generation produced an invalid normal");
            }
            n[0] /= length;
            n[1] /= length;
            n[2] /= length;
            normals->SetTuple(i, n);
        }
    }
}

double SDFConverter::computeOptimalGridSize(
    const double bounds[6],
    int dimensions[3],
    double origin[3]
) const {
    const double rawExtent[3] = {
        bounds[1] - bounds[0],
        bounds[3] - bounds[2],
        bounds[5] - bounds[4]
    };
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(rawExtent[i]) || rawExtent[i] < 0.0) {
            throw std::runtime_error("Invalid surface bounds");
        }
    }

    double spacing = params.minVoxelSize;
    const double maxSpacing = params.maxVoxelSize;
    const double budget = static_cast<double>(params.maxGridCells);

    for (int attempt = 0; attempt < 100; ++attempt) {
        const double padding = 2.0 * spacing;
        double dimsD[3] = {0.0, 0.0, 0.0};
        double cells = 1.0;
        bool tooMany = false;

        for (int i = 0; i < 3; ++i) {
            const double extent = rawExtent[i] + 2.0 * padding;
            double intervals = std::ceil(extent / spacing);
            if (intervals < 1.0) {
                intervals = 1.0;
            }
            dimsD[i] = intervals + 1.0;
            if (dimsD[i] > static_cast<double>(std::numeric_limits<int>::max())) {
                tooMany = true;
            }
            cells *= dimsD[i];
            if (!std::isfinite(cells) || cells > budget) {
                tooMany = true;
            }
        }

        if (!tooMany && cells <= budget) {
            int candidateDims[3] = {0, 0, 0};
            size_t product = 1;
            bool fits = true;
            for (int i = 0; i < 3; ++i) {
                if (dimsD[i] > static_cast<double>(std::numeric_limits<int>::max())) {
                    fits = false;
                    break;
                }
                candidateDims[i] = std::max(2, static_cast<int>(dimsD[i]));
                const size_t extent = static_cast<size_t>(candidateDims[i]);
                if (product > std::numeric_limits<size_t>::max() / extent) {
                    fits = false;
                    break;
                }
                product *= extent;
                if (product > params.maxGridCells) {
                    fits = false;
                    break;
                }
            }
            if (fits) {
                for (int i = 0; i < 3; ++i) {
                    dimensions[i] = candidateDims[i];
                    origin[i] = bounds[2 * i] - padding;
                }
                return spacing;
            }
        }

        if (spacing >= maxSpacing * (1.0 - 1e-12)) {
            throw std::runtime_error(
                "SDF grid exceeds maxGridCells even at maxVoxelSize; "
                "increase maxGridCells or maxVoxelSize");
        }

        const double ratio = std::cbrt(cells / budget);
        double next = spacing * std::max(1.02, ratio * 1.01);
        if (!std::isfinite(next) || next <= spacing) {
            next = spacing * 1.05;
        }
        spacing = std::min(maxSpacing, next);
    }

    throw std::runtime_error("Unable to determine SDF grid dimensions");
}

double SDFConverter::computeSignedDistance(
    const Eigen::Vector3d& point,
    const PointCloudAdapter& cloud,
    const KDTreeType& kdtree
) {
    if (cloud.points.empty()) {
        return 0.0;
    }

    const bool cacheable = params.useCache;
    DistanceCache::CacheKey key{};
    if (cacheable) {
        key = makeCacheKey(point);
        double cached = 0.0;
        if (cache.tryGet(key, cached)) {
            return cached;
        }
    }

    const size_t k = std::min<size_t>(5, cloud.points.size());
    size_t retIndex[5] = {0, 0, 0, 0, 0};
    double outDistSqr[5] = {0.0, 0.0, 0.0, 0.0, 0.0};

    nanoflann::KNNResultSet<double> resultSet(k);
    resultSet.init(retIndex, outDistSqr);

    const double queryPt[3] = {point.x(), point.y(), point.z()};
    if (!kdtree.findNeighbors(resultSet, queryPt)) {
        throw std::runtime_error("KD-tree nearest-neighbor search failed");
    }

    const auto& closest = cloud.points[retIndex[0]];
    const Eigen::Vector3d closestDiff = point - closest.position;
    const double distance = std::sqrt(outDistSqr[0]);

    double value = 0.0;
    if (distance < 1e-10) {
        value = -params.surfaceOffset;
    } else {
        const int closestSign = (closestDiff.dot(closest.normal) >= 0.0) ? 1 : -1;
        double signSum = 0.0;
        double weightSum = 0.0;
        const double invBand = 1.0 / params.surfaceBand;

        for (size_t i = 0; i < k; ++i) {
            const auto& neighbor = cloud.points[retIndex[i]];
            const double neighborDistance = std::sqrt(outDistSqr[i]);
            const double weight = std::exp(-neighborDistance * invBand);
            if (weight == 0.0) {
                continue;
            }
            const Eigen::Vector3d diff = point - neighbor.position;
            const int localSign = (diff.dot(neighbor.normal) >= 0.0) ? 1 : -1;
            signSum += weight * static_cast<double>(localSign);
            weightSum += weight;
        }

        double sign = static_cast<double>(closestSign);
        if (weightSum > 0.0) {
            if (signSum > 0.0) {
                sign = 1.0;
            } else if (signSum < 0.0) {
                sign = -1.0;
            }
        }
        value = sign * distance - params.surfaceOffset;
    }

    if (cacheable) {
        cache.insert(key, value);
    }
    return value;
}

vtkSmartPointer<vtkImageData> SDFConverter::createAdaptiveGrid(
    const double origin[3],
    double spacing,
    const int dimensions[3]
) const {
    auto imageData = vtkSmartPointer<vtkImageData>::New();
    imageData->SetDimensions(dimensions);
    imageData->SetOrigin(origin);
    imageData->SetSpacing(spacing, spacing, spacing);

    const size_t total =
        static_cast<size_t>(dimensions[0]) *
        static_cast<size_t>(dimensions[1]) *
        static_cast<size_t>(dimensions[2]);

    auto sdfValues = vtkSmartPointer<vtkDoubleArray>::New();
    sdfValues->SetNumberOfComponents(1);
    sdfValues->SetNumberOfTuples(static_cast<vtkIdType>(total));
    sdfValues->SetName("SDF");
    imageData->GetPointData()->SetScalars(sdfValues);
    return imageData;
}

void SDFConverter::extractBoundaryData(vtkSmartPointer<vtkPolyData> mesh) {
    boundaryData.originalPoints.clear();
    boundaryData.referenceMesh = nullptr;
    boundaryData.keepDistance = 0.0;

    if (!mesh || !mesh->GetPoints()) {
        return;
    }

    const vtkIdType pointCount = mesh->GetNumberOfPoints();
    boundaryData.originalPoints.reserve(static_cast<size_t>(pointCount));
    for (vtkIdType i = 0; i < pointCount; ++i) {
        double p[3];
        mesh->GetPoint(i, p);
        boundaryData.originalPoints.emplace_back(p[0], p[1], p[2]);
    }

    boundaryData.referenceMesh = vtkSmartPointer<vtkPolyData>::New();
    boundaryData.referenceMesh->DeepCopy(mesh);
}

vtkSmartPointer<vtkPolyData> SDFConverter::cleanBoundariesWithStoredData(
    vtkSmartPointer<vtkPolyData> mesh
) const {
    if (!mesh || mesh->GetNumberOfPoints() == 0 ||
        boundaryData.originalPoints.empty() ||
        !boundaryData.referenceMesh ||
        boundaryData.referenceMesh->GetNumberOfPolys() == 0) {
        return mesh;
    }

    auto locator = vtkSmartPointer<vtkCellLocator>::New();
    locator->SetDataSet(boundaryData.referenceMesh);
    locator->BuildLocator();

    const double threshold = boundaryData.keepDistance > 0.0
        ? boundaryData.keepDistance
        : 2.0 * params.minVoxelSize;
    const double thresholdSq = threshold * threshold;

    auto cleanedMesh = vtkSmartPointer<vtkPolyData>::New();
    auto newPoints = vtkSmartPointer<vtkPoints>::New();
    auto newPolys = vtkSmartPointer<vtkCellArray>::New();

    vtkPoints* points = mesh->GetPoints();
    const vtkIdType pointCount = points->GetNumberOfPoints();
    std::vector<char> keepPoint(static_cast<size_t>(pointCount), 0);
    std::vector<vtkIdType> oldToNewId(static_cast<size_t>(pointCount), -1);

    vtkIdType newId = 0;
    for (vtkIdType i = 0; i < pointCount; ++i) {
        double p[3];
        points->GetPoint(i, p);

        double closest[3] = {0.0, 0.0, 0.0};
        vtkIdType cellId = 0;
        int subId = 0;
        double dist2 = 0.0;
        locator->FindClosestPoint(p, closest, cellId, subId, dist2);

        if (cellId >= 0 && dist2 <= thresholdSq) {
            keepPoint[static_cast<size_t>(i)] = 1;
            oldToNewId[static_cast<size_t>(i)] = newId++;
            newPoints->InsertNextPoint(p);
        }
    }

    vtkCellArray* polys = mesh->GetPolys();
    if (polys) {
        polys->InitTraversal();
        vtkIdType npts = 0;
        const vtkIdType* pts = nullptr;
        while (polys->GetNextCell(npts, pts)) {
            if (npts != 3) {
                continue;
            }
            bool keepCell = true;
            vtkIdType newPts[3];
            for (vtkIdType i = 0; i < 3; ++i) {
                if (!keepPoint[static_cast<size_t>(pts[i])]) {
                    keepCell = false;
                    break;
                }
                newPts[i] = oldToNewId[static_cast<size_t>(pts[i])];
            }
            if (keepCell) {
                newPolys->InsertNextCell(3, newPts);
            }
        }
    }

    if (newPoints->GetNumberOfPoints() == 0 || newPolys->GetNumberOfCells() == 0) {
        return mesh;
    }

    cleanedMesh->SetPoints(newPoints);
    cleanedMesh->SetPolys(newPolys);
    return cleanedMesh;
}

SDFConverter::SurfaceInfo SDFConverter::detectSurface(
    const PointCloudAdapter& cloud
) const {
    SurfaceInfo info;
    if (cloud.points.empty()) {
        return info;
    }

    info.bounds.min() = cloud.points.front().position;
    info.bounds.max() = cloud.points.front().position;
    for (const auto& point : cloud.points) {
        info.bounds.min() = info.bounds.min().cwiseMin(point.position);
        info.bounds.max() = info.bounds.max().cwiseMax(point.position);
    }
    return info;
}

std::shared_ptr<SDFConverter::OctreeNode> SDFConverter::buildAdaptiveOctree(
    const Eigen::Vector3d& center,
    double size,
    const PointCloudAdapter& cloud,
    const KDTreeType& kdtree,
    double minSize,
    int currentDepth
) {
    auto node = std::make_shared<OctreeNode>(center, size);

    if (currentDepth >= params.maxDepth || size <= minSize) {
        node->isLeaf = true;
        node->initialized = true;
        return node;
    }

    // A single 4-NN query provides both the nearest point (for far leaves)
    // and the "more than three points within one node width" test used to
    // decide whether a near-surface node should subdivide.
    const size_t neighborCount = std::min<size_t>(4, cloud.points.size());
    size_t neighborIndex[4] = {0, 0, 0, 0};
    double neighborDistSqr[4] = {0.0, 0.0, 0.0, 0.0};
    const double queryPt[3] = {center.x(), center.y(), center.z()};
    nanoflann::KNNResultSet<double> nearestResult(neighborCount);
    nearestResult.init(neighborIndex, neighborDistSqr);
    if (!kdtree.findNeighbors(nearestResult, queryPt)) {
        throw std::runtime_error("KD-tree nearest-neighbor search failed");
    }
    const size_t nearestIndex = neighborIndex[0];
    const double minDistToSurface = std::sqrt(neighborDistSqr[0]);

    if (minDistToSurface > size * params.surfaceBand * 2.0) {
        node->isLeaf = true;
        node->useNearestPoint = true;
        node->nearestPointIndex = nearestIndex;
        node->distance = minDistToSurface;
        node->initialized = true;
        return node;
    }

    bool shouldSubdivide = false;
    if (minDistToSurface < size * params.surfaceBand) {
        shouldSubdivide = neighborCount > 3 && neighborDistSqr[3] <= size * size;
    } else if (minDistToSurface < size * params.surfaceBand * 1.5) {
        const double subdivisionFactor = 1.0 -
            ((minDistToSurface - size * params.surfaceBand) /
             (size * params.surfaceBand * 0.5));
        shouldSubdivide = subdivisionFactor > params.adaptivityFactor;
    }

    if (!shouldSubdivide) {
        node->isLeaf = true;
        node->distance = minDistToSurface;
        // A leaf that stopped because the surface transition band ended is
        // still safely outside the surface when its center is more than 1.5
        // node widths away. Store its nearest point so its voxels take the
        // O(1) path instead of issuing an unnecessary 5-NN query each.
        if (minDistToSurface > size * 1.5) {
            node->useNearestPoint = true;
            node->nearestPointIndex = nearestIndex;
        }
        node->initialized = true;
        return node;
    }

    node->isLeaf = false;
    const double childSize = size * 0.5;
    const double offset = childSize * 0.5;
    const Eigen::Vector3d offsets[8] = {
        {-offset, -offset, -offset},
        { offset, -offset, -offset},
        {-offset,  offset, -offset},
        { offset,  offset, -offset},
        {-offset, -offset,  offset},
        { offset, -offset,  offset},
        {-offset,  offset,  offset},
        { offset,  offset,  offset}
    };

    // Parallelize only the root children. Recursing with nested parallel
    // regions creates hundreds of teams/barriers and spin overhead.
    const int threads = params.numThreads;
    std::array<std::exception_ptr, 8> errors{};
#pragma omp parallel for schedule(dynamic) num_threads(threads) if(currentDepth == 0 && threads > 1)
    for (int i = 0; i < 8; ++i) {
        try {
            node->children[static_cast<size_t>(i)] = buildAdaptiveOctree(
                center + offsets[i],
                childSize,
                cloud,
                kdtree,
                minSize,
                currentDepth + 1
            );
        } catch (...) {
            errors[static_cast<size_t>(i)] = std::current_exception();
        }
    }
    for (const auto& error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }

    node->initialized = true;
    return node;
}

void SDFConverter::octreeToImageData(
    std::shared_ptr<OctreeNode> root,
    vtkSmartPointer<vtkImageData> sdfImage,
    const PointCloudAdapter& cloud,
    const KDTreeType& kdtree
) {
    if (!root || !sdfImage) {
        throw std::invalid_argument("Invalid input to octreeToImageData");
    }

    int dims[3];
    sdfImage->GetDimensions(dims);
    auto sdfValues = vtkDoubleArray::SafeDownCast(
        sdfImage->GetPointData()->GetScalars());
    if (!sdfValues) {
        throw std::runtime_error("Failed to get scalar array from image data");
    }
    if (!sdfValues->GetPointer(0)) {
        throw std::runtime_error("Failed to access scalar storage");
    }

    double origin[3];
    double spacing[3];
    sdfImage->GetOrigin(origin);
    sdfImage->GetSpacing(spacing);

    double* output = sdfValues->GetPointer(0);
    const int threads = params.numThreads;
    const OctreeNode* rootPtr = root.get();

    auto findLeaf = [rootPtr](const OctreeNode* node, const Eigen::Vector3d& p) {
        const OctreeNode* current = node ? node : rootPtr;
        while (current && !current->isLeaf) {
            int index = 0;
            if (p.x() >= current->center.x()) index |= 1;
            if (p.y() >= current->center.y()) index |= 2;
            if (p.z() >= current->center.z()) index |= 4;
            const auto& child = current->children[static_cast<size_t>(index)];
            if (!child) {
                break;
            }
            current = child.get();
        }
        return current;
    };

    std::exception_ptr error;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int k = 0; k < dims[2]; ++k) {
        try {
            const double z = origin[2] + static_cast<double>(k) * spacing[2];
            const size_t sliceBase =
                static_cast<size_t>(k) * static_cast<size_t>(dims[1]) * static_cast<size_t>(dims[0]);
            for (int j = 0; j < dims[1]; ++j) {
                const double y = origin[1] + static_cast<double>(j) * spacing[1];
                const size_t rowBase = sliceBase + static_cast<size_t>(j) * static_cast<size_t>(dims[0]);
                for (int i = 0; i < dims[0]; ++i) {
                    const double x = origin[0] + static_cast<double>(i) * spacing[0];
                    const Eigen::Vector3d point(x, y, z);
                    const OctreeNode* leaf = findLeaf(rootPtr, point);

                    double value = 0.0;
                    if (leaf && leaf->useNearestPoint &&
                        leaf->nearestPointIndex < cloud.points.size()) {
                        const auto& nearest = cloud.points[leaf->nearestPointIndex];
                        const Eigen::Vector3d diff = point - nearest.position;
                        const double distance = diff.norm();
                        const double sign =
                            (distance > 0.0 && diff.dot(nearest.normal) < 0.0) ? -1.0 : 1.0;
                        value = sign * distance - params.surfaceOffset;
                    } else {
                        value = computeSignedDistance(point, cloud, kdtree);
                    }
                    output[rowBase + static_cast<size_t>(i)] = value;
                }
            }
        } catch (...) {
#pragma omp critical(sdf_value_error)
            {
                if (!error) {
                    error = std::current_exception();
                }
            }
        }
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

vtkSmartPointer<vtkImageData> SDFConverter::polyDataToSDF(
    vtkSmartPointer<vtkPolyData> polyData
) {
    if (!polyData) {
        throw std::invalid_argument("Invalid input mesh");
    }
    if (!polyData->GetPoints() || polyData->GetNumberOfPoints() == 0) {
        throw std::invalid_argument("Mesh has no points");
    }

    auto working = vtkSmartPointer<vtkPolyData>::New();
    working->DeepCopy(polyData);
    preprocessMesh(working);

    boundaryData = BoundaryData{};
    if (params.isSurfaceMesh) {
        extractBoundaryData(working);
    }

    PointCloudAdapter cloud;
    vtkPoints* points = working->GetPoints();
    vtkDataArray* normals = working->GetPointData()->GetNormals();
    if (!normals) {
        throw std::runtime_error("Mesh normals are unavailable");
    }
    cloud.reserve(static_cast<size_t>(points->GetNumberOfPoints()));

    for (vtkIdType i = 0; i < points->GetNumberOfPoints(); ++i) {
        double p[3];
        double n[3];
        points->GetPoint(i, p);
        normals->GetTuple(i, n);
        if (!finitePoint(p)) {
            throw std::runtime_error("Mesh contains non-finite coordinates");
        }
        if (!validNormal(n)) {
            throw std::runtime_error("Mesh contains an invalid normal");
        }
        const double length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        cloud.addPoint(
            Eigen::Vector3d(p[0], p[1], p[2]),
            Eigen::Vector3d(n[0] / length, n[1] / length, n[2] / length)
        );
    }

    KDTreeType kdtree(3, cloud);
    kdtree.buildIndex();

    SurfaceInfo surfaceInfo = detectSurface(cloud);
    double bounds[6] = {
        surfaceInfo.bounds.min().x(), surfaceInfo.bounds.max().x(),
        surfaceInfo.bounds.min().y(), surfaceInfo.bounds.max().y(),
        surfaceInfo.bounds.min().z(), surfaceInfo.bounds.max().z()
    };

    int dimensions[3];
    double origin[3];
    const double spacing = computeOptimalGridSize(bounds, dimensions, origin);

    if (params.isSurfaceMesh) {
        boundaryData.keepDistance =
            std::fabs(params.isoValue + params.surfaceOffset) + 2.0 * spacing;
    }

    if (params.useCache) {
        const uint64_t signature = cloudSignature(cloud);
        if (signature != cacheMeshSignature) {
            cache.clear();
            cacheMeshSignature = signature;
        }
    }

    auto sdfImage = createAdaptiveGrid(origin, spacing, dimensions);

    Eigen::Vector3d imageMin(origin[0], origin[1], origin[2]);
    Eigen::Vector3d imageMax(
        origin[0] + static_cast<double>(dimensions[0] - 1) * spacing,
        origin[1] + static_cast<double>(dimensions[1] - 1) * spacing,
        origin[2] + static_cast<double>(dimensions[2] - 1) * spacing
    );
    const Eigen::Vector3d center = 0.5 * (imageMin + imageMax);
    const double size = (imageMax - imageMin).maxCoeff();

    auto root = buildAdaptiveOctree(center, size, cloud, kdtree, spacing, 0);
    octreeToImageData(root, sdfImage, cloud, kdtree);

    return sdfImage;
}

vtkSmartPointer<vtkPolyData> SDFConverter::sdfToPolyData(
    vtkSmartPointer<vtkImageData> sdfImage
) {
    if (!sdfImage) {
        throw std::invalid_argument("Invalid input SDF image");
    }
    if (!sdfImage->GetPointData() || !sdfImage->GetPointData()->GetScalars()) {
        throw std::invalid_argument("SDF image has no scalar data");
    }
    int dims[3];
    sdfImage->GetDimensions(dims);
    if (dims[0] < 2 || dims[1] < 2 || dims[2] < 2) {
        throw std::invalid_argument("SDF image dimensions must be at least 2 in every axis");
    }

    vtkSmartPointer<vtkImageData> working = sdfImage;
    if (params.upsampleFactor > 1) {
        working = upsampleSDF(sdfImage);
    }

    auto extractor = vtkSmartPointer<vtkFlyingEdges3D>::New();
    extractor->SetInputData(working);
    extractor->SetNumberOfContours(1);
    extractor->SetValue(0, params.isoValue);
    extractor->ComputeNormalsOn();
    extractor->ComputeGradientsOn();
    extractor->Update();

    if (!extractor->GetOutput() || extractor->GetOutput()->GetNumberOfPoints() == 0) {
        throw std::runtime_error("No isosurface found at the requested isoValue");
    }

    auto smoothed = refineMesh(extractor->GetOutput());

    auto connectFilter = vtkSmartPointer<vtkPolyDataConnectivityFilter>::New();
    connectFilter->SetInputData(smoothed);
    connectFilter->SetExtractionModeToLargestRegion();
    connectFilter->Update();
    if (!connectFilter->GetOutput() || connectFilter->GetOutput()->GetNumberOfPoints() == 0) {
        throw std::runtime_error("Isosurface extraction produced an empty mesh");
    }

    auto mesh = vtkSmartPointer<vtkPolyData>::New();
    mesh->DeepCopy(connectFilter->GetOutput());

    if (params.isSurfaceMesh) {
        mesh = cleanBoundariesWithStoredData(mesh);
        auto finalConnectivity =
            vtkSmartPointer<vtkPolyDataConnectivityFilter>::New();
        finalConnectivity->SetInputData(mesh);
        finalConnectivity->SetExtractionModeToLargestRegion();
        finalConnectivity->Update();
        if (finalConnectivity->GetOutput() &&
            finalConnectivity->GetOutput()->GetNumberOfPoints() > 0) {
            auto connected = vtkSmartPointer<vtkPolyData>::New();
            connected->DeepCopy(finalConnectivity->GetOutput());
            mesh = connected;
        }
    }

    auto normalGenerator = vtkSmartPointer<vtkPolyDataNormals>::New();
    normalGenerator->SetInputData(mesh);
    normalGenerator->SetFeatureAngle(params.featureAngle);
    normalGenerator->SplittingOff();
    normalGenerator->ConsistencyOn();
    normalGenerator->AutoOrientNormalsOff();
    normalGenerator->FlipNormalsOff();
    normalGenerator->ComputePointNormalsOn();
    normalGenerator->ComputeCellNormalsOn();
    normalGenerator->NonManifoldTraversalOff();
    normalGenerator->Update();

    auto output = vtkSmartPointer<vtkPolyData>::New();
    output->DeepCopy(normalGenerator->GetOutput());
    return output;
}

} // namespace sdf
