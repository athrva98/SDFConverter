// Standard Library
#include <iostream>
#include <queue>

// Third Party Libraries
#include "SDFConverter.h"
#include <Eigen/Dense>
#include <openvdb/openvdb.h>

// VTK Core
#include <vtkSmartPointer.h>
#include <vtkActor.h>
#include <vtkRenderer.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>

// VTK Data Structures
#include <vtkImageData.h>
#include <vtkPointData.h>
#include <vtkDoubleArray.h>

// VTK Filters and Algorithms
#include <vtkConeSource.h>
#include <vtkFeatureEdges.h>
#include <vtkFlyingEdges3D.h>
#include <vtkMarchingCubes.h>
#include <vtkCleanPolyData.h>
#include <vtkTriangleFilter.h>
#include <vtkPolyDataNormals.h>
#include <vtkPolyDataMapper.h>
#include <vtkPolyDataConnectivityFilter.h>
#include <vtkImageGradient.h>

// VTK IO
#include <vtkSTLReader.h>
#include <vtkSTLWriter.h>
#include <vtkPNGWriter.h>
#include <vtkWindowToImageFilter.h>

// VTK Visualization
#include <vtkImageSliceMapper.h>
#include <vtkImageSlice.h>
#include <vtkLookupTable.h>
#include <vtkImageProperty.h>

namespace sdf {

// Define the thread locals
thread_local std::vector<size_t> SDFConverter::tls_ret_index;
thread_local std::vector<double> SDFConverter::tls_out_dist_sqr;

///
/// Function to upsample a given vtkSmartPointer<vtkImageData>
/// The upsampling factor is specified via the parameters struct
///
vtkSmartPointer<vtkImageData> SDFConverter::upsampleSDF(
    vtkSmartPointer<vtkImageData> inputSDF
) {
    auto resampler = vtkSmartPointer<vtkImageResample>::New();
    resampler->SetInputData(inputSDF);

    // Get current dimensions
    int dims[3];
    inputSDF->GetDimensions(dims);

    // Set new dimensions
    resampler->SetAxisMagnificationFactor(0, params.upsampleFactor);
    resampler->SetAxisMagnificationFactor(1, params.upsampleFactor);
    resampler->SetAxisMagnificationFactor(2, params.upsampleFactor);

    // Use cubic interpolation for better quality
    resampler->SetInterpolationModeToCubic();
    resampler->Update();

    return resampler->GetOutput();
}


///
/// Method for final "refinement" of the produced polydata
/// This is not refinement in the sense of traditional mesh refinement
/// but simply means cleaning up the mesh.
///
/// Applies smoothing and re-computes polydata normals
///
vtkSmartPointer<vtkPolyData> SDFConverter::refineMesh(
    vtkSmartPointer<vtkPolyData> inputMesh
) {
    // First apply Windowed Sinc smoothing
    // This does a better job of preserving sharp features while smoothing
    // Think of it as a "smart" smoothing that respects the mesh structure
    auto sincSmooth = vtkSmartPointer<vtkWindowedSincPolyDataFilter>::New();
    sincSmooth->SetInputData(inputMesh);
    sincSmooth->SetNumberOfIterations(params.smoothingIterations);
    sincSmooth->SetFeatureAngle(params.featureAngle);
    sincSmooth->SetPassBand(params.passBand);
    sincSmooth->SetBoundarySmoothing(false);  // Don't smooth boundaries to preserve shape
    sincSmooth->Update();

    // Follow up with Laplacian smoothing
    // This gives a gentler, final smoothing pass to even things out
    // Lower relaxation factor means more conservative smoothing
    auto smoothFilter = vtkSmartPointer<vtkSmoothPolyDataFilter>::New();
    smoothFilter->SetInputConnection(sincSmooth->GetOutputPort());
    smoothFilter->SetNumberOfIterations(params.smoothingIterations);
    smoothFilter->SetRelaxationFactor(0.1);  // Conservative smoothing
    smoothFilter->SetFeatureAngle(params.featureAngle);
    smoothFilter->SetConvergence(0.0001);  // Tight convergence for better quality
    smoothFilter->Update();

    // After smoothing, we need to recompute normals
    // Smoothing changes the geometry, so normals must be updated
    auto normalGenerator = vtkSmartPointer<vtkPolyDataNormals>::New();
    normalGenerator->SetInputConnection(smoothFilter->GetOutputPort());
    normalGenerator->SetFeatureAngle(params.featureAngle);
    normalGenerator->SetSplitting(false);  // Don't create new vertices
    normalGenerator->SetConsistency(true);  // Make normals point consistently
    normalGenerator->SetAutoOrientNormals(false);  // Don't guess orientation
    normalGenerator->SetComputePointNormals(true);
    normalGenerator->SetComputeCellNormals(true);
    normalGenerator->SetFlipNormals(false);
    normalGenerator->SetNonManifoldTraversal(false);  // Stay on manifold surface
    normalGenerator->Update();

    return normalGenerator->GetOutput();
}


///
/// tryGet method for the distance cache, currently synchronized via an expensive
/// mutex.
///
bool DistanceCache::tryGet(const CacheKey& key, double& value) {
    std::lock_guard<std::mutex> lock(cacheMutex);
    auto it = cache.find(key);
    if (it != cache.end()) {
        value = it->second;
        return true;
    }
    return false;
}


///
/// insert method for the distance cache, currently synchronized via an expensive
/// mutex.
///
void DistanceCache::insert(const CacheKey& key, double value) {
    std::lock_guard<std::mutex> lock(cacheMutex);
    if (cache.size() >= MAX_CACHE_SIZE) {
        cache.clear();
    }
    cache[key] = value;
}


///
/// Method clears the distance cache
///
void DistanceCache::clear() {
    std::lock_guard<std::mutex> lock(cacheMutex);
    cache.clear();
}


///
/// Constructor and entry point of the SDF converter. Some parameter checking and instantiates
/// the parameters struct member of the class.
///
SDFConverter::SDFConverter(const Parameters& parameters) {
    if (parameters.minVoxelSize <= 0 || parameters.maxVoxelSize <= 0) {
        throw std::invalid_argument("Voxel sizes must be positive");
    }
    if (parameters.numThreads <= 0) {
        throw std::invalid_argument("Thread count must be positive");
    }
    if (parameters.adaptivityFactor <= 0 || parameters.adaptivityFactor > 1) {
        throw std::invalid_argument("Adaptivity factor must be between 0 and 1");
    }
    params = parameters;
    omp_set_num_threads(params.numThreads);
}

///
/// Method for preprocessing the polydata to prep it for SDF conversion
///
void SDFConverter::preprocessMesh(vtkSmartPointer<vtkPolyData> polydata) {
    // Basic validation - make sure we have a mesh to work with
    if (!polydata) {
        throw std::runtime_error("Null polydata input");
    }

    // Check that the mesh actually has points in it
    if (!polydata->GetPoints() || polydata->GetNumberOfPoints() == 0) {
        throw std::runtime_error("No points in mesh");
    }

    // First step: Clean the mesh
    // This removes duplicate points, degenerate cells, etc.
    auto cleaner = vtkSmartPointer<vtkCleanPolyData>::New();
    cleaner->SetInputData(polydata);
    cleaner->Update();

    // Make sure cleaning didn't destroy our mesh
    if (!cleaner->GetOutput() || cleaner->GetOutput()->GetNumberOfPoints() == 0) {
        throw std::runtime_error("Cleaning resulted in empty mesh");
    }
    polydata->DeepCopy(cleaner->GetOutput());

    // Convert all polygons to triangles
    // This is important for normal generation and later processing
    auto triangulator = vtkSmartPointer<vtkTriangleFilter>::New();
    triangulator->SetInputData(polydata);
    triangulator->Update();

    // Verify triangulation succeeded
    if (!triangulator->GetOutput() || triangulator->GetOutput()->GetNumberOfPoints() == 0) {
        throw std::runtime_error("Triangulation failed");
    }
    polydata->DeepCopy(triangulator->GetOutput());

    // Only generate normals if they don't exist or are invalid
    // Normals are crucial for signed distance computation
    if (!polydata->GetPointData() || !polydata->GetPointData()->GetNormals()) {
        auto normalGenerator = vtkSmartPointer<vtkPolyDataNormals>::New();
        normalGenerator->SetInputData(polydata);
        normalGenerator->ComputePointNormalsOn();  // We need per-point normals
        normalGenerator->ComputeCellNormalsOff();  // Don't need per-face normals
        normalGenerator->SplittingOff();  // Don't create new vertices at sharp edges
        normalGenerator->ConsistencyOn();  // Make normals point in consistent directions
        normalGenerator->AutoOrientNormalsOff();  // Don't try to guess inside/outside
        normalGenerator->Update();

        if (!normalGenerator->GetOutput()) {
            throw std::runtime_error("Normal generation failed");
        }
        polydata->DeepCopy(normalGenerator->GetOutput());
    }
}


///
/// Simple method that computes a grid size for vtkSmartPointer<vtkImage> storing the SDF
/// the vtkImageData can be HUGE, but it's required because the flying edges algorithm downstream
/// resuires this data format
///
void SDFConverter::computeOptimalGridSize(const double bounds[6], int dimensions[3]) {
    // Calculate the diagonal length of our bounding box
    // This helps us establish a baseline for resolution
    double diagonal = std::sqrt(
        std::pow(bounds[1] - bounds[0], 2) +
        std::pow(bounds[3] - bounds[2], 2) +
        std::pow(bounds[5] - bounds[4], 2)
    );

    // Cap the maximum resolution to prevent memory issues
    // Even high-end systems can struggle with massive grids
    constexpr int MAX_RES = 512;

    // Compute base resolution from diagonal and desired voxel size
    // But don't exceed our maximum resolution limit
    double baseResolution = std::min(diagonal / params.minVoxelSize, static_cast<double>(MAX_RES));

    // Calculate the size of each dimension of our bounding box
    double sizes[3] = {
        bounds[1] - bounds[0],  // X size
        bounds[3] - bounds[2],  // Y size
        bounds[5] - bounds[4]   // Z size
    };

    // Compute resolution for each dimension
    // Scale based on relative size compared to diagonal
    for (int i = 0; i < 3; ++i) {
        dimensions[i] = static_cast<int>(
            std::ceil(baseResolution * sizes[i] / diagonal)
            );

        // Ensure dimensions are at least 2 (needed for proper gradients)
        // and don't exceed our maximum resolution
        dimensions[i] = std::max(2, std::min(dimensions[i], MAX_RES));
    }
}


///
/// Method computes signed distances using nanoflann given
/// the point in question and a point cloud (stored as a custom PointCloudAdapter)
///
/// This is somewhat "hacky" but works well, although can be optimized
///
double SDFConverter::computeSignedDistance(
    const Eigen::Vector3d& point,
    const PointCloudAdapter& cloud,
    const KDTreeType& kdtree
) {
    // We'll use 5 nearest neighbors to compute a robust signed distance
    // Using multiple points helps reduce noise and artifacts
    const size_t k = 5;
    std::vector<size_t> ret_index(k);
    std::vector<double> out_dist_sqr(k);
    nanoflann::KNNResultSet<double> resultSet(k);
    resultSet.init(&ret_index[0], &out_dist_sqr[0]);

    // Convert our query point to the format KD-tree expects
    double query_pt[3] = { point.x(), point.y(), point.z() };

    // Find k nearest neighbors in the point cloud
    // Return max distance if search fails
    if (!kdtree.findNeighbors(resultSet, query_pt)) {
        return std::numeric_limits<double>::max();
    }

    // Get information about the closest point
    const auto& closestPoint = cloud.points[ret_index[0]];
    Eigen::Vector3d diff = point - closestPoint.position;
    double distance = std::sqrt(out_dist_sqr[0]);

    // If we're exactly on a point (very rare), return small offset
    // This prevents divide-by-zero issues
    if (distance < 1e-10) {
        return params.surfaceOffset;
    }

    // Compute a weighted sign using all k nearest neighbors
    // This gives us a more stable and smooth field near the surface
    double signSum = 0.0;
    double weightSum = 0.0;

    for (size_t i = 0; i < k; i++) {
        const auto& neighbor = cloud.points[ret_index[i]];

        // Weight falls off exponentially with distance
        double weight = std::exp(-std::sqrt(out_dist_sqr[i]) / params.surfaceBand);

        // Determine if point is "inside" or "outside" relative to this neighbor
        double localSign = diff.dot(neighbor.normal) > 0 ? 1.0 : -1.0;

        signSum += weight * localSign;
        weightSum += weight;
    }

    // Average the weighted signs
    double sign = signSum / weightSum;

    // Apply distance-based falloff to smooth the field far from surface
    // This helps prevent artifacts and makes the SDF more well-behaved
    double distanceFalloff = std::exp(-distance / (params.surfaceBand * 0.5));

    // Combine everything and add surface offset
    return distance * sign * distanceFalloff + params.surfaceOffset;
}


///
/// Method converts a vtkPolyData (from reading a .stl) to a vtkImageData (SDF)
///
vtkSmartPointer<vtkImageData> SDFConverter::polyDataToSDF(
    vtkSmartPointer<vtkPolyData> polyData
) {
    // Basic input validation
    if (!polyData) {
        throw std::invalid_argument("Invalid input mesh");
    }
    if (polyData->GetNumberOfPoints() == 0) {
        throw std::invalid_argument("Mesh has no points");
    }

    // Clean and prepare the mesh for processing
    preprocessMesh(polyData);

    // For surface meshes, store the original boundary points
    // We'll need these later for cleanup
    if (params.isSurfaceMesh) {
        extractBoundaryData(polyData);
    }

    // Convert the mesh to our point cloud format
    // This makes it easier to work with points/normals together
    PointCloudAdapter cloud;
    vtkPoints* points = polyData->GetPoints();
    vtkDataArray* normals = polyData->GetPointData()->GetNormals();
    cloud.points.reserve(points->GetNumberOfPoints());

    for (vtkIdType i = 0; i < points->GetNumberOfPoints(); ++i) {
        double p[3], n[3];
        points->GetPoint(i, p);
        normals->GetTuple(i, n);
        cloud.addPoint(
            Eigen::Vector3d(p[0], p[1], p[2]),
            Eigen::Vector3d(n[0], n[1], n[2])
        );
    }

    // Build KD-tree for fast nearest neighbor searches
    // This is crucial for performance in SDF computation
    KDTreeType kdtree(3, cloud);
    kdtree.buildIndex();

    // Analyze the surface and compute its bounds
    SurfaceInfo surfaceInfo = detectSurface(cloud);

    // Convert the bounds to VTK format
    double bounds[6] = {
        surfaceInfo.bounds.min().x(), surfaceInfo.bounds.max().x(),
        surfaceInfo.bounds.min().y(), surfaceInfo.bounds.max().y(),
        surfaceInfo.bounds.min().z(), surfaceInfo.bounds.max().z()
    };

    // Calculate the grid dimensions based on the bounds
    int dimensions[3];
    computeOptimalGridSize(bounds, dimensions);

    // Set up the root of our octree
    // Center it in the bounding box
    Eigen::Vector3d center(
        (bounds[1] + bounds[0]) * 0.5,
        (bounds[3] + bounds[2]) * 0.5,
        (bounds[5] + bounds[4]) * 0.5
    );

    // Make the root node big enough to contain everything
    double size = std::max({
        bounds[1] - bounds[0],
        bounds[3] - bounds[2],
        bounds[5] - bounds[4]
        });

    // Build the adaptive octree structure
    // This gives us efficient space subdivision for SDF computation
    auto root = buildAdaptiveOctree(
        center,
        size,
        cloud,
        kdtree,
        surfaceInfo,
        params.minVoxelSize,
        0
    );

    // Create the grid for storing our SDF values
    auto sdfImage = createAdaptiveGrid(bounds, dimensions);

    // Fill the grid with distance values from our octree
    octreeToImageData(root, sdfImage, bounds);

    return sdfImage;
}


///
/// Method converts a vtkImageData (SDF) to a vtkPolyData using MarchingCubes
/// FlyingEdges can also be used here
///
vtkSmartPointer<vtkPolyData> SDFConverter::sdfToPolyData(
    vtkSmartPointer<vtkImageData> sdfImage
) {
    // Start with either the original SDF or an upsampled version
    // Upsampling can help capture more detail in the final mesh
    vtkSmartPointer<vtkImageData> upsampledSDF = sdfImage;
    if (params.upsampleFactor > 1) {
        upsampledSDF = upsampleSDF(sdfImage);
    }

    // Compute gradients of the SDF
    // This helps with generating better normals for the final mesh
    auto gradients = vtkSmartPointer<vtkImageGradient>::New();
    gradients->SetInputData(upsampledSDF);
    gradients->Update();

    // Use Marching Cubes to extract the isosurface
    // This creates the actual mesh from our SDF
    auto flyingEdges = vtkSmartPointer<vtkMarchingCubes>::New();
    flyingEdges->SetInputData(upsampledSDF);
    flyingEdges->SetValue(0, params.isoValue);  // Extract the zero-level set
    flyingEdges->ComputeNormalsOn();  // Generate surface normals
    flyingEdges->ComputeGradientsOn();  // Use SDF gradients for better normal estimation
    flyingEdges->Update();

    // Apply smoothing to reduce stair-stepping artifacts
    // Windowed Sinc smoothing preserves features better than Laplacian
    auto smoothFilter = vtkSmartPointer<vtkWindowedSincPolyDataFilter>::New();
    smoothFilter->SetInputConnection(flyingEdges->GetOutputPort());
    smoothFilter->SetNumberOfIterations(15);  // More iterations = smoother result
    smoothFilter->SetFeatureAngle(120);  // Angle threshold for preserving sharp features
    smoothFilter->SetPassBand(0.001);  // Controls smoothing strength
    smoothFilter->SetBoundarySmoothing(true);  // Smooth mesh boundaries too
    smoothFilter->Update();

    // Remove small disconnected pieces
    // Only keep the largest connected component
    auto connectFilter = vtkSmartPointer<vtkPolyDataConnectivityFilter>::New();
    connectFilter->SetInputConnection(smoothFilter->GetOutputPort());
    connectFilter->SetExtractionModeToLargestRegion();
    connectFilter->Update();

    // Create our final mesh
    vtkSmartPointer<vtkPolyData> mesh = vtkSmartPointer<vtkPolyData>::New();
    mesh->DeepCopy(connectFilter->GetOutput());

    // If we're processing a surface mesh (not a volumetric one)
    // Clean up the boundaries using our stored original surface data
    if (params.isSurfaceMesh) {
        mesh = cleanBoundariesWithStoredData(mesh);
    }

    return mesh;
}


///
/// Creates a potentially massive vtkImageData to store the SDF distance values
///
vtkSmartPointer<vtkImageData> SDFConverter::createAdaptiveGrid(
    const double bounds[6],
    const int dimensions[3]
) {
    // Create a new VTK image data object to store our SDF grid
    auto imageData = vtkSmartPointer<vtkImageData>::New();

    // Set the dimensions (number of points in each direction)
    imageData->SetDimensions(dimensions);

    // Set the origin (minimum x,y,z coordinates)
    // bounds array format is [xmin,xmax, ymin,ymax, zmin,zmax]
    imageData->SetOrigin(bounds[0], bounds[2], bounds[4]);

    // Calculate and set the spacing between points
    // We subtract 1 from dimensions because spacing is between points
    // e.g. 10 points = 9 spaces between them
    imageData->SetSpacing(
        (bounds[1] - bounds[0]) / (dimensions[0] - 1),
        (bounds[3] - bounds[2]) / (dimensions[1] - 1),
        (bounds[5] - bounds[4]) / (dimensions[2] - 1)
    );

    // Create an array to store the SDF values at each point
    auto sdfValues = vtkSmartPointer<vtkDoubleArray>::New();
    sdfValues->SetNumberOfComponents(1);  // Scalar field = 1 component
    sdfValues->SetNumberOfTuples(
        dimensions[0] * dimensions[1] * dimensions[2]  // Total number of points
    );
    sdfValues->SetName("SDF");  // Name the array for identification

    // Attach the SDF values to the image data
    imageData->GetPointData()->SetScalars(sdfValues);

    return imageData;
}


///
/// Stores the points of the original cloud so that finally, we can prune the SDF
/// to generate a better representation. This is mostly required for a surface mesh
/// because the MarchingCubes / FlyingEdges can create a lot of artifacts which were
/// not present in the original mesh. Also a lazy and hacky way of doing things.
///
void SDFConverter::extractBoundaryData(vtkSmartPointer<vtkPolyData> mesh) {
    // Get the points from the input mesh
    auto points = mesh->GetPoints();

    // Pre-allocate space in our storage vector to avoid reallocations
    boundaryData.originalPoints.reserve(points->GetNumberOfPoints());

    // Loop through all points in the mesh and store their coordinates
    // We convert from VTK's double[3] format to Eigen::Vector3d for easier use later
    for (vtkIdType i = 0; i < points->GetNumberOfPoints(); i++) {
        double p[3];
        points->GetPoint(i, p);
        boundaryData.originalPoints.emplace_back(p[0], p[1], p[2]);
    }
    return;
}


///
/// Method uses the stored surface information from the original mesh to prune the generated isosurface
///
vtkSmartPointer<vtkPolyData> SDFConverter::cleanBoundariesWithStoredData(
    vtkSmartPointer<vtkPolyData> mesh
) {
    // If we don't have any stored boundary data, just return the original mesh
    if (boundaryData.originalPoints.empty()) {
        return mesh;
    }

    // Set up VTK data structures for the cleaned mesh
    // We'll rebuild the mesh with only the points/faces we want to keep
    auto cleanedMesh = vtkSmartPointer<vtkPolyData>::New();
    auto newPoints = vtkSmartPointer<vtkPoints>::New();
    auto newPolys = vtkSmartPointer<vtkCellArray>::New();

    // Convert our stored boundary points into a point cloud format
    // We don't actually need normals here, so just use zero vectors
    PointCloudAdapter originalCloud;
    originalCloud.points.reserve(boundaryData.originalPoints.size());
    for (const auto& p : boundaryData.originalPoints) {
        originalCloud.points.emplace_back(p, Eigen::Vector3d(0, 0, 0));
    }

    // Build a KD-tree from the original boundary points
    // This lets us efficiently find the closest original point to any new point
    KDTreeType kdtree(3, originalCloud);
    kdtree.buildIndex();

    auto points = mesh->GetPoints();

    // These vectors help us track which points to keep and map old IDs to new ones
    std::vector<bool> keepPoint(points->GetNumberOfPoints(), false);
    std::vector<vtkIdType> oldToNewId(points->GetNumberOfPoints(), -1);

    // Points within this distance of original boundary points will be kept
    constexpr double SURFACE_DEFINITION_THRESHOLD = 0.5;
    const double threshold = SURFACE_DEFINITION_THRESHOLD;

    // Process each point in the mesh
    // Keep only points that are close enough to the original boundary
    vtkIdType newId = 0;
    for (vtkIdType i = 0; i < points->GetNumberOfPoints(); i++) {
        double p[3];
        points->GetPoint(i, p);

        // Find the nearest original boundary point using KD-tree
        const size_t num_results = 1;
        std::vector<size_t> ret_index(num_results);
        std::vector<double> out_dist_sqr(num_results);
        nanoflann::KNNResultSet<double> resultSet(num_results);
        resultSet.init(&ret_index[0], &out_dist_sqr[0]);

        double query_pt[3] = { p[0], p[1], p[2] };
        kdtree.findNeighbors(resultSet, query_pt);

        // If point is close enough to original boundary, keep it
        if (std::sqrt(out_dist_sqr[0]) < threshold) {
            keepPoint[i] = true;
            oldToNewId[i] = newId++;
            newPoints->InsertNextPoint(p);
        }
    }

    // Now process the triangles in the mesh
    // We only keep triangles where all vertices are kept
    vtkIdType npts;
    const vtkIdType* pts;
    auto polys = mesh->GetPolys();
    polys->InitTraversal();

    while (polys->GetNextCell(npts, pts)) {
        bool keepCell = true;
        // We assume all cells are triangles!
        vtkIdType newPts[3];

        // Check if all points in this triangle should be kept
        for (vtkIdType i = 0; i < npts; i++) {
            if (!keepPoint[pts[i]]) {
                keepCell = false;
                break;
            }
            newPts[i] = oldToNewId[pts[i]];
        }

        // If all points are kept, add the triangle to new mesh
        if (keepCell) {
            newPolys->InsertNextCell(npts, newPts);
        }
    }

    // Build and return the cleaned mesh
    cleanedMesh->SetPoints(newPoints);
    cleanedMesh->SetPolys(newPolys);
    return cleanedMesh;
}


///
/// Method saves off the points and surface from the original cloud
///
SDFConverter::SurfaceInfo SDFConverter::detectSurface(const PointCloudAdapter& cloud) {
    // Create a new SurfaceInfo struct to store information about the point cloud surface
    SurfaceInfo info;

    // Loop through all points in the cloud and extract position and normal information
    // Also track the bounding box that contains all points
    for (const auto& point : cloud.points) {
        info.bounds.extend(point.position);
    }

    // Add some padding around the bounding box
    // This ensures we have enough space around the surface for SDF computation
    // Using 2x the max voxel size gives us room for gradient computation at the edges
    double padding = params.maxVoxelSize * 2.0;
    info.bounds.min() -= Eigen::Vector3d::Constant(padding);
    info.bounds.max() += Eigen::Vector3d::Constant(padding);

    return info;
}


///
/// Creates an adaptive "Octree" for populating the important surface distances
///
std::shared_ptr<SDFConverter::OctreeNode> SDFConverter::buildAdaptiveOctree(
    const Eigen::Vector3d& center,
    double size,
    const PointCloudAdapter& cloud,
    const KDTreeType& kdtree,
    const SurfaceInfo& surfaceInfo,
    double minSize,
    int currentDepth
) {
    // Create a new node at the specified center and size
    auto node = std::make_shared<OctreeNode>(center, size);

    // Base case: Stop subdividing if we've hit max depth or minimum size
    // At this point, just compute the SDF value and return
    if (currentDepth >= params.maxDepth || size <= minSize) {
        node->isLeaf = true;
        node->distance = computeSignedDistance(center, cloud, kdtree);
        node->initialized = true;
        return node;
    }

    // Find the closest point to our node center using the KD-tree
    // This helps us decide whether to subdivide or not
    double query_pt[3] = { center.x(), center.y(), center.z() };
    const size_t num_results = 1;

    // Each thread needs its own storage for KNN search results
    // This prevents thread conflicts when doing parallel searches
    tls_ret_index.resize(num_results);
    tls_out_dist_sqr.resize(num_results);

    nanoflann::KNNResultSet<double> resultSet(num_results);
    resultSet.init(&tls_ret_index[0], &tls_out_dist_sqr[0]);

    kdtree.findNeighbors(resultSet, query_pt);

    double minDistToSurface = std::sqrt(tls_out_dist_sqr[0]);

    // If we're really far from the surface, no need to subdivide
    // Just make this a leaf node with approximate distance
    // This saves a lot of memory for regions far from the surface
    if (minDistToSurface > size * params.surfaceBand * 2.0) {
        node->isLeaf = true;
        node->distance = minDistToSurface;
        node->initialized = true;
        return node;
    }

    // Now we need to decide whether to subdivide this node
    // We use adaptive criteria based on distance to surface and point density
    bool shouldSubdivide = false;

    // Case 1: We're close to the surface
    // Check if we have enough points nearby to justify subdivision
    if (minDistToSurface < size * params.surfaceBand) {
        // Look for points within node's size radius
        double queryRadius = size;
        std::vector<nanoflann::ResultItem<size_t, double>> radiusResult;
        nanoflann::RadiusResultSet<double, size_t> radiusResultSet(queryRadius * queryRadius, radiusResult);
        kdtree.findNeighbors(radiusResultSet, query_pt);

        // Only subdivide if we have enough nearby points
        // This prevents over-refinement in sparse areas
        if (radiusResultSet.size() > 3) {
            shouldSubdivide = true;
        }
    }
    // Case 2: We're in the transition zone
    // Use smooth falloff for subdivision decision
    else if (minDistToSurface < size* params.surfaceBand * 1.5) {
        // Calculate how much we want to subdivide based on distance
        // Closer to surface = higher subdivision factor
        double subdivisionFactor = 1.0 - ((minDistToSurface - size * params.surfaceBand)
            / (size * params.surfaceBand * 0.5));
        shouldSubdivide = subdivisionFactor > params.adaptivityFactor;
    }

    if (shouldSubdivide) {
        node->isLeaf = false;
        double childSize = size * 0.5;
        const double offset = childSize * 0.5;

        // Define the offsets for all 8 children of the octree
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

        bool hasValidChildren = false;

        // Process children in parallel only if we're deep enough in the tree
        // Near the root, serial processing is more efficient due to overhead
#pragma omp parallel for if(currentDepth > 2) reduction(|:hasValidChildren)
        for (int i = 0; i < 8; ++i) {
            Eigen::Vector3d childCenter = center + offsets[i];

            // Add small random offsets to child centers to reduce grid artifacts
            // But don't do this near max depth to maintain accuracy
            if (currentDepth < params.maxDepth - 2) {
                double jitter = params.minVoxelSize * 0.05;
                childCenter += Eigen::Vector3d::Random() * jitter;
            }

            // Recursively build the child octree
            node->children[i] = buildAdaptiveOctree(
                childCenter,
                childSize,
                cloud,
                kdtree,
                surfaceInfo,
                minSize,
                currentDepth + 1
            );

            // Keep track of whether any children were successfully created
            if (node->children[i] && node->children[i]->initialized) {
                hasValidChildren = true;
            }
        }

        // If no children were valid, convert this back to a leaf node
        // This can happen in edge cases or with weird geometry
        if (!hasValidChildren) {
            for (auto& child : node->children) {
                child.reset();
            }
            node->isLeaf = true;
            node->distance = computeSignedDistance(center, cloud, kdtree);
        }
    }
    else {
        // No subdivision needed - make this a leaf node
        node->isLeaf = true;
        node->distance = computeSignedDistance(center, cloud, kdtree);
    }

    node->initialized = true;
    return node;
}


///
/// Converts the "Octree" to vtkImageData, quite expensive
///
void SDFConverter::octreeToImageData(
    std::shared_ptr<OctreeNode> root,
    vtkSmartPointer<vtkImageData> sdfImage,
    const double bounds[6]
) {
    // Basic input validation - we need both a valid root node and image data
    if (!root || !sdfImage) {
        throw std::invalid_argument("Invalid input to octreeToImageData");
    }

    // Grab the dimensions of our image data - we'll need these a lot
    int* dims = sdfImage->GetDimensions();
    auto sdfValues = vtkDoubleArray::SafeDownCast(sdfImage->GetPointData()->GetScalars());
    if (!sdfValues) {
        throw std::runtime_error("Failed to get scalar array from image data");
    }

    // Use a large initial distance - this helps us identify unprocessed voxels later
    // Any real distance values should be much smaller than this
    const double initDistance = 1000.0;
    const vtkIdType numPoints = dims[0] * dims[1] * dims[2];

    // Initialize all voxels with our sentinel value
    // Using OpenMP here since this is a simple parallel operation
#pragma omp parallel for
    for (vtkIdType i = 0; i < numPoints; ++i) {
        sdfValues->SetValue(i, initDistance);
    }

    double spacing[3];
    sdfImage->GetSpacing(spacing);

    // This struct helps us avoid constant memory allocations inside the threads
    // We pre-allocate with a decent chunk of memory to reduce reallocations
    // Each thread gets its own copy of this, preventing threading issues
    struct ThreadLocalData {
        std::vector<std::pair<vtkIdType, double>> updates;
        std::vector<double> weights;

        ThreadLocalData() {
            constexpr size_t initialCapacity = 1000000;
            updates.reserve(initialCapacity);
            weights.reserve(initialCapacity);
        }
    };

    // First pass: Process the octree and collect distance information
    // We use thread-local storage to avoid synchronization overhead
    // Each thread processes different nodes and stores results independently
#pragma omp parallel
    {
        ThreadLocalData localData;
        std::queue<std::shared_ptr<OctreeNode>> localQueue;

        // Only one thread should push the root node
#pragma omp single
        {
            localQueue.push(root);
        }

        // Process the octree level by level
        while (!localQueue.empty()) {
            auto node = localQueue.front();
            localQueue.pop();

            if (!node || !node->initialized) continue;

            // If not a leaf node, add children to queue and continue
            if (!node->isLeaf) {
                for (const auto& child : node->children) {
                    if (child) localQueue.push(child);
                }
                continue;
            }

            // Add 20% overlap between nodes to ensure smooth transitions
            // This helps prevent artifacts at node boundaries
            const double nodeSize = node->size * 1.2;
            const double halfSize = nodeSize * 0.5;

            // Calculate the box that this node influences
            double nodeMin[3] = {
                node->center[0] - halfSize,
                node->center[1] - halfSize,
                node->center[2] - halfSize
            };

            double nodeMax[3] = {
                node->center[0] + halfSize,
                node->center[1] + halfSize,
                node->center[2] + halfSize
            };

            // Convert world coordinates to image indices
            // Add a 1-voxel margin to ensure we catch all influenced voxels
            int ijkMin[3], ijkMax[3];
            for (int i = 0; i < 3; ++i) {
                ijkMin[i] = static_cast<int>(floor((nodeMin[i] - bounds[i * 2]) / spacing[i])) - 1;
                ijkMax[i] = static_cast<int>(ceil((nodeMax[i] - bounds[i * 2]) / spacing[i])) + 1;
                ijkMin[i] = std::max(0, std::min(dims[i] - 1, ijkMin[i]));
                ijkMax[i] = std::max(0, std::min(dims[i] - 1, ijkMax[i]));
            }

            // Loop through all voxels potentially influenced by this node
            // Calculate weights based on distance to node center
            for (int k = ijkMin[2]; k <= ijkMax[2]; ++k) {
                for (int j = ijkMin[1]; j <= ijkMax[1]; ++j) {
                    for (int i = ijkMin[0]; i <= ijkMax[0]; ++i) {
                        double worldPos[3];
                        vtkIdType idx = k * dims[0] * dims[1] + j * dims[0] + i;
                        sdfImage->GetPoint(idx, worldPos);

                        Eigen::Vector3d point(worldPos[0], worldPos[1], worldPos[2]);
                        Eigen::Vector3d diff = point - node->center;

                        // Linear falloff based on distance to node center
                        double distToNode = diff.norm();
                        double weight = std::max(0.0, 1.0 - distToNode / nodeSize);

                        if (weight > 0.0) {
                            localData.updates.emplace_back(idx, node->distance);
                            localData.weights.push_back(weight);
                        }
                    }
                }
            }
        }

        // Now merge all thread-local data into the global image
        // This needs to be synchronized since multiple threads might update the same voxel
#pragma omp critical
        {
            for (size_t i = 0; i < localData.updates.size(); ++i) {
                vtkIdType idx = localData.updates[i].first;
                double value = localData.updates[i].second;
                double weight = localData.weights[i];
                double currentValue = sdfValues->GetValue(idx);

                // If this is the first real value for this voxel, just set it
                // Otherwise, blend with existing value based on weight
                if (std::abs(currentValue) > initDistance * 0.9) {
                    sdfValues->SetValue(idx, value);
                }
                else {
                    double blendedValue = currentValue * (1.0 - weight) + value * weight;
                    sdfValues->SetValue(idx, blendedValue);
                }
            }
        }
    }

    // For the final pass, we need atomic operations to safely update values
    // Copy everything to an atomic array first
    std::unique_ptr<std::atomic<double>[]> atomicSdfValues(new std::atomic<double>[numPoints]);

    // Initialize our atomic array with current values
#pragma omp parallel for
    for (vtkIdType i = 0; i < numPoints; ++i) {
        atomicSdfValues[i].store(sdfValues->GetValue(i));
    }

    // Final pass: Fix any remaining uninitialized voxels
    // We look at neighboring voxels and take the value from the closest initialized one
    // This ensures we don't have any gaps in our SDF
#pragma omp parallel for schedule(dynamic)
    for (vtkIdType i = 0; i < numPoints; ++i) {
        if (std::abs(atomicSdfValues[i].load()) > initDistance * 0.9) {
            int z = i / (dims[0] * dims[1]);
            int y = (i % (dims[0] * dims[1])) / dims[0];
            int x = i % dims[0];

            double minDist = initDistance;
            double bestValue = initDistance;

            // Search in a small neighborhood for initialized values
            const int searchRadius = 2;
            for (int dz = -searchRadius; dz <= searchRadius; ++dz) {
                for (int dy = -searchRadius; dy <= searchRadius; ++dy) {
                    for (int dx = -searchRadius; dx <= searchRadius; ++dx) {
                        int nx = x + dx;
                        int ny = y + dy;
                        int nz = z + dz;

                        // Check bounds
                        if (nx >= 0 && nx < dims[0] &&
                            ny >= 0 && ny < dims[1] &&
                            nz >= 0 && nz < dims[2]) {

                            vtkIdType nIdx = nz * dims[0] * dims[1] + ny * dims[0] + nx;
                            double nValue = atomicSdfValues[nIdx].load();

                            // If we found an initialized neighbor, check if it's the closest so far
                            if (std::abs(nValue) < initDistance * 0.9) {
                                double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                                if (dist < minDist) {
                                    minDist = dist;
                                    bestValue = nValue;
                                }
                            }
                        }
                    }
                }
            }

            // If we found any initialized neighbors, use the closest one's value
            if (minDist < initDistance) {
                atomicSdfValues[i].store(bestValue);
            }
        }
    }

    // Finally, copy all our atomic values back to the original array
#pragma omp parallel for
    for (vtkIdType i = 0; i < numPoints; ++i) {
        sdfValues->SetValue(i, atomicSdfValues[i].load());
    }
}

}


void printUsage(const char* programName) {
    std::cerr << "Usage: " << programName << " <input_stl> <output_stl> [options]\n"
        << "Options:\n"
        << "  --upsample-factor <n>     : Upsample factor (default: 1)\n"
        << "  --min-voxel-size <n>      : Minimum voxel size (default: 0.051)\n"
        << "  --max-voxel-size <n>      : Maximum voxel size (default: 4.50)\n"
        << "  --adaptivity-factor <n>    : Adaptivity factor (default: 0.8)\n"
        << "  --num-threads <n>         : Number of threads (default: 10)\n"
        << "  --max-depth <n>           : Maximum octree depth (default: 18)\n"
        << "  --surface-band <n>        : Surface band width (default: 2.0)\n";
}


int main(int argc, char* argv[]) {
    if (argc < 3) {
        printUsage(argv[0]);
        return 1;
    }

    std::string inputPath = argv[1];
    std::string outputPath = argv[2];

    // Initialize default parameters
    sdf::SDFConverter::Parameters params;
    params.useCache = false;
    params.upsampleFactor = 1;
    params.minVoxelSize = 0.051;
    params.maxVoxelSize = 4.50;
    params.adaptivityFactor = 0.8;
    params.numThreads = 10;
    params.maxDepth = 18;
    params.surfaceBand = 2.0;
    params.isSurfaceMesh = true;

    // Parse optional command line arguments
    for (int i = 3; i < argc; i += 2) {
        std::string arg = argv[i];
        if (i + 1 >= argc) {
            std::cerr << "Error: Missing value for argument " << arg << std::endl;
            return 1;
        }

        if (arg == "--upsample-factor") {
            params.upsampleFactor = std::stoi(argv[i + 1]);
        }
        else if (arg == "--min-voxel-size") {
            params.minVoxelSize = std::stod(argv[i + 1]);
        }
        else if (arg == "--max-voxel-size") {
            params.maxVoxelSize = std::stod(argv[i + 1]);
        }
        else if (arg == "--adaptivity-factor") {
            params.adaptivityFactor = std::stod(argv[i + 1]);
        }
        else if (arg == "--num-threads") {
            params.numThreads = std::stoi(argv[i + 1]);
        }
        else if (arg == "--max-depth") {
            params.maxDepth = std::stoi(argv[i + 1]);
        }
        else if (arg == "--surface-band") {
            params.surfaceBand = std::stod(argv[i + 1]);
        }
        else {
            std::cerr << "Unknown option: " << arg << std::endl;
            printUsage(argv[0]);
            return 1;
        }
    }

    try {
        auto reader = vtkSmartPointer<vtkSTLReader>::New();
        reader->SetFileName(inputPath.c_str());
        reader->Update();

        sdf::SDFConverter converter(params);
        auto sdfImage = converter.polyDataToSDF(reader->GetOutput());
        auto outputMesh = converter.sdfToPolyData(sdfImage);

        auto writer = vtkSmartPointer<vtkSTLWriter>::New();
        writer->SetFileName(outputPath.c_str());
        writer->SetInputData(outputMesh);

        if (!writer->Write()) {
            throw std::runtime_error("Failed to write output");
        }

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
