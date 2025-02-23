#pragma once

#include <vector>
#include <memory>
#include <unordered_map>
#include <mutex>
#include <Eigen/Dense>
#include <vtkPolyData.h>
#include <vtkSmartPointer.h>
#include <vtkImageData.h>
#include "nanoflann.hpp"
#include <omp.h>

#include <vtkImageResample.h>
#include <vtkWindowedSincPolyDataFilter.h>
#include <vtkSmoothPolyDataFilter.h>
#include <vtkPolyDataNormals.h>

namespace sdf {

    // Cache system to store and reuse distance computations
    // This significantly speeds up repeated calculations
    class DistanceCache {
    public:
        // Prevent memory explosion
        static constexpr size_t MAX_CACHE_SIZE = 1000000;

        // Key for the cache - represents a 3D grid point
        struct CacheKey {
            int64_t x, y, z;  // Integer coordinates

            bool operator==(const CacheKey& other) const {
                return x == other.x && y == other.y && z == other.z;
            }
        };

        // Hash function for the cache key
        // Uses bit shifts to create a unique hash from 3D coordinates
        struct CacheKeyHash {
            size_t operator()(const CacheKey& key) const {
                return std::hash<int64_t>()(key.x) ^
                    (std::hash<int64_t>()(key.y) << 1) ^
                    (std::hash<int64_t>()(key.z) << 2);
            }
        };

    private:
        // Thread-safe cache storage
        std::unordered_map<CacheKey, double, CacheKeyHash> cache;
        std::mutex cacheMutex;

    public:
        bool tryGet(const CacheKey& key, double& value);
        void insert(const CacheKey& key, double value);
        void clear();
    };

    // Adapter class to make point clouds work with nanoflann KD-tree
    // Stores both position and normal for each point
    class PointCloudAdapter {
    public:
        struct Point {
            Eigen::Vector3d position;
            Eigen::Vector3d normal;

            Point(const Eigen::Vector3d& pos, const Eigen::Vector3d& norm)
                : position(pos), normal(norm) {}
        };

        std::vector<Point> points;

        // Required interface for nanoflann KD-tree
        inline size_t kdtree_get_point_count() const { return points.size(); }
        inline double kdtree_get_pt(const size_t idx, const size_t dim) const {
            return points[idx].position[dim];
        }
        template <typename BBOX>
        bool kdtree_get_bbox(BBOX&) const { return false; }

        void reserve(size_t size) { points.reserve(size); }
        void addPoint(const Eigen::Vector3d& pos, const Eigen::Vector3d& norm) {
            points.emplace_back(pos, norm);
        }
    };

    // Main class for converting between meshes and SDFs
    class SDFConverter {
    public:
        // Define KD-tree type for fast nearest neighbor searches
        using KDTreeType = nanoflann::KDTreeSingleIndexAdaptor<
            nanoflann::L2_Simple_Adaptor<double, PointCloudAdapter>,
            PointCloudAdapter,
            3 > ;

        // Configuration parameters for the conversion process
        struct Parameters {
            double minVoxelSize = 0.01;                 // Smallest allowable voxel
            double maxVoxelSize = 1.0;                  // Largest allowable voxel
            double adaptivityFactor = 0.1;              // Controls grid refinement
            int numThreads = omp_get_max_threads();     // Parallel processing
            bool useCache = true;                       // Enable distance caching
            double isoValue = 0.0;                      // SDF surface threshold
            double surfaceOffset = 0.0;                 // Offset from surface [NOT SUPPORTED, MAY CRASH]
            int upsampleFactor = 2;                     // Grid refinement factor
            int smoothingIterations = 15;               // Mesh smoothing passes
            double featureAngle = 60.0;                 // Sharp feature threshold
            double passBand = 0.1;                      // Smoothing intensity
            bool preserveVolume = true;                 // Maintain mesh volume
            bool isSurfaceMesh = true;                  // Surface vs volumetric
            int maxDepth = 8;                           // Max octree depth
            double surfaceBand = 2.0;                   // Surface influence range
        };

        // Stores surface point cloud information
        struct SurfaceInfo {
            Eigen::AlignedBox3d bounds;
        };

        // Node for adaptive spatial subdivision
        struct OctreeNode {
            Eigen::Vector3d center;
            double size;
            double distance;
            std::array<std::shared_ptr<OctreeNode>, 8> children;
            bool isLeaf;
            bool initialized;

            OctreeNode(const Eigen::Vector3d& c, double s)
                : center(c), size(s), distance(0), isLeaf(true), initialized(false) {}
        };

        // Stores original mesh boundary information
        struct BoundaryData {
            std::vector<Eigen::Vector3d> originalPoints;
        };

        // Constructor and main conversion methods
        SDFConverter(const Parameters& params = Parameters());

        vtkSmartPointer<vtkImageData> polyDataToSDF(
            vtkSmartPointer<vtkPolyData> polydata
        );

        vtkSmartPointer<vtkPolyData> sdfToPolyData(
            vtkSmartPointer<vtkImageData> sdfImage
        );

    private:
        // Internal parameters for octree construction
        struct OctreeParams {
            double minSize;
            double surfaceBand;
            int maxDepth;
        };

        // Thread-local storage to avoid allocation overhead
        static thread_local std::vector<size_t> tls_ret_index;
        static thread_local std::vector<double> tls_out_dist_sqr;

        Parameters params;
        DistanceCache cache;
        BoundaryData boundaryData;

        // Helper methods for processing
        vtkSmartPointer<vtkImageData> upsampleSDF(
            vtkSmartPointer<vtkImageData> inputSDF
        );

        vtkSmartPointer<vtkPolyData> refineMesh(
            vtkSmartPointer<vtkPolyData> inputMesh
        );

        void preprocessMesh(vtkSmartPointer<vtkPolyData> polyData);

        void computeOptimalGridSize(
            const double bounds[6],
            int dimensions[3]
        );

        double computeSignedDistance(
            const Eigen::Vector3d& point,
            const PointCloudAdapter& cloud,
            const KDTreeType& kdtree
        );

        vtkSmartPointer<vtkImageData> createAdaptiveGrid(
            const double bounds[6],
            const int dimensions[3]
        );

        void extractBoundaryData(vtkSmartPointer<vtkPolyData> mesh);

        vtkSmartPointer<vtkPolyData> cleanBoundariesWithStoredData(
            vtkSmartPointer<vtkPolyData> mesh
        );

        SurfaceInfo detectSurface(const PointCloudAdapter& cloud);

        std::shared_ptr<SDFConverter::OctreeNode> buildAdaptiveOctree(
            const Eigen::Vector3d& center,
            double size,
            const PointCloudAdapter& cloud,
            const KDTreeType& kdtree,
            const SurfaceInfo& surfaceInfo,
            double minSize,
            int currentDepth
        );

        void octreeToImageData(
            std::shared_ptr<OctreeNode> root,
            vtkSmartPointer<vtkImageData> sdfImage,
            const double bounds[6]
        );
    };
} // namespace sdf
