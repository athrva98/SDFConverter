#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <vtkImageData.h>
#include <vtkPolyData.h>
#include <vtkSmartPointer.h>

#include "nanoflann.hpp"

namespace sdf {

    // Optional thread-safe cache for repeated distance evaluations on the same
    // mesh. It is disabled by default because the first conversion does not
    // benefit from it; enable it when converting the same mesh multiple times.
    class DistanceCache {
    public:
        // Prevent unbounded memory growth.
        static constexpr size_t MAX_CACHE_SIZE = 1000000;

        struct CacheKey {
            int64_t x, y, z;

            bool operator==(const CacheKey& other) const noexcept {
                return x == other.x && y == other.y && z == other.z;
            }
        };

        struct CacheKeyHash {
            size_t operator()(const CacheKey& key) const noexcept;
        };

        bool tryGet(const CacheKey& key, double& value);
        void insert(const CacheKey& key, double value);
        void clear();

    private:
        std::unordered_map<CacheKey, double, CacheKeyHash> cache;
        std::mutex cacheMutex;
    };

    // Adapter class to make point clouds work with nanoflann KD-tree.
    // Stores both position and a unit normal for each point.
    class PointCloudAdapter {
    public:
        struct Point {
            Eigen::Vector3d position;
            Eigen::Vector3d normal;

            Point(const Eigen::Vector3d& pos, const Eigen::Vector3d& norm)
                : position(pos), normal(norm) {}
        };

        std::vector<Point> points;

        // Required interface for nanoflann KD-tree.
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

    // Main class for converting between triangle meshes and SDFs.
    class SDFConverter {
    public:
        using KDTreeType = nanoflann::KDTreeSingleIndexAdaptor<
            nanoflann::L2_Simple_Adaptor<double, PointCloudAdapter>,
            PointCloudAdapter,
            3>;

        // Configuration parameters for the conversion process.
        struct Parameters {
            double minVoxelSize = 0.051;      // Target grid spacing / minimum octree leaf size
            double maxVoxelSize = 4.50;       // Maximum spacing allowed when coarsening for maxGridCells
            double adaptivityFactor = 0.8;    // Controls octree refinement in the transition band
            int numThreads = 10;              // Parallel processing threads
            bool useCache = false;            // Enable distance caching across repeated conversions
            double isoValue = 0.0;            // SDF surface threshold
            double surfaceOffset = 0.0;       // Positive values expand the zero level set outward
            int upsampleFactor = 1;           // Image upsampling factor before meshing
            int smoothingIterations = 15;     // Mesh smoothing passes (0 disables smoothing)
            double featureAngle = 60.0;       // Sharp feature threshold in degrees
            double passBand = 0.1;            // Windowed-sinc smoothing pass band (0, 1]
            bool preserveVolume = true;       // Rescale smoothed closed meshes to preserve volume
            bool isSurfaceMesh = true;        // Keep only geometry near the original surface
            int maxDepth = 18;                // Maximum adaptive-octree depth
            double surfaceBand = 2.0;         // Width of the near-surface refinement band
            size_t maxGridCells = 64000000;   // Caps output image size and memory use
        };

        // Stores surface point cloud information.
        struct SurfaceInfo {
            Eigen::AlignedBox3d bounds;
        };

        // Node for adaptive spatial subdivision. Near-surface leaves are
        // evaluated per grid point; far leaves use a stored nearest point.
        struct OctreeNode {
            Eigen::Vector3d center;
            double size;
            double distance;
            std::array<std::shared_ptr<OctreeNode>, 8> children;
            bool isLeaf;
            bool initialized;
            bool useNearestPoint;
            size_t nearestPointIndex;

            OctreeNode(const Eigen::Vector3d& c, double s)
                : center(c),
                  size(s),
                  distance(0.0),
                  children{},
                  isLeaf(true),
                  initialized(false),
                  useNearestPoint(false),
                  nearestPointIndex(0) {}
        };

        // Stores the original mesh surface for the optional final cleanup.
        struct BoundaryData {
            std::vector<Eigen::Vector3d> originalPoints;
            vtkSmartPointer<vtkPolyData> referenceMesh;
            double keepDistance = 0.0;
        };

        SDFConverter(const Parameters& params = Parameters());

        vtkSmartPointer<vtkImageData> polyDataToSDF(
            vtkSmartPointer<vtkPolyData> polydata
        );

        vtkSmartPointer<vtkPolyData> sdfToPolyData(
            vtkSmartPointer<vtkImageData> sdfImage
        );

    private:
        Parameters params;
        DistanceCache cache;
        BoundaryData boundaryData;
        uint64_t cacheMeshSignature = 0;

        vtkSmartPointer<vtkImageData> upsampleSDF(
            vtkSmartPointer<vtkImageData> inputSDF
        ) const;

        vtkSmartPointer<vtkPolyData> refineMesh(
            vtkSmartPointer<vtkPolyData> inputMesh
        ) const;

        void preprocessMesh(vtkSmartPointer<vtkPolyData> polyData);

        double computeOptimalGridSize(
            const double bounds[6],
            int dimensions[3],
            double origin[3]
        ) const;

        double computeSignedDistance(
            const Eigen::Vector3d& point,
            const PointCloudAdapter& cloud,
            const KDTreeType& kdtree
        );

        vtkSmartPointer<vtkImageData> createAdaptiveGrid(
            const double origin[3],
            double spacing,
            const int dimensions[3]
        ) const;

        void extractBoundaryData(vtkSmartPointer<vtkPolyData> mesh);

        vtkSmartPointer<vtkPolyData> cleanBoundariesWithStoredData(
            vtkSmartPointer<vtkPolyData> mesh
        ) const;

        SurfaceInfo detectSurface(const PointCloudAdapter& cloud) const;

        std::shared_ptr<OctreeNode> buildAdaptiveOctree(
            const Eigen::Vector3d& center,
            double size,
            const PointCloudAdapter& cloud,
            const KDTreeType& kdtree,
            double minSize,
            int currentDepth
        );

        void octreeToImageData(
            std::shared_ptr<OctreeNode> root,
            vtkSmartPointer<vtkImageData> sdfImage,
            const PointCloudAdapter& cloud,
            const KDTreeType& kdtree
        );
    };
} // namespace sdf
