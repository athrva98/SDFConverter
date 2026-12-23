#include "SDFConverter.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>

#include <vtkCleanPolyData.h>
#include <vtkPolyData.h>
#include <vtkSphereSource.h>
#include <vtkTriangleFilter.h>

int main(int argc, char** argv) {
    const int resolution = argc > 1 ? std::atoi(argv[1]) : 48;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 5;
    const int threads = argc > 3 ? std::atoi(argv[3]) : 4;

    auto sphere = vtkSmartPointer<vtkSphereSource>::New();
    sphere->SetRadius(1.0);
    sphere->SetCenter(0.0, 0.0, 0.0);
    sphere->SetThetaResolution(resolution);
    sphere->SetPhiResolution(resolution);
    sphere->Update();

    auto clean = vtkSmartPointer<vtkCleanPolyData>::New();
    clean->SetInputConnection(sphere->GetOutputPort());
    clean->Update();

    auto tri = vtkSmartPointer<vtkTriangleFilter>::New();
    tri->SetInputData(clean->GetOutput());
    tri->Update();

    sdf::SDFConverter::Parameters params;
    params.useCache = false;
    params.upsampleFactor = 1;
    params.minVoxelSize = 0.05;
    params.maxVoxelSize = 0.2;
    params.adaptivityFactor = 0.8;
    params.numThreads = threads;
    params.maxDepth = 12;
    params.surfaceBand = 2.0;
    params.isSurfaceMesh = true;
    params.smoothingIterations = 15;

    {
        sdf::SDFConverter converter(params);
        auto mesh = vtkSmartPointer<vtkPolyData>::New();
        mesh->DeepCopy(tri->GetOutput());
        auto sdf = converter.polyDataToSDF(mesh);
        auto out = converter.sdfToPolyData(sdf);
        (void)out;
    }

    double totalMs = 0.0;
    double sdfMs = 0.0;
    double meshMs = 0.0;
    int dims[3] = {0, 0, 0};
    vtkIdType outPts = 0;
    for (int r = 0; r < reps; ++r) {
        sdf::SDFConverter converter(params);
        auto mesh = vtkSmartPointer<vtkPolyData>::New();
        mesh->DeepCopy(tri->GetOutput());

        const auto t0 = std::chrono::steady_clock::now();
        auto sdf = converter.polyDataToSDF(mesh);
        const auto t1 = std::chrono::steady_clock::now();
        auto out = converter.sdfToPolyData(sdf);
        const auto t2 = std::chrono::steady_clock::now();

        totalMs += std::chrono::duration<double, std::milli>(t2 - t0).count();
        sdfMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
        meshMs += std::chrono::duration<double, std::milli>(t2 - t1).count();

        sdf->GetDimensions(dims);
        outPts = out ? out->GetNumberOfPoints() : 0;
    }

    std::printf("grid %dx%dx%d out_points %lld\n", dims[0], dims[1], dims[2],
                static_cast<long long>(outPts));
    std::printf("sdf_ms %.3f\n", sdfMs / reps);
    std::printf("mesh_ms %.3f\n", meshMs / reps);
    std::printf("time_ms %.3f\n", totalMs / reps);
    return 0;
}
