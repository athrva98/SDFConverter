#include "SDFConverter.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include <vtkSTLReader.h>
#include <vtkSTLWriter.h>

namespace {

void printUsage(const char* programName) {
    std::cerr
        << "Usage: " << programName << " <input_stl> <output_stl> [options]\n"
        << "Options:\n"
        << "  --help                     : Show this help message\n"
        << "  --upsample-factor <n>      : Upsample factor before meshing (default: 1)\n"
        << "  --min-voxel-size <n>       : Target SDF voxel size (default: 0.051)\n"
        << "  --max-voxel-size <n>       : Maximum voxel size when coarsening (default: 4.50)\n"
        << "  --adaptivity-factor <n>    : Octree adaptivity in (0,1] (default: 0.8)\n"
        << "  --num-threads <n>          : Number of threads (default: 10)\n"
        << "  --max-depth <n>            : Maximum octree depth (default: 18)\n"
        << "  --surface-band <n>         : Near-surface refinement band (default: 2.0)\n"
        << "  --iso-value <n>            : Isosurface extraction value (default: 0.0)\n"
        << "  --surface-offset <n>       : Positive expands the zero surface (default: 0.0)\n"
        << "  --smoothing-iterations <n> : Mesh smoothing passes, 0 disables (default: 15)\n"
        << "  --no-preserve-volume       : Disable volume preservation after smoothing\n"
        << "  --feature-angle <n>        : Sharp feature angle in degrees (default: 60)\n"
        << "  --pass-band <n>            : Windowed-sinc pass band in (0,1] (default: 0.1)\n"
        << "  --max-grid-cells <n>       : Maximum output grid points (default: 64000000)\n"
        << "  --no-surface-cleanup       : Disable cleanup against the original surface\n"
        << "  --cache                    : Enable distance caching (default: off)\n";
}

int parseIntArg(const std::string& text, const char* name) {
    errno = 0;
    char* end = nullptr;
    const long value = std::strtol(text.c_str(), &end, 10);
    if (errno == ERANGE || end == text.c_str() || *end != '\0' ||
        value < std::numeric_limits<int>::min() ||
        value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string("Invalid integer for ") + name + ": " + text);
    }
    return static_cast<int>(value);
}

size_t parseSizeArg(const std::string& text, const char* name) {
    errno = 0;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
    if (errno == ERANGE || end == text.c_str() || *end != '\0' || text[0] == '-') {
        throw std::invalid_argument(std::string("Invalid integer for ") + name + ": " + text);
    }
    if (value > std::numeric_limits<size_t>::max()) {
        throw std::invalid_argument(std::string("Value too large for ") + name + ": " + text);
    }
    return static_cast<size_t>(value);
}

double parseDoubleArg(const std::string& text, const char* name) {
    errno = 0;
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (errno == ERANGE || end == text.c_str() || *end != '\0' || !std::isfinite(value)) {
        throw std::invalid_argument(std::string("Invalid number for ") + name + ": " + text);
    }
    return value;
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc < 2) {
        printUsage(argv[0]);
        return 1;
    }

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                printUsage(argv[0]);
                return 0;
            }
        }

        if (argc < 3) {
            printUsage(argv[0]);
            return 1;
        }

        const std::string inputPath = argv[1];
        const std::string outputPath = argv[2];

        sdf::SDFConverter::Parameters params;

        for (int i = 3; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--no-surface-cleanup") {
                params.isSurfaceMesh = false;
                continue;
            }
            if (arg == "--cache") {
                params.useCache = true;
                continue;
            }
            if (arg == "--no-preserve-volume") {
                params.preserveVolume = false;
                continue;
            }
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for argument " + arg);
            }
            const std::string value = argv[++i];
            if (arg == "--upsample-factor") {
                params.upsampleFactor = parseIntArg(value, "--upsample-factor");
            } else if (arg == "--min-voxel-size") {
                params.minVoxelSize = parseDoubleArg(value, "--min-voxel-size");
            } else if (arg == "--max-voxel-size") {
                params.maxVoxelSize = parseDoubleArg(value, "--max-voxel-size");
            } else if (arg == "--adaptivity-factor") {
                params.adaptivityFactor = parseDoubleArg(value, "--adaptivity-factor");
            } else if (arg == "--num-threads") {
                params.numThreads = parseIntArg(value, "--num-threads");
            } else if (arg == "--max-depth") {
                params.maxDepth = parseIntArg(value, "--max-depth");
            } else if (arg == "--surface-band") {
                params.surfaceBand = parseDoubleArg(value, "--surface-band");
            } else if (arg == "--iso-value") {
                params.isoValue = parseDoubleArg(value, "--iso-value");
            } else if (arg == "--surface-offset") {
                params.surfaceOffset = parseDoubleArg(value, "--surface-offset");
            } else if (arg == "--smoothing-iterations") {
                params.smoothingIterations = parseIntArg(value, "--smoothing-iterations");
            } else if (arg == "--feature-angle") {
                params.featureAngle = parseDoubleArg(value, "--feature-angle");
            } else if (arg == "--pass-band") {
                params.passBand = parseDoubleArg(value, "--pass-band");
            } else if (arg == "--max-grid-cells") {
                params.maxGridCells = parseSizeArg(value, "--max-grid-cells");
            } else {
                throw std::invalid_argument("Unknown option: " + arg);
            }
        }

        std::ifstream inputFile(inputPath, std::ios::binary);
        if (!inputFile.good()) {
            throw std::runtime_error("Cannot open input STL: " + inputPath);
        }
        inputFile.close();

        auto reader = vtkSmartPointer<vtkSTLReader>::New();
        reader->SetFileName(inputPath.c_str());
        reader->Update();
        if (!reader->GetOutput() || reader->GetOutput()->GetNumberOfPoints() == 0) {
            throw std::runtime_error("Failed to read input STL or mesh is empty: " + inputPath);
        }

        sdf::SDFConverter converter(params);
        auto sdfImage = converter.polyDataToSDF(reader->GetOutput());
        auto outputMesh = converter.sdfToPolyData(sdfImage);

        auto writer = vtkSmartPointer<vtkSTLWriter>::New();
        writer->SetFileName(outputPath.c_str());
        writer->SetInputData(outputMesh);
        if (!writer->Write()) {
            throw std::runtime_error("Failed to write output STL: " + outputPath);
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    } catch (...) {
        std::cerr << "Error: unknown exception" << std::endl;
        return 1;
    }
}
