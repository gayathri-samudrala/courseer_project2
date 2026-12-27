// Copyright 2026 GPU Specialization Capstone Project
// License: MIT
//
// Batch image processor using CUDA and NVIDIA Performance Primitives (NPP).
// Supports Gaussian blur, Sobel edge detection, and custom CUDA brightness scaling.

#include <cuda_runtime.h>
#include <npp.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#define CHECK_CUDA(call)                                                   \
  do {                                                                     \
    cudaError_t err = (call);                                              \
    if (err != cudaSuccess) {                                              \
      std::cerr << "CUDA Error at " << __FILE__ << ":" << __LINE__ << " - " \
                << cudaGetErrorString(err) << std::endl;                   \
      std::exit(EXIT_FAILURE);                                             \
    }                                                                      \
  } while (0)

#define CHECK_NPP(call)                                                   \
  do {                                                                    \
    NppStatus status = (call);                                            \
    if (status != NPP_SUCCESS) {                                          \
      std::cerr << "NPP Error at " << __FILE__ << ":" << __LINE__ << " - " \
                << status << std::endl;                                   \
      std::exit(EXIT_FAILURE);                                            \
    }                                                                     \
  } while (0)

struct Config {
  std::string input_dir = "data/input";
  std::string output_dir = "data/output";
  std::string filter = "sobel";  // Options: sobel, gauss, brighten
  std::string log_file = "logs/execution_metrics.csv";
  int brightness_delta = 30;
};

struct PgmImage {
  int width = 0;
  int height = 0;
  int max_val = 255;
  std::vector<Npp8u> data;
};

bool LoadPgm(const std::string& path, PgmImage* img) {
  std::ifstream file(path, std::ios::binary);
  if (!file.is_open()) return false;

  std::string magic;
  file >> magic;
  if (magic != "P5") return false;

  // Skip comments if present.
  while (file.peek() == '\n' || file.peek() == ' ' || file.peek() == '\r') {
    file.get();
  }
  while (file.peek() == '#') {
    std::string comment;
    std::getline(file, comment);
  }

  file >> img->width >> img->height >> img->max_val;
  file.get();  // Consume single whitespace byte before binary data.

  img->data.resize(static_cast<size_t>(img->width) * img->height);
  file.read(reinterpret_cast<char*>(img->data.data()), img->data.size());
  return file.good();
}

bool SavePgm(const std::string& path, const PgmImage& img) {
  std::ofstream file(path, std::ios::binary);
  if (!file.is_open()) return false;

  file << "P5\n" << img.width << " " << img.height << "\n" << img.max_val << "\n";
  file.write(reinterpret_cast<const char*>(img.data.data()), img.data.size());
  return file.good();
}

__global__ void BrightenKernel(const unsigned char* src, unsigned char* dst,
                               int width, int height, int pitch, int delta) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x < width && y < height) {
    int idx = y * pitch + x;
    int val = static_cast<int>(src[idx]) + delta;
    dst[idx] = static_cast<unsigned char>(min(255, max(0, val)));
  }
}

void PrintUsage(const char* prog_name) {
  std::cout << "Usage: " << prog_name << " [options]\n"
            << "  --input <dir>      Input directory containing .pgm images\n"
            << "  --output <dir>     Output directory for processed images\n"
            << "  --filter <type>    Filter: sobel | gauss | brighten\n"
            << "  --log <file>       CSV metrics log path\n"
            << "  --delta <int>      Brightness delta (default: 30)\n";
}

Config ParseArgs(int argc, char* argv[]) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--input" && i + 1 < argc) {
      cfg.input_dir = argv[++i];
    } else if (arg == "--output" && i + 1 < argc) {
      cfg.output_dir = argv[++i];
    } else if (arg == "--filter" && i + 1 < argc) {
      cfg.filter = argv[++i];
    } else if (arg == "--log" && i + 1 < argc) {
      cfg.log_file = argv[++i];
    } else if (arg == "--delta" && i + 1 < argc) {
      cfg.brightness_delta = std::atoi(argv[++i]);
    } else if (arg == "--help") {
      PrintUsage(argv[0]);
      std::exit(EXIT_SUCCESS);
    }
  }
  return cfg;
}

int main(int argc, char* argv[]) {
  Config cfg = ParseArgs(argc, argv);
  fs::create_directories(cfg.output_dir);
  fs::create_directories(fs::path(cfg.log_file).parent_path());

  std::ofstream log(cfg.log_file);
  log << "filename,width,height,filter,gpu_time_ms\n";

  int processed_count = 0;
  double total_gpu_ms = 0.0;

  for (const auto& entry : fs::directory_iterator(cfg.input_dir)) {
    if (entry.path().extension() != ".pgm") continue;

    PgmImage src_img;
    if (!LoadPgm(entry.path().string(), &src_img)) {
      std::cerr << "Skipping unreadable file: " << entry.path() << std::endl;
      continue;
    }

    int width = src_img.width;
    int height = src_img.height;
    size_t d_src_pitch = 0;
    size_t d_dst_pitch = 0;
    Npp8u* d_src = nullptr;
    Npp8u* d_dst = nullptr;

    CHECK_CUDA(cudaMallocPitch(&d_src, &d_src_pitch, width, height));
    CHECK_CUDA(cudaMallocPitch(&d_dst, &d_dst_pitch, width, height));

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaMemcpy2D(d_src, d_src_pitch, src_img.data.data(), width,
                            width, height, cudaMemcpyHostToDevice));

    NppiSize roi = {width, height};
    CHECK_CUDA(cudaEventRecord(start));

    if (cfg.filter == "sobel") {
      CHECK_NPP(nppiFilterSobelHoriz_8u_C1R(
          d_src, static_cast<int>(d_src_pitch), d_dst,
          static_cast<int>(d_dst_pitch), roi));
    } else if (cfg.filter == "gauss") {
      CHECK_NPP(nppiFilterGauss_8u_C1R(
          d_src, static_cast<int>(d_src_pitch), d_dst,
          static_cast<int>(d_dst_pitch), roi, NPP_MASK_SIZE_5_X_5));
    } else if (cfg.filter == "brighten") {
      dim3 block(16, 16);
      dim3 grid((width + block.x - 1) / block.x,
                (height + block.y - 1) / block.y);
      BrightenKernel<<<grid, block>>>(d_src, d_dst, width, height,
                                      static_cast<int>(d_dst_pitch),
                                      cfg.brightness_delta);
      CHECK_CUDA(cudaGetLastError());
    } else {
      std::cerr << "Unknown filter: " << cfg.filter << std::endl;
      return EXIT_FAILURE;
    }

    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start, stop));

    PgmImage dst_img;
    dst_img.width = width;
    dst_img.height = height;
    dst_img.max_val = src_img.max_val;
    dst_img.data.resize(static_cast<size_t>(width) * height);

    CHECK_CUDA(cudaMemcpy2D(dst_img.data.data(), width, d_dst, d_dst_pitch,
                            width, height, cudaMemcpyDeviceToHost));

    std::string out_path = cfg.output_dir + "/" + cfg.filter + "_" +
                           entry.path().filename().string();
    SavePgm(out_path, dst_img);

    log << entry.path().filename().string() << "," << width << "," << height
        << "," << cfg.filter << "," << std::fixed << std::setprecision(4)
        << elapsed_ms << "\n";

    std::cout << "Processed " << entry.path().filename().string() << " ("
              << width << "x" << height << ") in " << elapsed_ms << " ms\n";

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaFree(d_src));
    CHECK_CUDA(cudaFree(d_dst));

    total_gpu_ms += elapsed_ms;
    ++processed_count;
  }

  std::cout << "Done. Processed " << processed_count
            << " images. Total GPU kernel time: " << total_gpu_ms << " ms.\n";
  return EXIT_SUCCESS;
}
