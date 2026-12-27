# 5-10 Minute Presentation Outline

1. **Introduction & Goals (0:00 - 1:00):** Introduce the project title, explain why you chose batch image processing with CUDA/NPP, and state the goal of processing multiple high-resolution images in a single run.
2. **Architecture & Code Walkthrough (1:00 - 3:00):** Screen-share `src/main.cu` on GitHub. Highlight `cudaMallocPitch`, `cudaMemcpy2D`, the NPP calls (`nppiFilterSobelHoriz_8u_C1R`, `nppiFilterGauss_8u_C1R`), the custom `BrightenKernel`, and CLI argument parsing.
3. **Live Demo / Execution Proof (3:00 - 4:30):** Run `chmod +x run.sh && ./run.sh` in your terminal (or show the recorded output), open `logs/sobel_metrics.csv`, and display a before-and-after image comparison.
4. **Challenges & Lessons Learned (4:30 - 5:30):** Briefly discuss handling memory pitch/stride alignment, managing device allocations without leaks, and using CUDA events for accurate GPU kernel timing.
5. **Next Steps (5:30 - 6:30):** Mention future enhancements—such as overlapping host-to-device transfers with CUDA streams, adding support for RGB color images (`C3R`), and benchmarking against an OpenCV CPU baseline.
