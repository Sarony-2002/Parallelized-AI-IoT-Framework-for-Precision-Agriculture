# Parallelized AI-IoT Framework for Precision Agriculture

Final course project for **Parallel Computer Architecture** course, implementing and benchmarking sequential and OpenMP/C++ parallelized machine learning pipelines for precision agriculture water quality analytics.

## Overview

Modern IoT agricultural monitoring generates continuous sensor streams where sequential processing can introduce latency. This project implements a C++ (`C++20`) classification pipeline using **OpenCV** (`cv::ml::RTrees`, `cv::ml::KNearest`) and the **XGBoost C API** (`xgboost/c_api.h`) across three supervised models on a water quality dataset:

- **Random Forest (`RTrees`):** `max_depth = 14`, `min_sample_count = 2`, `use_surrogates = false`, `active_var_count = floor(sqrt(cols))`, `300` max iterations.
- **k-Nearest Neighbors (`KNearest`):** Classification mode with Euclidean distance (`k = 5` default).
- **XGBoost (`hist`):** `max_depth = 6`, `eta = 0.1`, `subsample = 0.8`, `colsample_bytree = 0.8`, `200` boosting rounds (`binary:logistic` for binary targets or `multi:softprob` for multi-class).

## Parallelization & Synchronization Design

Guided by sequential profiling—which showed Random Forest training as the primary runtime hotspot—the parallel implementation (`parallel.cpp`) combines:

- **Task-Level Parallelism:** Launches Random Forest, k-Nearest Neighbors, and XGBoost concurrently via `std::async(std::launch::async, ...)`, allowing each model's `train -> infer -> eval` pipeline to run independently without a global barrier.
- **Data-Level Parallelism:** Uses `#pragma omp parallel for` across feature matrix construction (`Xtr`, `Xte`), test prediction conversion loops, and metric computation.
- **Race-Condition Modes & Synchronization:** Supports four compile-time metric modes (`METRIC_MODE_RACE`, `METRIC_MODE_CRITICAL`, `METRIC_MODE_ATOMIC`, and `METRIC_MODE_REDUCTION`, defaulting to `METRIC_MODE_REDUCTION` in `parallel.cpp`) to avoid shared-accumulator data races while keeping overhead low.
- **Oversubscription Control:** Caps internal library thread pools (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `cv::setNumThreads`, and XGBoost `nthread`) based on `max(1, threads / 3)` when running concurrent model tasks.

## Dataset & Preprocessing

- **Dataset:** Water quality dataset (`3,276` samples, `2` classes, physicochemical attributes such as pH, hardness, solids, chloramines, sulfate, conductivity, organic carbon, trihalomethanes, and turbidity; `AI1_5 - Final Paper.pdf` references `water_potability 2.csv` / Water Quality dataset).
- **Feature Engineering & Augmentation:** Performs stratified splitting (default `test_ratio = 0.2`), computes training-only column means and standard deviations, appends binary missingness indicators (`2 * D` total features), and optionally oversamples minority training classes with Gaussian jitter (`aug_noise = 0.05` default).

## Benchmark Summary

Evaluated across 3 runs on a MacBook Pro M3 (`g++-14 -O3 -std=c++20`, `80/20` split):

| Configuration | Mean Runtime (ms) | Speedup vs. 1-CPU Seq | Parallel Efficiency |
| :--- | :---: | :---: | :---: |
| Sequential (`1 CPU`) | `1480.35` | `1.00x` | — |
| Parallel (`2 threads`) | `1393.60` | `1.06x` | `0.53` |
| Parallel (`3 threads`) | `1349.82` | `1.10x` | `0.37` |
| Parallel (`4 threads`) | `1334.14` | `1.11x` | `0.28` |
| Parallel (`5 threads`) | `1334.58` | `1.11x` | `0.22` |
