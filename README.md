
# Adaptive AI Inference Engine

![CI](https://github.com/AVJ1174/adaptive-ai-inference/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-ML-orange)
![Docker](https://img.shields.io/badge/Docker-Containerized-blue)
![Azure](https://img.shields.io/badge/Azure-Deployed-0078D4)

**Confidence-based dynamic model routing for efficient neural network inference.**

An adaptive inference system that dynamically selects between lightweight and heavyweight convolutional neural networks to reduce inference latency while maintaining classification accuracy.

## Live Demo

[Launch Adaptive AI Inference Engine](https://adaptive-ai-inference.happyocean-13a45a2d.japaneast.azurecontainerapps.io/)

The application is deployed on Microsoft Azure Container Apps.

Download the included [sample.png](sample.png), upload it to the application, and adjust the confidence threshold to observe dynamic model routing in real time.

> **Note:** The application is configured to scale to zero when idle. The first request after inactivity may experience a cold-start delay.

## Key Results

| Metric | Result |
|---|---:|
| Mean inference latency reduction | **46.75%** |
| Inference speedup | **1.88x** |
| Test classification accuracy | **89.96%** |
| Observed accuracy loss | **0.00 percentage points** |
| Heavyweight executions avoided | **83.37%** |
| Automated tests passed | **8/8** |

Benchmarked on an Apple M3 Pro CPU using 10,000 Fashion-MNIST test images across three repeated benchmark runs.

## Problem Statement

Computationally expensive neural networks are often executed for every prediction, even when a smaller model could correctly classify simpler inputs.

This project investigates whether confidence-based model routing can reduce average inference latency without significantly sacrificing classification accuracy.

Instead of executing the heavyweight model for every input, the system dynamically allocates computation based on the lightweight model's prediction confidence.

## System Architecture

```mermaid
flowchart TD
    A[Input Image] --> B[Image Preprocessing]
    B --> C[Lightweight CNN]
    C --> D[Softmax Confidence]
    D --> E{Confidence >= Threshold?}
    E -->|Yes| F[Accept Lightweight Prediction]
    E -->|No| G[Execute Heavyweight CNN]
    F --> H[Final Prediction]
    G --> H
    H --> I[REST API Response]
    I --> J[Web Interface]
```

The lightweight model processes every input. If its prediction confidence falls below the selected threshold, the input is escalated to the heavyweight model.

## Model Architectures

### Lightweight CNN

- Convolutional layer with 8 filters
- ReLU activation
- Max pooling
- Flattening
- Fully connected classification layer

| Layer | Output Shape |
|---|---|
| Input | 1 x 28 x 28 |
| Conv2d | 8 x 28 x 28 |
| ReLU | 8 x 28 x 28 |
| MaxPool2d | 8 x 14 x 14 |
| Flatten | 1568 |
| Linear | 10 |

### Heavyweight CNN

- Two convolutional layers with 32 and 64 filters
- ReLU activations
- Max pooling
- Fully connected hidden layer with 128 neurons
- Final classification layer

| Layer | Output Shape |
|---|---|
| Input | 1 x 28 x 28 |
| Conv2d | 32 x 28 x 28 |
| ReLU | 32 x 28 x 28 |
| MaxPool2d | 32 x 14 x 14 |
| Conv2d | 64 x 14 x 14 |
| ReLU | 64 x 14 x 14 |
| MaxPool2d | 64 x 7 x 7 |
| Flatten | 3136 |
| Linear | 128 |
| ReLU | 128 |
| Linear | 10 |

Both models were trained using PyTorch, Adam optimization and cross-entropy loss.

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Epochs | 5 |
| Loss function | Cross-entropy loss |
| Training device | Apple M3 Pro GPU (MPS) |

## Dataset

Fashion-MNIST consists of 70,000 grayscale clothing images across 10 classes.

| Split | Number of images |
|---|---:|
| Training | 50,000 |
| Validation | 10,000 |
| Testing | 10,000 |

Both models were trained on the same training split. The validation split was used to select the routing threshold, while the test split was reserved for final evaluation.

The dataset contains the following classes:

- T-shirt/top
- Trouser
- Pullover
- Dress
- Coat
- Sandal
- Shirt
- Sneaker
- Bag
- Ankle boot

## Confidence-Based Routing

The maximum softmax probability of the lightweight model is used as the routing score.

The system accepts the lightweight prediction when its confidence meets the selected threshold. Otherwise, the heavyweight model is executed.

The expected average inference latency can be approximated as:

$$
T_{adaptive} = T_{small} + rT_{large} + T_{routing}
$$

Where:

- `T_small` is the lightweight model inference latency.
- `T_large` is the heavyweight model inference latency.
- `r` is the fraction of inputs escalated to the heavyweight model.
- `T_routing` is the additional routing overhead.

### Threshold Optimization

Multiple confidence thresholds were evaluated on the validation dataset.

The optimization objective was to minimize mean inference latency while maintaining accuracy within 0.5 percentage points of the heavyweight model.

The threshold selection algorithm automatically filters configurations that satisfy the accuracy constraint and selects the configuration with the lowest measured mean latency.

| Threshold | Validation Accuracy | Escalation Rate | Mean Latency |
|---:|---:|---:|---:|
| 0.00 | 88.48% | 0.00% | 0.0583 ms |
| 0.50 | 89.45% | 4.08% | 0.0613 ms |
| 0.60 | 90.34% | 9.99% | 0.0685 ms |
| **0.70** | **90.91%** | **16.30%** | **0.0773 ms** |
| 0.75 | 90.99% | 19.45% | 0.0818 ms |
| 0.80 | 91.06% | 23.13% | 0.0879 ms |
| 0.85 | 91.05% | 27.73% | 0.0967 ms |
| 0.90 | 91.13% | 34.18% | 0.1040 ms |
| 0.95 | 91.11% | 43.33% | 0.1192 ms |
| 0.99 | 91.14% | 62.23% | 0.1466 ms |

The selected threshold was **0.70**, which provided the lowest measured latency among the tested configurations satisfying the accuracy constraint.

The selected threshold was kept fixed during final test-set evaluation.

## Experimental Results

### Classification Accuracy

![Accuracy comparison](results/graphs/accuracy_comparison.png)

The adaptive inference system achieved the same aggregate test classification accuracy as the heavyweight model.

### Inference Latency

![Latency comparison](results/graphs/latency_comparison.png)

| Model | Test accuracy | Mean latency | Median latency | P95 latency |
|---|---:|---:|---:|---:|
| Lightweight | 88.01% | 0.0582 ms | 0.0549 ms | 0.0710 ms |
| Heavyweight | 89.96% | 0.1670 ms | 0.1662 ms | 0.1943 ms |
| Adaptive | **89.96%** | **0.0889 ms** | **0.0591 ms** | 0.2403 ms |

Compared with heavyweight-only inference, the adaptive system achieved:

- 46.75% reduction in mean inference latency.
- 1.88x inference speedup.
- Zero observed loss in aggregate test accuracy.

The adaptive system has higher P95 latency because escalated inputs require executing both models.

### Routing Distribution

![Routing distribution](results/graphs/routing_distribution.png)

Of the 10,000 test images:

- 8,337 were handled exclusively by the lightweight model.
- 1,663 required heavyweight model execution.

The system avoided heavyweight execution for 83.37% of test inputs while maintaining the heavyweight model's aggregate classification accuracy.

### CPU and GPU Performance

Initial single-image inference experiments were conducted on both the Apple M3 Pro CPU and GPU using PyTorch's MPS backend.

| Configuration | Mean Latency |
|---|---:|
| Lightweight CPU | 0.0508 ms |
| Heavyweight CPU | 0.1456 ms |
| Lightweight GPU | 0.2734 ms |
| Heavyweight GPU | 0.3061 ms |

For this particular workload, CPU inference outperformed GPU inference.

GPU dispatch and synchronization overhead may outweigh the benefits of parallel computation for small, single-image workloads.

Based on these observations, CPU inference was selected for the final adaptive system.

These initial measurements used a different benchmarking procedure from the final test-set experiments and are reported separately.

## Benchmarking Methodology

- Apple M3 Pro CPU
- Single-image inference
- 10,000 held-out test images
- Three repeated benchmark runs
- Rotating model execution order
- Warm-up iterations before measurement
- Gradient tracking disabled during inference
- Confidence computation included in the comparison
- Fixed confidence threshold selected using validation data

Reported latency statistics are averaged across the three benchmark runs.

Latency measurements exclude image loading, preprocessing and HTTP communication.

The reported performance improvements were measured locally on the Apple M3 Pro CPU, not on Azure.

Raw experimental results are available in the `results/` directory.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | PyTorch, Torchvision |
| Data Analysis | NumPy, Matplotlib |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Testing | Pytest, HTTPX |
| Version Control | Git, GitHub |
| Continuous Integration | GitHub Actions |
| Containerization | Docker |
| Container Registry | GitHub Container Registry |
| Cloud Deployment | Microsoft Azure Container Apps |

## Repository Structure

```text
adaptive-ai-inference/
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── docker.yml
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── static/
│       └── index.html
├── checkpoints/
│   ├── small_model.pth
│   └── large_model.pth
├── notebooks/
│   ├── 01_pytorch_fundamentals.ipynb
│   ├── 02_cnn_fundamentals.ipynb
│   └── 03_adaptive_inference.ipynb
├── results/
│   ├── graphs/
│   │   ├── accuracy_comparison.png
│   │   ├── latency_comparison.png
│   │   └── routing_distribution.png
│   ├── benchmark_runs.json
│   ├── benchmark_summary.json
│   └── benchmark_summary.csv
├── src/
│   ├── __init__.py
│   ├── models.py
│   ├── inference.py
│   ├── benchmark.py
│   └── visualize.py
├── tests/
│   ├── test_api.py
│   └── test_inference.py
├── .dockerignore
├── .gitignore
├── Dockerfile
├── requirements-app.txt
├── requirements.txt
├── sample.png
└── README.md
```

## Installation and Usage

### Clone the Repository

```bash
git clone https://github.com/AVJ1174/adaptive-ai-inference.git
cd adaptive-ai-inference
```

### Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

The project was developed using Python 3.13.7 on macOS (Apple Silicon). Linux compatibility was verified through GitHub Actions CI and Docker-based deployment on Azure.

Pretrained model checkpoints are included in the repository. Retraining is not required.

### Start the Application

```bash
uvicorn app.main:app --reload
```

Open the web interface:

http://127.0.0.1:8000

Upload the included `sample.png`, adjust the confidence threshold and execute adaptive inference.

## REST API

Interactive API documentation:

http://127.0.0.1:8000/docs

### Prediction Endpoint

```text
POST /predict
```

| Parameter | Type | Description |
|---|---|---|
| file | Image file | Input image for classification |
| threshold | Float | Confidence threshold between 0 and 1, default 0.70 |

### Example Request

```bash
curl -X POST \
  "http://127.0.0.1:8000/predict?threshold=0.70" \
  -F "file=@sample.png"
```

### Example Response

```json
{
    "prediction": 6,
    "confidence": 0.596057653427124,
    "small_model_confidence": 0.5675230622291565,
    "model_used": "Heavyweight",
    "threshold": 0.7,
    "latency_ms": 0.9514170087641105,
    "class_name": "Shirt"
}
```

The response includes the predicted class, prediction confidence, lightweight model confidence, selected model, threshold and inference latency.

Actual latency varies depending on hardware, workload and application state.

### Input Validation

The API returns appropriate HTTP error responses for invalid image files and confidence thresholds outside the supported range.

## Reproduce Benchmarks

Execute the benchmark module:

```bash
python -m src.benchmark
```

The benchmark module automatically loads the trained checkpoints, downloads the Fashion-MNIST test dataset if required, executes repeated benchmarks and saves the experimental results.

Generate experimental graphs:

```bash
python -m src.visualize
```

Generated results are stored in the `results/` directory.

## Automated Testing

Run the test suite:

```bash
python -m pytest tests/ -v
```

The project includes eight automated tests.

| Test | Purpose |
|---|---|
| test_model_output_shape | Verify CNN output dimensions |
| test_lightweight_routing | Verify lightweight model selection |
| test_heavyweight_routing | Verify heavyweight model selection |
| test_prediction_range | Validate prediction and confidence ranges |
| test_home | Verify frontend accessibility |
| test_prediction | Verify end-to-end API prediction |
| test_invalid_image | Verify invalid image handling |
| test_invalid_threshold | Verify threshold validation |

All eight tests passed locally and the GitHub Actions CI workflow completed successfully on Linux.

## Docker and Cloud Deployment

The application is containerized using Docker and deployed on Microsoft Azure Container Apps.

The deployment image uses CPU-only PyTorch dependencies to avoid unnecessary GPU-related packages.

### Deployment Architecture

```mermaid
flowchart TD
    A[Local Development] --> B[GitHub Repository]
    B --> C[GitHub Actions CI]
    C --> D[Automated Tests]
    B --> E[Manual Docker Build Workflow]
    E --> F[CPU-only AMD64 Docker Image]
    F --> G[GitHub Container Registry]
    G --> H[Azure Container Apps]
    H --> I[Public HTTPS Endpoint]
```

### Cloud Configuration

| Setting | Configuration |
|---|---|
| Platform | Azure Container Apps |
| Region | Japan East |
| Workload profile | Consumption |
| CPU allocation | 0.5 vCPU |
| Memory allocation | 1 GiB |
| Minimum replicas | 0 |
| Maximum replicas | 1 |
| Container registry | GitHub Container Registry |
| Container architecture | Linux AMD64 |
| Target port | 8000 |
| Public access | HTTPS |
| Persistent log storage | Disabled |

The application is configured to scale to zero when idle to reduce resource consumption.

### Run Using Docker

The prebuilt deployment image is publicly available through GitHub Container Registry.

```bash
docker run --rm -p 8000:8000 \
  ghcr.io/avj1174/adaptive-ai-inference:1.0
```

Open:

http://localhost:8000

The published image targets Linux AMD64. ARM64 devices, including Apple Silicon Macs, may require emulation.

### Build the Docker Image Locally

Alternatively, build the image directly from the repository:

```bash
docker build -t adaptive-ai-inference:1.0 .
```

Run the container:

```bash
docker run --rm -p 8000:8000 \
  adaptive-ai-inference:1.0
```

### Continuous Integration

GitHub Actions automatically executes the automated test suite on pushes and pull requests targeting the main branch.

The CI workflow:

1. Checks out the repository.
2. Configures Python.
3. Installs project dependencies.
4. Executes the automated test suite.

A separate manually triggered workflow builds and publishes the CPU-optimized Docker image to GitHub Container Registry.

This separates automated testing from container publishing and avoids unnecessary image builds for documentation-only changes.

The published container image is subsequently deployed to Azure Container Apps.

## Limitations

- Escalated requests execute both models, increasing tail latency.
- Both trained models must remain available in memory.
- Softmax confidence does not guarantee prediction correctness.
- Identical aggregate accuracy does not imply identical individual predictions.
- Performance results are hardware and workload dependent.
- Models are trained on Fashion-MNIST and may not generalize to arbitrary clothing photographs.
- The reported latency improvements exclude preprocessing and network communication.
- Scaling to zero introduces potential cold-start delays.
- The current adaptive inference implementation processes individual images rather than dynamically routed batches.

## Future Improvements

- Hardware-aware CPU/GPU routing
- Batch-size-dependent inference scheduling
- Confidence calibration and entropy-based routing
- Knowledge distillation
- Model quantization
- Tail latency optimization
- Automated cloud deployment pipeline
- Evaluation on larger and more complex datasets
- Load testing and concurrent inference optimization

## Author

**V J Abhijith**

Data Science and Engineering Undergraduate

[GitHub Profile](https://github.com/AVJ1174)
