# Adaptive AI Inference Engine

**Confidence-based dynamic model routing for efficient neural network inference.**

An adaptive inference system that dynamically selects between lightweight and heavyweight convolutional neural networks to reduce computational overhead while maintaining classification accuracy.

## Key Results

| Metric | Result |
|---|---:|
| Mean inference latency reduction | 46.75% |
| Inference speedup | 1.88x |
| Test classification accuracy | 89.96% |
| Observed accuracy loss | 0.00 percentage points |
| Heavyweight executions avoided | 83.37% |
| Automated tests passed | 8/8 |

Benchmarked on an Apple M3 Pro CPU using 10,000 Fashion-MNIST test images across three repeated benchmark runs.

## Problem Statement

Computationally expensive neural networks are often executed for every prediction, even when a smaller model could correctly classify simpler inputs.

This project investigates whether confidence-based model routing can reduce average inference latency without significantly sacrificing classification accuracy.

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

### Heavyweight CNN

- Two convolutional layers with 32 and 64 filters
- ReLU activations
- Max pooling
- Fully connected hidden layer with 128 neurons
- Final classification layer

Both models were trained using PyTorch, Adam optimization and cross-entropy loss.

## Dataset

Fashion-MNIST consists of 70,000 grayscale clothing images across 10 classes.

| Split | Number of images |
|---|---:|
| Training | 50,000 |
| Validation | 10,000 |
| Testing | 10,000 |

Both models were trained on the same training split. The validation split was used to select the routing threshold, while the test split was reserved for final evaluation.

## Confidence-Based Routing

The maximum softmax probability of the lightweight model is used as the routing score.

The system accepts the lightweight prediction when its confidence meets the selected threshold. Otherwise, the heavyweight model is executed.

### Threshold Optimization

Multiple confidence thresholds were evaluated on the validation dataset.

The optimization objective was to minimize mean inference latency while maintaining accuracy within 0.5 percentage points of the heavyweight model.

The selected threshold was **0.70**.

## Experimental Results

### Classification Accuracy

![Accuracy comparison](results/graphs/accuracy_comparison.png)

### Inference Latency

![Latency comparison](results/graphs/latency_comparison.png)

| Model | Test accuracy | Mean latency | Median latency | P95 latency |
|---|---:|---:|---:|---:|
| Lightweight | 88.01% | 0.0582 ms | 0.0549 ms | 0.0710 ms |
| Heavyweight | 89.96% | 0.1670 ms | 0.1662 ms | 0.1943 ms |
| Adaptive | 89.96% | 0.0889 ms | 0.0591 ms | 0.2403 ms |

### Routing Distribution

![Routing distribution](results/graphs/routing_distribution.png)

Of the 10,000 test images:

- 8,337 were handled exclusively by the lightweight model.
- 1,663 required heavyweight model execution.

The adaptive system matched the heavyweight model's aggregate test accuracy while reducing average inference latency by 46.75%.

## Benchmarking Methodology

- Apple M3 Pro CPU
- Single-image inference
- 10,000 held-out test images
- Three repeated benchmark runs
- Rotating model execution order
- Warm-up iterations before measurement
- Gradient tracking disabled during inference
- Confidence computation included in the comparison

Latency measurements exclude image loading, preprocessing and HTTP communication.

Raw experimental results are available in the `results/` directory.

## Technology Stack

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- FastAPI
- Uvicorn
- HTML, CSS and JavaScript
- Pytest
- Git and GitHub

## Repository Structure

```text
adaptive-ai-inference/
├── app/
│   ├── main.py
│   └── static/
│       └── index.html
├── checkpoints/
│   ├── small_model.pth
│   └── large_model.pth
├── notebooks/
├── results/
│   ├── graphs/
│   ├── benchmark_runs.json
│   ├── benchmark_summary.json
│   └── benchmark_summary.csv
├── src/
│   ├── models.py
│   ├── inference.py
│   ├── benchmark.py
│   └── visualize.py
├── tests/
│   ├── test_api.py
│   └── test_inference.py
├── requirements.txt
├── sample.png
└── README.md
```

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/AVJ1174/adaptive-ai-inference.git
cd adaptive-ai-inference
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The project was developed using Python 3.13.7 on macOS. Dependency compatibility on other platforms has not yet been verified.

Pretrained model checkpoints are included in the repository. Retraining is not required.

### Start the Application

```bash
uvicorn app.main:app --reload
```

Open the web interface:

http://127.0.0.1:8000

Upload the included `sample.png`, adjust the confidence threshold and execute adaptive inference.

### REST API

Interactive API documentation:

http://127.0.0.1:8000/docs

Prediction endpoint:

```bash
curl -X POST \
  "http://127.0.0.1:8000/predict?threshold=0.70" \
  -F "file=@sample.png"
```

The response includes the predicted class, prediction confidence, lightweight model confidence, selected model, threshold and inference latency.

### Reproduce Benchmarks

```bash
python -m src.benchmark
```

Generate experimental graphs:

```bash
python -m src.visualize
```

### Run Automated Tests

```bash
python -m pytest tests/ -v
```

The test suite covers model output dimensions, routing decisions, prediction validity, API functionality and invalid input handling.

## Limitations

- Escalated requests execute both models, increasing tail latency.
- Both trained models must remain available in memory.
- Softmax confidence does not guarantee prediction correctness.
- Identical aggregate accuracy does not imply identical individual predictions.
- Performance results are hardware and workload dependent.
- Models are trained on Fashion-MNIST and may not generalize to arbitrary clothing photographs.

## Future Improvements

- Hardware-aware CPU/GPU routing
- Batch-size-dependent inference scheduling
- Confidence calibration and entropy-based routing
- Knowledge distillation
- Model quantization
- Continuous integration
- Docker containerization and cloud deployment

## Author

**V J Abhijith**

Data Science and Engineering Undergraduate

[GitHub Profile](https://github.com/AVJ1174)