import time
import torch
import json
import csv
import numpy as np

from pathlib import Path
from torchvision import datasets, transforms

from .inference import load_models, adaptive_inference


PROJECT_ROOT = Path(__file__).resolve().parent.parent

THRESHOLD = 0.70


@torch.inference_mode()
def benchmark(model_type, dataset, small_model, large_model):

    correct = 0
    large_count = 0
    latencies = []

    # Warm-up
    image, _ = dataset[0]
    image = image.unsqueeze(0)

    for _ in range(30):
        small_model(image)
        large_model(image)

        adaptive_inference(
            image, small_model, large_model, threshold=0.0
        )

        adaptive_inference(
            image, small_model, large_model, threshold=1.0
        )

    # Benchmark
    for image, label in dataset:

        image = image.unsqueeze(0)

        start = time.perf_counter()

        if model_type == "adaptive":

            result = adaptive_inference(
                image,
                small_model,
                large_model,
                threshold=THRESHOLD
            )

            prediction = result["prediction"]

            used_large = result["model_used"] == "Heavyweight"

        else:

            model = (
                small_model if model_type == "small"
                else large_model
            )

            output = model(image)

            probabilities = torch.softmax(output, dim=1)

            confidence, prediction = torch.max(
                probabilities, dim=1
            )

            prediction = prediction.item()
            confidence = confidence.item()

            used_large = model_type == "large"

        end = time.perf_counter()

        latencies.append((end - start) * 1000)

        correct += int(prediction == label)
        large_count += int(used_large)

    return {
        "accuracy": correct / len(dataset),
        "mean_latency": float(np.mean(latencies)),
        "median_latency": float(np.median(latencies)),
        "p95_latency": float(np.percentile(latencies, 95)),
        "escalation_rate": large_count / len(dataset)
    }


def main():

    small_model, large_model = load_models(device="cpu")

    test_dataset = datasets.FashionMNIST(
        root=str(PROJECT_ROOT / "data"),
        train=False,
        download=True,
        transform=transforms.ToTensor()
    )

    all_results = {
        "small": [],
        "large": [],
        "adaptive": []
    }

    # Repeat with different execution orders
    orders = [
        ["small", "large", "adaptive"],
        ["large", "adaptive", "small"],
        ["adaptive", "small", "large"]
    ]

    for run, order in enumerate(orders, start=1):

        print(f"\nBenchmark run {run}/3")

        for model_type in order:

            result = benchmark(
                model_type,
                test_dataset,
                small_model,
                large_model
            )

            all_results[model_type].append(result)

            print(model_type, result)

    print("\nFINAL AVERAGED RESULTS")

    averages = {}

    for model_type, results in all_results.items():

        averages[model_type] = {
            key: float(np.mean([r[key] for r in results]))
            for key in results[0]
        }

        print(model_type, averages[model_type])

    large = averages["large"]
    adaptive = averages["adaptive"]

    print("\nPERFORMANCE IMPROVEMENTS")

    print(
        f"Accuracy drop: "
        f"{(large['accuracy'] - adaptive['accuracy'])*100:.2f} pp"
    )

    print(
        f"Latency reduction: "
        f"{(1 - adaptive['mean_latency']/large['mean_latency'])*100:.2f}%"
    )

    print(
        f"Speedup: "
        f"{large['mean_latency']/adaptive['mean_latency']:.2f}x"
    )

    print(
        f"Heavyweight executions avoided: "
        f"{(1-adaptive['escalation_rate'])*100:.2f}%"
    )
        # Save experimental results
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    # Save all individual benchmark runs
    with open(results_dir / "benchmark_runs.json", "w") as f:
        json.dump(all_results, f, indent=4)

    # Save averaged results
    with open(results_dir / "benchmark_summary.json", "w") as f:
        json.dump(averages, f, indent=4)

    # Save results in CSV format
    with open(
        results_dir / "benchmark_summary.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "model",
            "accuracy",
            "mean_latency",
            "median_latency",
            "p95_latency",
            "escalation_rate"
        ])

        for model_type, result in averages.items():

            writer.writerow([
                model_type,
                result["accuracy"],
                result["mean_latency"],
                result["median_latency"],
                result["p95_latency"],
                result["escalation_rate"]
            ])

    print("\nResults saved to:", results_dir)


if __name__ == "__main__":
    main()