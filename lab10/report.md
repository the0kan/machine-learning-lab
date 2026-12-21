# Lab 10 · Deployment and MLOps

Okan Ozkan · 79841 · Machine Learning CYI5SE039CY

**The classifier identified 930 of 1,000 fixed images correctly.** The 93.00% regression result clears the 90.29% floor. At ten concurrent users the service sustained 1,241 requests per second. Increasing concurrency to 100 lowered throughput and raised p99 latency to 180 ms.

[Passing CI](https://github.com/the0kan/machine-learning-lab/actions/runs/50706054516) · [Deliberate failure](https://github.com/the0kan/machine-learning-lab/actions/runs/50706066681) · [Docker API screenshot](results/docker_api.png) · [Drift log](results/drift.jsonl) · [Individual prototype](https://the0kan.github.io/machine-learning-lab/)

## Model and service contract

I chose the [Lab 8 FP32 TeacherCNN](../lab08/artifacts/baseline.pt) for direct comparison with Lab 9. FastAPI loads its state once per worker at startup, sets evaluation mode and runs inference with one PyTorch CPU thread. GET `/health` returns the ready status and model. POST `/predict` accepts a JSON object with one field, `image`, containing 28 rows of 28 finite grayscale values in [0, 1]. The server converts to float32, inserts batch and channel axes and applies the training transform (x − 0.286) / 0.353. Invalid shapes, nonnumeric pixels and out-of-range values return HTTP 400 with a location and reason.

The response contains ten softmax probabilities in Fashion-MNIST order. The indices represent T-shirt/top, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag and ankle boot. The [service](src/app.py) logs each request in `lab10/logs/requests.jsonl`. Each entry includes UTC time, SHA-256 of the body, route, HTTP status, predicted index, confidence, elapsed milliseconds and mean intensity for valid images. Health and invalid requests have null predictions. [Example log](results/requests_sample.jsonl)

## Regression and CI

The [Lab 8 comparison](../lab08/results/variant_comparison.csv) gives 0.9229 on 10,000 test images. The acceptance floor is 0.9229 − 0.02 = 0.9029. The first 1,000 official test images are fixed by IDX order. The smaller sample explains why the observed result can differ from the full evaluation. [Fixture builder](src/fixtures.py) uses the first 1,000 training images separately for drift monitoring. Data from [Fashion-MNIST, Zalando Research](https://github.com/zalandoresearch/fashion-mnist) is available under the MIT licence.

[13 pytest checks](tests/test_service.py) exercise preprocessing, startup model reuse, the HTTP contract, malformed data, logging, drift and accuracy. The [workflow](../.github/workflows/lab10.yml) installs dependencies and runs them on every push. The demonstration branch intentionally expected HTTP 503 for a healthy API. GitHub reported 200, with one failure and 13 passes. The failing assertion stays on that branch.

| Successful push to main | Deliberate failure on lab10-regression-demo |
|---|---|
| ![Passing GitHub Actions run](results/passing.png) | ![Failed GitHub Actions run](results/intentional_failure.png) |

## End-to-end load test

The native Uvicorn process and Locust 2.28.0 ran on the same Apple M4 Pro over loopback. Each run lasted 18 seconds with a spawn rate of 100 users/s and a statistics reset after ramp-up. Each virtual user issued one request at a time with no think time. Payloads cycled through the same 1,000 images. Short runs and competition for CPU between client and server limit capacity estimates.

| Concurrent users | Completed | Failures | Requests/s | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|---:|---:|---:|
| [Offline, Lab 9](../lab09/results/latency_summary.json) | 100 | — | — | 0.408 | 0.784 | 1.460 |
| 1 | 9,808 | 0 | 559.21 | 2 | 2 | 2 |
| 10 | 21,834 | 0 | 1,241.01 | 8 | 10 | 14 |
| 50 | 20,565 | 0 | 1,163.67 | 39 | 64 | 81 |
| 100 | 18,572 | 0 | 1,052.05 | 88 | 120 | 180 |

![Latency by concurrency](results/latency.png)

The [final Locust summaries](results/locust_final.txt) give rounded percentiles. The periodic CSV snapshots end slightly earlier. The first run included a 1,715 ms maximum, outside p99. Lab 9 timed a warmed forward pass. HTTP adds body parsing, validation, logging, scheduling and serialization. At one user the median is about 4.9 times the offline median. At 100 users the rising tail and declining throughput suggest queueing. Ten users gave the best throughput among the four tested settings.

## Monitoring and retraining

A two-sample Kolmogorov–Smirnov test compares the mean pixel intensity of each of the latest 1,000 successful predictions with the training reference. The [simulation](src/simulate.py) submitted the same test images twice to the real API. It added 0.25 to the second batch and clipped pixels to [0, 1].

| Window | KS statistic | p-value | Decision at p < 0.01 |
|---|---:|---:|---|
| Original | 0.043 | 0.314 | OK |
| Shifted | 0.668 | 6.14 × 10⁻²¹² | DRIFT_ALERT |

Run the monitor daily on fresh traffic. If fewer than 1,000 new predictions are available, record insufficient data. Trigger a retraining review after three consecutive daily drift alerts or a relative accuracy drop greater than 5% against 92.29% on newly labelled traffic (below 87.6755%). Check data quality, train a candidate on reviewed labels, rerun regression and load checks, and retain the previous artifact for rollback. A brightness change alone cannot establish accuracy loss.

**Two sources of hidden technical debt**

1. Training and serving duplicate the normalization constants. A future training change could silently affect predictions. Bundle the transform with each model version and check a fixed input against the training pipeline.
2. Mean intensity can miss changes in shapes or class proportions at constant brightness. Track per-class shares and feature distributions alongside delayed ground truth to detect blind spots.

## Reproduction

Run from the repository root with Python 3.11 in a virtual environment.

```sh
python -m pip install -r lab10/requirements.txt locust==2.28.0 matplotlib==3.9.0
python -m pytest -qs lab10/tests
python -m uvicorn lab10.src.app:app --port 8810 --no-access-log
```

Open [the API console](http://127.0.0.1:8810/docs). In a second terminal with the same environment, run the load test, then simulate drift while the API is otherwise idle.

```sh
sh lab10/load.sh
python -m lab10.src.simulate
python -m lab10.src.monitor
python -m lab10.src.plot
```

The optional Docker image runs as a non-root user and checks its own health. [Container test output](results/docker_test.txt) records 13 passing tests. The [first test image](fixtures/example.json) is an ankle boot. The [Docker response](results/example_response.json) assigned class 9 a probability of 0.9990.

```sh
docker build -f lab10/Dockerfile -t okan-lab10 .
docker run -d --rm -p 127.0.0.1:8811:8000 okan-lab10
curl -H "Content-Type: application/json" --data-binary @lab10/fixtures/example.json http://127.0.0.1:8811/predict
```

## Individual project milestone

[HearSafe](https://the0kan.github.io/machine-learning-lab/) runs a separate audio classifier in the browser. The [project report](../project/report/HearSafe_Final_Report.md) covers the dataset, validation, optimisation and limitations. The Fashion-MNIST API runs locally or in Docker.
