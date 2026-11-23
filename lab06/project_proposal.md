# Individual Project Proposal: Compact Mobile Clothing Classifier

**Student:** Okan Ozkan<br>
**Student ID:** 79841<br>
**Approval status:** Pending instructor approval

## Problem

The project will build a compact image classifier that assigns a grayscale clothing image to one of ten Fashion-MNIST categories, including shirts, trousers, shoes, bags, and coats. The intended use is local inference on a mobile or edge CPU where network access may be unavailable and both model storage and response time are limited.

## Dataset and evaluation

The project will use Fashion-MNIST, which contains 60,000 training images and 10,000 test images. The original training set will be divided reproducibly into 55,000 training samples and 5,000 validation samples using seed 42. The official test set will remain separate until final evaluation. Images will be normalized with the same mean and standard deviation used in Labs 3 and 6.

The main quality metric will be test accuracy. The target is at least **90% test accuracy** while satisfying the deployment constraints below. Validation loss and accuracy will be used for model selection. Model size and median single-image CPU latency will be reported alongside accuracy so that a larger but impractical model is not selected only for a small accuracy gain.

## Baseline model

The starting point will be the two-convolution CNN from Lab 3. It has 20,490 trainable parameters and previously achieved 89.82% test accuracy. Its small parameter count and image-specific inductive bias make it a suitable baseline for an edge classifier. Training will use the reproducible YAML and MLflow pipeline developed in Lab 6.

## Deployment constraints

The exported model must meet both of these limits on the reference CPU environment:

- median batch-one inference latency no greater than **50 ms** after warm-up;
- serialized model size no greater than **5 MB**.

Measurements will include the Python, PyTorch, operating-system, and processor versions. Latency will be measured with repeated timed inference inside `torch.inference_mode()` after warm-up calls.

## Planned optimization

The primary optimization will be **post-training quantization**. A quantized model will be compared with the floating-point baseline using model size, CPU latency, and test accuracy. If the selected convolution operations are not supported effectively by the available quantization backend, structured channel pruning will be evaluated as the fallback. Any pruning experiment will include short fine-tuning before final measurement.

## Success criteria

The project succeeds if the final model reaches at least 90% test accuracy, remains within 1 percentage point of the best validated floating-point model after optimization, stays below 5 MB, and produces a median batch-one CPU latency below 50 ms. The final submission will include the training configuration, MLflow runs, saved model, latency and size measurements, and a short model card describing limitations.
