# PyTorch vs. TensorFlow

[Read the article](https://iglakov.ru/blog/pytorch-vs-tensorflow/) · [Inspect all six timings](results.json) · [Compare the loops](benchmark.py)

One handwritten-digit classifier, two frameworks, three ways to run a training step. How much does graph tracing change the result?

| CPU training loop | Median for 20 epochs | Correct out of 360 |
| --- | ---: | ---: |
| PyTorch eager | 36.9 ms | 335 |
| TensorFlow with Keras, eager | 830.2 ms | 335 |
| TensorFlow with Keras, tf.function | 57.8 ms | 335 |

All three predicted the same labels. Times are local to an Apple M3 running macOS with Python 3.13.3. Tiny matrix operations make the cost of calling framework code especially visible. This experiment measures the specific loops below. GPU throughput, compilation costs, inference and production serving require separate tests.

## Run locally

Using Python 3.13 on macOS or Linux, start in the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python benchmark.py
```

The script uses the [digits dataset bundled with scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) and replaces `results.json` with the measurements from your machine.

## What stays fixed

- Flatten each 8 × 8 image, scale the pixels by 1/16, then use a stratified split of 1,437 training images and 360 test images with seed 42.
- Use the same initial NumPy weights, zero biases, 32 ReLU units and 10 logits. PyTorch stores the two weight matrices transposed. The script checks the initial outputs.
- Minimize mean cross-entropy with SGD, learning rate 0.1 and no momentum. Each run sees the same sequence of 460 batches, including short batches at the end of each epoch.
- Limit intra-op and inter-op parallelism to one thread. Use CPU float32, warm each path and rotate execution order over six runs. Time the training updates with prebuilt tensors. Startup, model creation, graph tracing and evaluation are excluded.
- For the additional TensorFlow test, trace the same step with a variable batch dimension. Reset the weights and SGD iteration counter after tracing. Both PyTorch and the first TensorFlow loop run eagerly.

The PyTorch and TensorFlow versions are pinned for reproducibility. Try changing the hidden width and batch size together, and keep the new results separate from the reference run.
