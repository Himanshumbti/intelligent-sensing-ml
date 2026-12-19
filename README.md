# Intelligent Sensing ML — a reproducible fault-classification benchmark

An AI-assisted portfolio prototype for investigating robust machine learning in instrumentation and control systems. Created as a new learning project for Himanshu Mahala; it is not part of the IIT Delhi fellowship or a previously published study.

## Research question

Can frequency-domain features and training-only noise augmentation improve classification of sensor faults on previously unseen simulated devices?

The benchmark generates two synchronized 128 Hz sensor channels, with independent per-device gain, bias and nominal frequency. Each two-second window belongs to one of four categories: normal operation, sensor bias, oscillation or signal dropout. These are deliberately simplified simulated conditions, **not measured physical or industrial data**.

## Reproduce

Python 3.10+ is recommended.

    python -m venv .venv
    pip install -r requirements.txt
    python -m unittest -v
    python experiment.py

The experiment writes the complete metrics and a visualization into `results/`. On a typical CPU it may take roughly a minute.

## Experimental design

- 48 simulated device identities, 64 windows each; 36 training devices and 12 held-out devices (2,304 and 768 windows).
- A fixed, group-aware split prevents windows from the same device appearing in both sets.
- Three baselines: logistic regression using time-domain features, logistic regression using time and FFT features, and random forest using the same combined features.
- A fourth model adds training-only noise augmentation at 1.5x, 2x and 3x nominal noise. The augmented windows are never drawn from holdout devices.
- A separate stress set contains 12 new device identities at 2.5x nominal noise.
- Macro F1 treats each class equally. This demonstration uses one fixed split, not repeated cross-validation; the results are exploratory and not an independent validation of a final model.

## Results

Measured by running the included Python code:

| Model | Held-out macro F1 | Higher-noise macro F1 |
|---|---:|---:|
| Logistic regression, time features | 0.966 | 0.391 |
| Logistic regression, time + FFT | 0.980 | 0.402 |
| Random forest, time + FFT | 0.948 | 0.325 |
| Logistic regression, time + FFT + noise augmentation | 0.980 | 0.943 |

![Benchmark results](results/benchmark.png)

Adding FFT features modestly improved the baseline on the nominal holdout; however all non-augmented models generalized poorly to the higher noise level. Training on several noise conditions substantially improved robustness on this synthetic stress set. This is a concrete demonstration of domain shift and training augmentation, not evidence that the method will generalize to operational sensor data.

## Future work

- Use public or real multi-sensor measurements, carefully tracking provenance and permissions.
- Repeat device-level splits and report uncertainty intervals.
- Evaluate fault severity, changing operating conditions, and overlapping faults.
- Compare temporal neural networks and calibration methods.
- Measure inference latency for embedded or edge deployment.

## Files

- `experiment.py`: deterministic simulator, feature extraction, evaluation and plot generation.
- `test_experiment.py`: reproducibility, feature validity and split-isolation tests.
- `results/metrics.json`: machine-readable measured results.
- `results/benchmark.png`: benchmark visualization.
- `requirements.txt`: Python dependencies.

## Disclosure

This is a new AI-assisted learning/portfolio prototype. It should be studied, rerun, and extended before it is presented in an interview. No claims of independent authorship, prior research achievement, publication, or real-world validation are made.
