# Polimorphism in ML (polimorphism_ml)

A Rust demonstration of polymorphism patterns applied to simple machine learning models, featuring:

- **Static Polymorphism** via traits and generics (e.g., the `Train` and `Predict` traits).
- **Dynamic Polymorphism** with trait objects (`Box<dyn Model>`), enabling runtime selection of model types.
- **Deref-based Polymorphism** through wrapper types (`DatasetWrapper`, `ModelWrapper`) to streamline method calls.
- **Coercion Polymorphism** using `&dyn Model` and `&mut dyn Model` for flexible API boundaries.
- **Factory Pattern** using an `enum ModelType` to instantiate models by configuration.

---

## Table of Contents
1. [Overview](#overview)
2. [Features](#features)
3. [Prerequisites](#prerequisites)
4. [Getting Started](#getting-started)
5. [Code Structure](#code-structure)
6. [Usage](#usage)
7. [Polymorphism Patterns](#polymorphism-patterns)
8. [Extending the Project](#extending-the-project)
9. [Frontend Demo (optional)](#frontend-demo-optional)
10. [Contributing](#contributing)
11. [License](#license)

---

## Overview

This project illustrates how Rust's powerful trait system enables various forms of polymorphism in the context of simple ML workflows. It implements three example model types:

- **Decision Tree** (returns per-feature means)
- **Neural Network** (mocked forward/backward via `ndarray`)
- **Random Forest** (ensemble of decision trees)

A generic training function, dynamic dispatch, wrapper types, and a factory enum demonstrate real-world design patterns in Rust.

## Features

- **Trait-Based Design**: `Model`, `Train`, `Predict`, and `OptimizerTrait` define clear interfaces.
- **Static vs Dynamic Dispatch**: Compare `fn train_static<T: Train>(...)` vs `Box<dyn Model>` usage.
- **Wrapper Types**: `DatasetWrapper<D>` and `ModelWrapper<M>` implement `Deref` to avoid boilerplate.
- **Optimizer Implementations**: `GradientDescentOptimizer` and `AdamOptimizer` as trait objects.
- **Factory Pattern**: Instantiate models at runtime from `ModelType` enum.
- **Demonstration CLI**: `main.rs` runs through all patterns with sample data and prints results.

## Prerequisites

- **Rust** (>= 1.60) and Cargo
- **Optional Frontend**: Node.js (>= 16) and npm/PNPM if using the Next.js demo

## Getting Started

```bash
# Clone the repository
git clone https://github.com/nicktretyakov/polimorphism_ml.git
cd polimorphism_ml

# Build the Rust project
cargo build --release
```

## Code Structure

```text
polimorphism_ml/
├── Cargo.toml           # Dependencies (ndarray)
├── src/
│   └── main.rs          # All logic: traits, models, wrappers, CLI demo
└── front/               # (Optional) Next.js demo scaffold
```

## Usage

Run the compiled binary to see polymorphism patterns in action:

```bash
cargo run --release
```

The program will:

1. Create a sample dataset (`SimpleDataset`).
2. Train and predict with each model type via:
   - Direct method calls (`.fit`, `.train`, `.predict`).
   - Generic functions (`train_model`, `make_predictions`).
   - Dynamic dispatch through `Box<dyn Model>`.
   - Deref wrapper usage.
   - Coercion via `&dyn Model` and `&mut dyn Model`.
3. Demonstrate optimizer usage and factory-based instantiation.
4. Print results and internal state transitions to stdout.

## Polymorphism Patterns

- **Static Polymorphism**: Generic functions bound by trait (e.g., `Train`) resolved at compile time.
- **Dynamic Polymorphism**: Trait objects (`dyn Model`) chosen at runtime.
- **Deref Polymorphism**: Wrapper types implement `Deref` to delegate calls smoothly.
- **Coercion**: Rust auto-coerces concrete references to trait object references.
- **Factory**: `create_model(ModelType)` returns boxed trait object based on enum variant.

## Extending the Project

- **Add New Models**: Implement the `Model`, `Train`, and `Predict` traits for new types.
- **Integrate Real ML**: Replace mock implementations with actual training loops (e.g., via `tch` or `ndarray’s` BLAS).
- **Modularize**: Split each model and trait into separate modules/files.
- **Configuration**: Use `clap` or `structopt` to parse model parameters from CLI.

## Frontend Demo (optional)

A default Next.js scaffold lives in `front/` for embedding a web UI:

```bash
cd front
npm install    # or pnpm install
npm run dev    # or pnpm dev
```

Navigate to `http://localhost:3000` to view (empty) starter UI—customize as desired to visualize training logs or metrics.

## Contributing

Contributions and enhancements are welcome:

1. Fork the repo and create a feature branch.
2. Implement features or fixes and add tests.
3. Submit a pull request with a clear description.

Please adhere to Rust 2021 edition idioms and update this README for new patterns.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

