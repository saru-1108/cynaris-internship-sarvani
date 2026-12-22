# W1D2 – Evidently AI Codebase Exploration

## 1. Project Overview
Evidently is an open-source Python tool used to evaluate, test, and monitor data and machine learning models.

## 2. Main Folder Structure
- src/evidently/ – Main Python source package.
- src/evidently/metrics/ – Metric modules for data quality, classification, regression, embeddings, and dataset statistics.
- src/evidently/core/ – Core functionality, including reports, datasets, and serialization.
- src/evidently/ui/ – Dashboard UI, service, storage, and workspace.
- src/evidently/cli/ – Command-line interface.
- tests/ – Project tests.
- examples/ – Example projects and usage.
- docs and api-reference/ – Documentation resources.

## 3. Important Python Modules
1. metrics/ – Contains different ML and data monitoring metric modules.
2. core/ – Contains core report and dataset functionality.
3. cli/main.py – Defines the main command-line application.

## 4. Main Entry Point
The CLI application is created in src/evidently/cli/main.py using Typer.

The pyproject.toml file defines:
evidently = "evidently.cli:app"

This connects the terminal command "evidently" to the CLI application.

## 5. Configuration
The main project configuration file is pyproject.toml.

It contains:
- Project name and description.
- Supported Python versions.
- Project dependencies.
- Optional dependencies.
- CLI entry point.
- Build and testing configuration.

Python requirement: 3.10 or above.
Python 3.12 is supported.

## 6. Summary
The project uses a structured Python package. The metrics folder handles monitoring metrics, core contains shared functionality, ui supports the dashboard, and cli provides terminal commands.
