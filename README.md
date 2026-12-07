# MLOps-Labs-1-to-3

[![CICD](https://github.com/abellerin/MLOps-Labs-1-to-3/actions/workflows/CICD.yml/badge.svg)](https://github.com/abellerin/MLOps-Labs-1-to-3/actions/workflows/CICD.yml)

End-to-end MLOps project featuring modular image processing and classification (`mylib`), a Click CLI (`cli`), a FastAPI REST service (`api`), a Gradio frontend (`gui`), containerized deployment on Modal, and experiment tracking + ONNX inference.

## Quickstart

```bash
make all       # Install dependencies, format, lint, and run tests (>90% coverage)
make run-api   # Launch FastAPI server at http://localhost:8000