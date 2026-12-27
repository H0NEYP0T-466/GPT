<h1 align="center">
  <img src="docs/assets/banner.svg" width="100%" alt="GPT — A transformer built from scratch">
</h1>

<p align="center">

  <!-- Core -->
  ![GitHub License](https://img.shields.io/github/license/H0NEYP0T-466/GPT?style=for-the-badge&color=brightgreen)
  ![GitHub Stars](https://img.shields.io/github/stars/H0NEYP0T-466/GPT?style=for-the-badge&color=yellow)
  ![GitHub Forks](https://img.shields.io/github/forks/H0NEYP0T-466/GPT?style=for-the-badge&color=blue)
  ![GitHub Issues](https://img.shields.io/github/issues/H0NEYP0T-466/GPT?style=for-the-badge&color=red)
  ![GitHub Pull Requests](https://img.shields.io/github/issues-pr/H0NEYP0T-466/GPT?style=for-the-badge&color=orange)
  ![Contributions Welcome](https://img.shields.io/badge/Contributions-Welcome-brightgreen?style=for-the-badge)

  <!-- Activity -->
  ![Last Commit](https://img.shields.io/github/last-commit/H0NEYP0T-466/GPT?style=for-the-badge&color=purple)
  ![Commit Activity](https://img.shields.io/github/commit-activity/m/H0NEYP0T-466/GPT?style=for-the-badge&color=teal)
  ![Repo Size](https://img.shields.io/github/repo-size/H0NEYP0T-466/GPT?style=for-the-badge&color=blueviolet)
  ![Code Size](https://img.shields.io/github/languages/code-size/H0NEYP0T-466/GPT?style=for-the-badge&color=indigo)

  <!-- Languages -->
  ![Top Language](https://img.shields.io/github/languages/top/H0NEYP0T-466/GPT?style=for-the-badge&color=critical)
  ![Languages Count](https://img.shields.io/github/languages/count/H0NEYP0T-466/GPT?style=for-the-badge&color=success)

  <!-- Community -->
  ![Discussions](https://img.shields.io/github/discussions/H0NEYP0T-466/GPT?style=for-the-badge&color=blue)
  ![Documentation](https://img.shields.io/badge/Docs-Available-green?style=for-the-badge&logo=readthedocs&logoColor=white)
  ![Open Source Love](https://img.shields.io/badge/Open%20Source-%E2%9D%A4-red?style=for-the-badge)

</p>

A from-scratch implementation of a GPT-style (Generative Pre-trained Transformer) language model, featuring a FastAPI backend for text generation and a React + Vite frontend. Implements bigram, single-head attention, and multi-head attention variants of the transformer architecture, trained on a custom text corpus.

![Architecture Diagram](./architecture/Gemini_Generated_Image_k09xbuk09xbuk09x.png)

---

## 🔗 Links

- **Demo:** [http://localhost:8010/generate](http://localhost:8010/generate) (local backend)
- **Docs:** [CLAUDE.md](./CLAUDE.md) — project architecture & data flow
- **Issues:** [GitHub Issues](https://github.com/H0NEYP0T-466/GPT/issues)
- **Contributing:** [CONTRIBUTING.md](./CONTRIBUTING.md)

---

## 📑 Table of Contents

- [Installation](#-installation)
- [Usage](#-usage)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Dependencies & Packages](#-dependencies--packages)
- [Contributing](#-contributing)
- [License](#-license)
- [Security](#-security)
- [Code of Conduct](#-code-of-conduct)

---

## 🚀 Installation

### Prerequisites

- **Python** 3.10+
- **Node.js** 20+
- **npm** (comes with Node.js)
- **CUDA-capable GPU** (optional, for faster training/inference)

### Backend Setup

```bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

pip install torch fastapi uvicorn numpy pydantic starlette
```

### Frontend Setup

```bash
npm install
```

---

## ⚡ Usage

### Run the Backend (FastAPI + Uvicorn)

```bash
cd backend
venv\Scripts\activate   # Windows
python main.py          # starts on http://localhost:8010 with reload
```

**Generate text:**

```bash
curl "http://localhost:8010/generate?tokens=100"
```

Or open [http://localhost:8010/generate](http://localhost:8010/generate) in a browser.

### Run the Frontend (Vite + React)

```bash
npm run dev        # starts on http://localhost:5173
npm run build      # production build
npm run preview    # serve production build
```

### Train the Model

```bash
cd backend
python training/train.py
```

Trains the multi-head attention model for 2,500 steps with AdamW (lr=3e-4, batch_size=64) and saves the checkpoint to `backend/model/GPT.pt`.

### Run Standalone Inference

```bash
cd backend
python run.py
```

Loads `model/GPT.pt` and prints 1,000 generated tokens to stdout.

---

## ✨ Features

- **Three model variants:** vanilla bigram, single-head self-attention, multi-head self-attention
- **Causal masking** for autoregressive generation
- **Character-level tokenization** with dynamic vocabulary built from the dataset
- **Position embeddings** for attention-based variants
- **FastAPI endpoint** (`/generate`) with CORS enabled
- **CUDA acceleration** with automatic CPU fallback
- **Configurable context window** (256 tokens) and generation temperature
- **React + Vite frontend** ready for integration

---

## 📂 Project Structure

```
GPT/
├── backend/
│   ├── attention/
│   │   ├── multi_head/
│   │   │   └── Multihead_attention.py   # Multi-head self-attention model
│   │   └── single_head/
│   │       └── biModel.py               # Single-head self-attention model
│   ├── config/
│   │   ├── preprocessing.py             # Text cleaning utility
│   │   └── tokenizer.py                 # Character-level encoder/decoder + batching
│   ├── dataset/
│   │   └── input.txt                    # Training corpus (~1.1 MB)
│   ├── model/
│   │   └── GPT.pt                       # Trained model checkpoint
│   ├── module/
│   │   └── bigramModel.py               # Vanilla bigram (no attention)
│   ├── training/
│   │   └── train.py                     # Training loop (AdamW, 2500 steps)
│   ├── main.py                          # FastAPI app with /generate endpoint
│   ├── run.py                           # Standalone inference script
│   └── venv/                            # Python virtual environment
├── src/                                 # React frontend (Vite boilerplate)
│   ├── App.tsx
│   ├── main.tsx
│   └── assets/
├── public/                              # Static frontend assets
├── index.html                           # Vite entry point
├── package.json
├── vite.config.ts
├── tsconfig.json
├── tsconfig.app.json
├── tsconfig.node.json
├── CLAUDE.md                            # Project architecture documentation
└── README.md
```

---

## 🛠 Tech Stack

### Languages

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)

### Frameworks & Libraries

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white)

### Backend / API

![Uvicorn](https://img.shields.io/badge/Uvicorn-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge&logo=pydantic&logoColor=white)
![Starlette](https://img.shields.io/badge/Starlette-1F2937?style=for-the-badge&logo=python&logoColor=white)

### DevOps / CI / Tools

![Node.js](https://img.shields.io/badge/Node.js-339933?style=for-the-badge&logo=node.js&logoColor=white)
![npm](https://img.shields.io/badge/npm-CB3837?style=for-the-badge&logo=npm&logoColor=white)
![Oxlint](https://img.shields.io/badge/Oxlint-EAB308?style=for-the-badge&logo=oxlint&logoColor=black)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)

---

## 📦 Dependencies & Packages

### Runtime Dependencies (Python)

<details>
<summary>Click to expand</summary>

| Package | Version | Description |
|---------|---------|-------------|
| [![PyPI - torch](https://img.shields.io/pypi/v/torch?label=torch&style=for-the-badge)](https://pypi.org/project/torch/) | 2.12.1 | Deep learning framework |
| [![PyPI - fastapi](https://img.shields.io/pypi/v/fastapi?label=fastapi&style=for-the-badge)](https://pypi.org/project/fastapi/) | 0.138.1 | Modern web framework for APIs |
| [![PyPI - uvicorn](https://img.shields.io/pypi/v/uvicorn?label=uvicorn&style=for-the-badge)](https://pypi.org/project/uvicorn/) | 0.49.0 | ASGI server |
| [![PyPI - numpy](https://img.shields.io/pypi/v/numpy?label=numpy&style=for-the-badge)](https://pypi.org/project/numpy/) | 2.4.6 | Numerical computing |
| [![PyPI - pydantic](https://img.shields.io/pypi/v/pydantic?label=pydantic&style=for-the-badge)](https://pypi.org/project/pydantic/) | 2.13.4 | Data validation |
| [![PyPI - starlette](https://img.shields.io/pypi/v/starlette?label=starlette&style=for-the-badge)](https://pypi.org/project/starlette/) | 1.3.1 | ASGI framework (FastAPI dependency) |
| [![PyPI - jinja2](https://img.shields.io/pypi/v/jinja2?label=jinja2&style=for-the-badge)](https://pypi.org/project/jinja2/) | 3.1.6 | Templating engine |
| [![PyPI - annotated-types](https://img.shields.io/pypi/v/annotated-types?label=annotated-types&style=for-the-badge)](https://pypi.org/project/annotated-types/) | 0.7.0 | Type annotation utilities |

</details>

### Runtime Dependencies (Node.js)

<details>
<summary>Click to expand</summary>

| Package | Version | Description |
|---------|---------|-------------|
| [![npm - react](https://img.shields.io/npm/v/react?label=react&style=for-the-badge)](https://www.npmjs.com/package/react) | ^19.2.7 | UI library |
| [![npm - react-dom](https://img.shields.io/npm/v/react-dom?label=react-dom&style=for-the-badge)](https://www.npmjs.com/package/react-dom) | ^19.2.7 | React DOM renderer |

</details>

### Dev / Build / Test Dependencies (Node.js)

<details>
<summary>Click to expand</summary>

| Package | Version | Description |
|---------|---------|-------------|
| [![npm - vite](https://img.shields.io/npm/v/vite?label=vite&style=for-the-badge)](https://www.npmjs.com/package/vite) | ^8.1.0 | Build tool & dev server |
| [![npm - typescript](https://img.shields.io/npm/v/typescript?label=typescript&style=for-the-badge)](https://www.npmjs.com/package/typescript) | ~6.0.2 | Type-safe JavaScript |
| [![npm - @vitejs/plugin-react](https://img.shields.io/npm/v/@vitejs/plugin-react?label=%40vitejs%2Fplugin-react&style=for-the-badge)](https://www.npmjs.com/package/@vitejs/plugin-react) | ^6.0.2 | Vite React plugin |
| [![npm - oxlint](https://img.shields.io/npm/v/oxlint?label=oxlint&style=for-the-badge)](https://www.npmjs.com/package/oxlint) | ^1.69.0 | Linter |
| [![npm - @types/react](https://img.shields.io/npm/v/@types/react?label=%40types%2Freact&style=for-the-badge)](https://www.npmjs.com/package/@types/react) | ^19.2.17 | React type definitions |
| [![npm - @types/react-dom](https://img.shields.io/npm/v/@types/react-dom?label=%40types%2Freact-dom&style=for-the-badge)](https://www.npmjs.com/package/@types/react-dom) | ^19.2.3 | React DOM type definitions |
| [![npm - @types/node](https://img.shields.io/npm/v/@types/node?label=%40types%2Fnode&style=for-the-badge)](https://www.npmjs.com/package/@types/node) | ^24.13.2 | Node.js type definitions |

</details>

---

## 🤝 Contributing

We welcome contributions! Please read our [Contributing Guide](./CONTRIBUTING.md) for details on how to submit pull requests, report issues, and follow our code of conduct.

---

## 📜 License

This project is licensed under the MIT License — see the [LICENSE](./LICENSE) file for details.

---

## 🛡 Security

Please review our [Security Policy](./SECURITY.md) for information on reporting vulnerabilities and our responsible disclosure process.

---

## 📏 Code of Conduct

This project adheres to the [Contributor Covenant Code of Conduct](./CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code.

---

<p align="center">Made with ❤ by <a href="https://github.com/H0NEYP0T-466">H0NEYP0T-466</a></p>
