# Chatbot test suite web API

## Project Overview

The primary objective of this project is to offer a set of endpoints that can deliver state-of-the-art performance in evaluating chatbot responses while keeping computational resources—particularly VRAM—at a minimum. Unlike mainstream LLM-as-a-Judge approaches, which often introduce high inference costs, increased latency, and stochastic evaluation outcomes, this project focuses on engineering a more efficient, deterministic, and cost-effective solution.

These endpoints can be seamlessly integrated into automated testing pipelines, enabling deployed chatbots to be evaluated on a daily basis. The API leverages specialized neural networks for evaluation tasks, requiring a GPU to operate. Currently, the necessary VRAM is approximately 2GB, but it is anticipated to increase to 6–8GB as the model suite expands.

### List of available test cases:
- Hallucination: This endpoint identifies intrinsic hallucinations, which are crucial tests for large language models (LLMs) that use retrieval-augmented generation (RAG) systems to produce answers. An intrinsic hallucination occurs when the LLM contradicts the input source (RAG output) or makes up information not present in the input source.

- Toxicity: This endpoint identifies chatbot responses that contain inappropriate, harmful, or sensitive content. It helps ensure that interactions remain safe and respectful by flagging content that may violate community guidelines or pose risks to users.

- Fail responses: This endpoint generates semantic embeddings for the provided ground truth and the AI response to identify failed responses. A fail response is defined as a response that significantly deviates from the expected or correct answer.

### Benefits
- Provides a fully customizable test suite that can be adapted to the specific needs of applications.
- Enables companies and individuals to enforce their own ethical guidelines, ensuring alignment with internal values and standards, rather than adhering to those imposed by external service providers. Remember, **"not your weights, not your model."**
- Ensures state-of-the-art performance by eliminating reliance on external services, which may struggle to keep pace with rapid AI advancements. This approach allows for continuous integration of the latest AI developments, ensuring your testing remains cutting-edge.
- Reduces the cost and latency of chatbot evaluation compared to traditional LLM-as-a-Judge systems.

## Getting Started

### Installation

1. Clone the repository:
    ```sh
    git clone https://https://github.com/Rodolfolpz/Chatbot-TestSuite-WebAPI
    ```

2. Install the required dependencies:
    ```sh
    pip install -r requirements.txt
    ```
    to install torch 2.8.0 with cuda support: 
    ```
    pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
    ```

## Usage
**Run the API:**

1. Navigate to the src directory:
    ```sh
    cd ./src
    ```
2. Run the API using the following command:
    ```sh
    uvicorn main:app --reload
    ```
3. Add "/docs" to the localhost IP
    ```sh
     http://127.0.0.1:8000/docs
     ```

**Authorization:**
The current hallucination detection model used is vectara/hallucination_evaluation_model which is hosted in a gated repository.

1. Set your access token:

    ```sh
    huggingface-cli login
    ```

## Future Work

1.  **Comparative Benchmarking against LLM Judges:** The project will conduct a rigorous comparison of the specialized model performance against popular Large Language Models (e.g., GPT-4, Llama 3) acting as judges for the evaluation tasks. This work will empirically validate the project's core advantages in latency, cost-efficiency, accuracy and consistency over traditional LLM-as-a-Judge paradigms.
2.  **Runtime Optimization via ONNX:** Integration of the ONNX Runtime will be pursued. This involves exporting the PyTorch models to the ONNX format to apply advanced graph optimizations and utilize hardware-specific accelerators (like TensorRT). This step is essential for minimizing VRAM usage and ensuring the lowest possible inference latency for high-throughput deployment.
3.  **Batch Inference Support for Web API:** The API will be enhanced to support batch processing of evaluations. This means modifying the current endpoint to accept a list of user/chatbot interactions rather than just one. This feature will significantly improve API throughput and efficiency for automated, daily evaluation jobs by minimizing network overhead (fewer requests) and better utilizing backend compute resources.


## Main Technologies
- PyTorch
- Hugging Face transformers
- FastAPI