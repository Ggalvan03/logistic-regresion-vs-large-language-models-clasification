# Sentiment Analysis: Logistic Regression vs Large Language Models

This project implements and compares two approaches for sentiment analysis on product reviews: traditional machine learning (Logistic Regression with TF-IDF) and modern Large Language Models (LLMs) with various prompting strategies.

## Project Structure

```
├── Coding_and_Output.ipynb    # Jupyter notebook for experimentation and development
├── Coding_and_Output.py       # Production Python script for automated analysis
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── data/66/                   # Dataset files
│   ├── train.csv             # Training data
│   ├── valid.csv             # Validation data
│   └── test.csv              # Test data (predictions will be added)
└── model/2501243/            # Saved models
    └── best_lr_pipeline.joblib  # Best trained logistic regression model
```

## File Versions

### Notebook Version (`Coding_and_Output.ipynb`)
- **Purpose**: Experimentation and development environment
- **Features**: 
  - Interactive cell-by-cell execution
  - Development notes and markdown explanations
  - Step-by-step analysis with intermediate results
  - Exploratory data analysis and visualization
  - Manual testing of different approaches
- **Use Case**: Ideal for understanding the methodology, experimenting with parameters, and educational purposes

### Python Script Version (`Coding_and_Output.py`)
- **Purpose**: Production-ready automated analysis
- **Features**:
  - Complete end-to-end pipeline execution with a single command
  - Comprehensive analysis and results extrapolation
  - Automated model comparison and selection
  - Streamlined output generation
- **Use Case**: Run the entire analysis pipeline efficiently for reproducible results

## Quick Start

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Complete Analysis (Recommended)
```bash
python Coding_and_Output.py
```

This single command will:
1. Perform exploratory data analysis
2. Preprocess the text data
3. Train and optimize a Logistic Regression model with grid search
4. Evaluate multiple LLMs with different prompting strategies
5. Compare all models and select the best performing ones
6. Generate predictions on the test set
7. Provide detailed performance analysis and comparisons

### Interactive Development
```bash
jupyter notebook Coding_and_Output.ipynb
```

Use this for step-by-step exploration, experimentation with different parameters, or educational purposes.

## Methodology

### Task 1: Data Preprocessing
- Text cleaning and normalization
- Contraction expansion
- HTML tag and URL removal
- Stopword removal (preserving negations)
- Tokenization

### Task 2: Model Development

#### Logistic Regression Approach
- TF-IDF vectorization with n-grams
- Grid search optimization for hyperparameters
- Cross-validation using predefined splits

#### LLM Approach
- Multiple open-source models from Hugging Face:
  - Qwen/Qwen2.5-0.5B-Instruct
  - alibaba-pai/DistilQwen2.5-0.5B-Instruct
  - HuggingFaceTB/SmolLM2-1.7B-Instruct
- Five different prompting strategies:
  - Chain-of-thought (hidden reasoning)
  - Few-shot prompting
  - Role-based prompting
  - Repeated instruction
  - Definition-guided classification

### Task 3: Model Comparison
- Performance evaluation on validation set
- Detailed analysis of model strengths and weaknesses
- Example-based comparison of prediction patterns

## Results

The analysis compares traditional ML approaches with modern LLMs, providing insights into:
- When keyword-based models (LR) excel vs. context-aware models (LLMs)
- The impact of different prompting strategies on LLM performance
- Trade-offs between model complexity, interpretability, and performance

## Requirements

- Python 3.x
- All dependencies listed in `requirements.txt` (install with `pip install -r requirements.txt`)
- Sufficient computational resources for running transformer models

Note: The project uses Hugging Face Transformers library for LLM inference and requires packages for machine learning (scikit-learn), natural language processing (nltk), and deep learning (torch).

## Output

The script generates:
- Model performance metrics and comparisons
- Best hyperparameter configurations
- Test set predictions for all models
- Detailed analysis of model behavior on representative examples
- Updated `test.csv` with all model predictions
