# Semantic Heterogeneity Analysis Pipeline

This repository contains the code for analyzing semantic heterogeneity in schema matching using Large Language Models (LLMs). The pipeline quantifies how different types of semantic heterogeneity (Terminological, Contextual, Granularity) affect LLM matching behavior through logistic regression analysis.

## Overview

The pipeline performs the following steps:

1. **Data Preparation**: Parses JSON schema files and generates attribute pairs
2. **Feature Engineering**: Computes three semantic heterogeneity indicators:
   - **TH (Terminological Heterogeneity)**: Levenshtein distance between attribute names
   - **CV (Contextual Variability)**: Cosine distance between CodeBERT embeddings of attribute contexts
   - **GR (Granularity)**: Path-based structural distance between attributes
3. **LLM Labeling**: Uses LLMs (Mistral, OpenAI, Anthropic) to label attribute pairs as matches (1) or non-matches (0)
4. **Modeling**: Fits logistic regression models to analyze the relationship between heterogeneity indicators and LLM matching behavior
5. **Results Consolidation**: Generates statistical results, validation tests, and visualizations

## Project Structure

```
.
├── data/
│   ├── raw/                    # Raw JSON schema files for each scenario
│   │   ├── CIRPASS/            # CIRPASS scenario schemas (create this directory)
│   │   │   ├── MVP Textile DPP.json
│   │   │   └── CIRPASS DPP reference structure.json
│   │   ├── Hedge-IoT/          # Hedge-IoT scenario schemas (create this directory)
│   │   │   ├── Pilot 3 Measurement data (FIELD4).json
│   │   │   └── SAREF measurements data model.json
│   │   ├── fpsl/              # FPSL scenario schemas (create this directory)
│   │   │   ├── exemplary.json
│   │   │   └── UniversalOrder.json
│   │   └── example/            # Example schemas for testing
│   │       ├── source.json
│   │       └── target.json
│   ├── processed/              # Processed CSV files (pairs with features)
│   └── embeddings/             # Cached CodeBERT embeddings
├── outputs/                    # Generated outputs
│   ├── vis/                    # Visualizations
│   ├── tables/                 # Statistical tables
│   └── *.csv, *.txt            # Model results and summaries
├── src/
│   ├── data_prep/              # Data preparation modules
│   ├── features/               # Feature engineering modules
│   ├── llm/                    # LLM client and labeling modules
│   ├── modeling/               # Statistical modeling modules
│   ├── utils/                  # Utility modules
│   └── visualization/          # Visualization scripts
└── requirements.txt            # Python dependencies
```

## Requirements

- Python 3.10+
- Required packages are listed in `requirements.txt`

### LLM API Keys

To run the LLM labeling step, you need API keys for the LLM providers:
- Mistral AI: `MISTRAL_API_KEY`
- OpenAI: `OPENAI_API_KEY`
- Anthropic: `ANTHROPIC_API_KEY`

Create a `.env` file in the project root with your API keys:

```bash
MISTRAL_API_KEY=your_mistral_api_key
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key

# Optional: Specify model versions
MISTRAL_MODEL=mistral-medium
OPENAI_MODEL=gpt-5.5
ANTHROPIC_MODEL=claude-4.5-sonnet
```

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd <repository-directory>
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Install the package in development mode:
   ```bash
   pip install -e .
   ```

### Data Setup

Before running the pipeline, you need to set up the data directories:

1. Create the scenario directories under `data/raw/`:
   ```bash
   mkdir -p data/raw/CIRPASS
   mkdir -p data/raw/Hedge-IoT
   mkdir -p data/raw/fpsl
   ```

2. Place the JSON schema files in the appropriate directories:
   - `data/raw/CIRPASS/MVP Textile DPP.json`
   - `data/raw/CIRPASS/CIRPASS DPP reference structure.json`
   - `data/raw/Hedge-IoT/Pilot 3 Measurement data (FIELD4).json`
   - `data/raw/Hedge-IoT/SAREF measurements data model.json`
   - `data/raw/fpsl/exemplary.json`
   - `data/raw/fpsl/UniversalOrder.json`

The example data in `data/raw/example/` is already set up for testing.

## Usage

### Running the Full Pipeline

To run the complete pipeline (all 5 steps):

```bash
python src/main.py
```

### Running Specific Steps

You can run specific steps by using the `--step` argument:

```bash
# Run only data preparation (Step 1)
python src/main.py --step 1

# Run data preparation and feature engineering (Steps 1-2)
python src/main.py --step 1 2

# Run only modeling (Step 4)
python src/main.py --step 4
```

### Running with Example Data

To test the pipeline with example data:

```bash
python src/main.py --example
```

### Disabling Cache

To regenerate all data without using cached files:

```bash
python src/main.py --no-cache
```

### Generating Visualizations

After running the pipeline, generate visualizations:

```bash
python src/visualization/visualize.py
```

## Pipeline Steps in Detail

### Step 1: Data Preparation
- Parses JSON schema files from the configured scenarios
- Extracts attributes (name, path, description) from nested JSON structures
- Generates Cartesian product of source and target attributes (all possible pairs)
- Output: `outputs/step1_raw_pairs_{scenario}.csv`

### Step 2: Feature Engineering
- Computes TH (Terminological Heterogeneity) using Levenshtein distance
- Computes CV (Contextual Variability) using CodeBERT embeddings
- Computes GR (Granularity) using path component mismatches
- Standardizes all features (z-score normalization)
- Output: `outputs/step2_pairs_with_features_{scenario}.csv`

### Step 3: LLM Labeling
- Labels each attribute pair as match (1) or non-match (0) using LLMs
- Supports Mistral, OpenAI, and Anthropic models
- Implements automatic rate limiting to avoid API errors
- Output: `outputs/step3_labeled_pairs_{scenario}.csv`

### Step 4: Modeling
- Fits logistic regression models for each LLM's labels
- Applies case-control under-sampling to address class imbalance
- Uses robust standard errors (HC0 sandwich estimator)
- Computes odds ratios and confidence intervals
- Output: Model results saved to `outputs/`

### Step 5: Results Consolidation
- Generates consolidated results tables
- Performs Box-Tidwell test for linearity assumption
- Computes marginal effects
- Saves all results to CSV and text files

## Scenarios

The pipeline analyzes three scenarios:

1. **CIRPASS**: Textile Digital Product Passport schemas
2. **Hedge-IoT**: IoT measurement data schemas (Hedge-IoT and SAREF)
3. **fpsl**: Financial services schemas

Each scenario consists of a source and target JSON schema file.

## Output Files

### CSV Files
- `outputs/results.csv`: Consolidated regression results
- `outputs/model_evaluation.csv`: Model fit metrics
- `outputs/descriptive_statistics_*.csv`: Descriptive statistics for each indicator
- `outputs/step1_raw_pairs_*.csv`: Raw attribute pairs
- `outputs/step2_pairs_with_features_*.csv`: Pairs with computed features
- `outputs/step3_labeled_pairs_*.csv`: Labeled pairs from LLMs

### Text Files
- `outputs/summary_*.txt`: Detailed model summaries
- `outputs/marginal_effects/marginal_effects_*.txt`: Marginal effects analysis
- `outputs/box_tidwell/box_tidwell_*.txt`: Box-Tidwell test results

### Visualizations (in `outputs/vis/`)
- `correlation_matrix.png`: Correlation heatmap of indicators
- `forest_plot_*.png`: Forest plot of odds ratios by scenario
- `marginal_effects_*.png`: Marginal effects curves
- `mcfadden_r2.png`: Model fit comparison
- `llm_predictions.png`: LLM prediction distribution
- `llm_predictions_by_scenario.png`: Predictions by scenario and model
- `indicator_boxplots.png`: Distribution of indicators by scenario

## Methodology

### Semantic Heterogeneity Indicators

1. **Terminological Heterogeneity (TH)**: Measures the lexical distance between attribute names using Levenshtein distance. Higher values indicate greater terminological difference.

2. **Contextual Variability (CV)**: Measures the semantic distance between attribute contexts using CodeBERT embeddings. Context is derived from the combination of attribute path and description. Higher values indicate greater contextual difference.

3. **Granularity (GR)**: Measures the structural distance between attribute paths. Counts mismatched path components, including differences in nesting depth. Higher values indicate greater structural difference.

### Statistical Analysis

- **Logistic Regression**: Models the probability of a match (P(Y=1)) as a function of the three heterogeneity indicators
- **Odds Ratios**: Interpreted as the multiplicative change in odds of a match per one standard deviation increase in the indicator
- **McFadden's Pseudo R²**: Measures model fit (values > 0.2 indicate good fit)
- **Wald Test**: Tests the significance of individual coefficients
- **Likelihood Ratio Test**: Tests the overall significance of the model
- **Box-Tidwell Test**: Tests the linearity assumption between continuous predictors and the log-odds of the outcome

## Citation

If you use this code in your research, please cite:

```
@article{...}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

For questions or issues, please contact the repository maintainer.
