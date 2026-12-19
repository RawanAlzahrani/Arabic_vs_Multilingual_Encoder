# Arabic vs. Multilingual Encoder

## Project Overview

This project investigates Arabic sentiment classification using four
sentiment categories and compares a traditional machine-learning
baseline with two transformer-based language models.

The evaluated models are:

- **TF-IDF + LinearSVC** — a classical machine-learning baseline.
- **AraBERT** — `aubmindlab/bert-base-arabertv02`.
- **XLM-RoBERTa** — `FacebookAI/xlm-roberta-base`.

The workflow includes model training, validation-based checkpoint
selection, test-set evaluation, and supporting experiments.

## Dataset and Labels

The project uses the provided Arabic tweet dataset and its predefined
training, validation, and test splits.

| Source Label | Class Name | Class ID |
|--------------|------------|---------:|
| `POS`        | Positive   |        0 |
| `NEG`        | Negative   |        1 |
| `NEUTRAL`    | Neutral    |        2 |
| `OBJ`        | Objective  |        3 |

Some earlier outputs may refer to class ID `2` as `Mixed`. In the final
project, this class is consistently referred to as **Neutral**. It is
the same class, not an additional category.

## Project Structure

``` text
Arabic_vs_Multilingual_Encoder_Colab/
├── colab_start.ipynb
├── main.py
├── requirements.txt
├── requirements-colab.txt
├── README.md
└── data/
    ├── Tweets.txt
    ├── 4class-balanced-train.txt
    ├── 4class-balanced-validation.txt
    └── 4class-balanced-test.txt
```

## Running the Project in Google Colab

The project can be run in Google Colab without installing Python or an
IDE on the local computer.

1.  Upload the project ZIP archive to Google Drive.
2.  Extract the archive in Google Drive.
3.  Open the extracted `Arabic_vs_Multilingual_Encoder_Colab` folder.
4.  Open `colab_start.ipynb` with Google Colab.
5.  In Colab, select **Runtime → Change runtime type** and choose a GPU
    runtime (such as T4), if available.
6.  Run the notebook cells in order and authorize Google Drive access
    when prompted.
7.  The notebook installs the required dependencies, checks the
    available device, and launches `main.py`.

The notebook uses `requirements-colab.txt` to avoid replacing the
PyTorch installation provided by the Colab runtime. The project
directory is located on Google Drive, so generated outputs and model
checkpoints are saved there.

**Hardware note:** GPU availability depends on the Colab account and
current resource availability. If a GPU is unavailable, the script can
run on CPU; however, transformer fine-tuning may take considerably
longer.

## Running Locally with VS Code

### Requirements

- Python 3.10 or 3.11 is recommended.
- An internet connection is required to download pretrained transformer
  models.
- An NVIDIA GPU with a compatible CUDA-enabled PyTorch installation is
  recommended for faster transformer training.

### Installation and Execution (Windows PowerShell)

``` powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

The script automatically uses CUDA when a compatible GPU is available;
otherwise, it falls back to CPU.

## Experiments and Evaluation

The project script performs the following steps:

1.  Validates the dataset and the predefined training, validation, and
    test splits.
2.  Trains a TF-IDF + LinearSVC model using unigram and bigram features.
3.  Compares unigram-only features with unigram-and-bigram features.
4.  Evaluates SVM validation stability across five random seeds.
5.  Fine-tunes AraBERT and XLM-RoBERTa for three epochs.
6.  Selects the best transformer checkpoint based on validation
    Macro-F1.
7.  Evaluates the selected models on the test set using Accuracy, Macro
    Precision, Macro Recall, and Macro-F1.
8.  Generates confusion matrices, model-comparison visualizations, test
    predictions, and an AraBERT error-sample file for manual review.

## Computational Cost and Efficiency

In addition to classification performance, computational cost and efficiency were evaluated to compare the resource requirements and inference speed of the transformer-based models.

AraBERT and XLM-RoBERTa were benchmarked using the same test set of 636 samples on a Google Colab NVIDIA T4 GPU. Both models were evaluated with a batch size of 16 and a maximum sequence length of 128 tokens.

### Performance Benchmark Results

| Metric | AraBERT | XLM-RoBERTa |
|---|---:|---:|
| Model Size (MB) | 517.46 | 1,077.00 |
| Model Loading Time (s) | 21.10 | 31.29 |
| Mean Inference Time (s) | 1.3848 | 1.9256 |
| Inference Time per Sample (ms) | 2.18 | 3.03 |
| Inference Time Std (s) | 0.0387 | 0.0107 |
| Peak Process RAM (MB) | 1,521.57 | 2,638.93 |
| Peak GPU Allocated Memory (MB) | 554.20 | 1,114.38 |
| Peak GPU Reserved Memory (MB) | 610.00 | 1,190.00 |

### Results Discussion

The benchmark results indicate that AraBERT is more computationally efficient than XLM-RoBERTa under the tested experimental conditions.

AraBERT achieved a lower mean inference time of 1.38 seconds compared with 1.93 seconds for XLM-RoBERTa. It also demonstrated a smaller model size and lower memory consumption.

These findings suggest that AraBERT provides a more lightweight and faster inference solution for the Arabic sentiment classification task.

### Benchmarking Environment and Limitations

- Platform: Google Colab.
- GPU: NVIDIA T4.
- Test samples: 636.
- Batch size: 16.
- Maximum sequence length: 128 tokens.
- Warm-up: One run.
- Timing measurements: Three runs.

The reported inference-time standard deviation represents variation across three timing runs, not variation across multiple training seeds.

SVM was excluded from the detailed computational benchmark because a saved artifact containing both the fitted TF-IDF vectorizer and LinearSVC classifier was not available. However, its previously obtained classification results remain included in the main model comparison.

### Reproducing the Benchmark

The computational performance analysis notebook is available at:

`performance_analysis/run_performance_analysis.ipynb`

The notebook includes code for measuring model size, loading time, inference time, process RAM usage, and GPU memory consumption for AraBERT and XLM-RoBERTa.

To reproduce the benchmark:

1. Open the notebook using Google Colab.
2. Mount Google Drive.
3. Set the project and saved model paths.
4. Select a GPU runtime.
5. Run the notebook cells to generate the performance measurements.

## Output Files

The script generates the following directories during execution:

- `outputs/` — evaluation metrics, comparison tables, plots, confusion
  matrices, test predictions, and error-analysis samples.
- `saved_models/` — trained model checkpoints.

Generated outputs and trained checkpoints are not included in the ZIP
archive to keep the package compact. They are created when the project
is run.

## Reproducibility and Notes

- Use the supplied dataset and split files to preserve the predefined
  experimental setup.
- Run the project from its root directory so that relative data and
  output paths resolve correctly.
- The first transformer run requires an internet connection to download
  pretrained model files.
- Training time depends on the selected hardware and runtime
  availability.

## Execution Status

The project was successfully executed, and experimental results were obtained for the SVM, AraBERT, and XLM-R models. The dataset formatting, train/validation/test splits, and Python code structure were checked.

The previously trained models and their evaluation results were saved. Additional performance analysis is provided separately and can be executed using the saved model checkpoints.

**Note:** The performance analysis module is separate from the original training pipeline and does not require retraining the models for inference-related measurements.
