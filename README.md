# Project Draft3: Advanced Multilingual Query–Category Relevance

This repository contains an advanced solution for the Multilingual Query-Category Relevance task. It integrates state-of-the-art techniques from recent research to achieve a high F1 score.

## 🚀 Solution Approach

This solution is built on three core concepts for maximum performance:

1.  **Large Language Model:** Uses `xlm-roberta-large` as the base model for its powerful cross-lingual understanding.
2.  **LoRA (Low-Rank Adaptation):** Instead of full fine-tuning, this project uses LoRA, a Parameter-Efficient Fine-Tuning (PEFT) method. We freeze the base model and only train small, low-rank matrices, which improves generalization and efficiency.
3.  **Keyword-Enhanced Input:** Before feeding data to the model, we use the `yake` library to extract the most important keyword from the query. The input is then structured as `keyword [SEP] full_query [SEP] category_path`, forcing the model to focus on the most critical information first.

## 🛠️ Setup and Installation

1.  **Create Project Structure (in Colab):**
    Run the provided `%%writefile` cells to create all project files.

2.  **Set up the Environment:**
    ```bash
    # Mount Google Drive
    from google.colab import drive
    drive.mount('/content/drive')

    # Install dependencies
    !pip install -r /content/drive/MyDrive/draft3/requirements.txt
    ```
    *(You may need to restart the runtime after installation and re-mount the drive).*

3.  **Upload Data:**
    Place the full `train.csv` and `dev.csv` files into the `data/` directory in your Google Drive.

## 🏃‍♀️ How to Run

### 1. Configure Your Run
- Open `src/config.py` to adjust hyperparameters like `MODEL_NAME`, `LEARNING_RATE`, or `EPOCHS`.

### 2. Train the Model
This will train the LoRA adapter and save it to the `saved_adapters/` directory.

```bash
!python /content/drive/MyDrive/draft3/src/train.py
