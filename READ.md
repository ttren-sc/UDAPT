## 1. Overview of UDAPT
UDAPT is a domain-adaptive deep learning framework for bulk RNA-seq deconvolution.
The method combines pseudo-bulk pretraining with adversarial domain adaptation to reduce distributional discrepancies between simulated and real bulk RNA-seq, enabling more accurate estimation of cell-type proportions.

Key features:
- **Pseudo-bulk pretraining**: Pre-train an autoencoder on simulated bulk data from scRNA-seq
- **Adversarial domain adaptation (ADDA)**: Align source (simulated) and target (real bulk) feature distributions
- **Dynamic λ_adv**: Automatically adjusts the adversarial regularization strength balance weight based on MMD distance and training warmup
- **Early stopping**: Supports validation-based early stopping for both pretraining and fine-tuning
- **Transductive & Inductive modes**: Flexible prediction modes for different experimental designs

## 2. Installation & Environment Setup
### 2.1 UDAPT can be installed on Linux, macOS, or Windows.
```
# Clone the repository
git clone https://github.com/ttren-sc/UDAPT.git
cd UDAPT

# Create a conda environment
conda create -n udapt python=3.7
conda activate udapt

# Install PyTorch 1.9.1 with CUDA 11.1
pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 torchaudio==0.9.1 -f https://download.pytorch.org/whl/torch_stable.html

# Install additional packages and dependencies
pip install -r requirements.txt
```
### 2.2 GPU support
UDAPT uses PyTorch, and CUDA acceleration is automatically used if available.

- Check CUDA:
```
python -c "import torch; print(torch.cuda.is_available())
```

## 3. Example Datasets
We provide two fully processed pseudo-bulk RNA-seq datasets simulated with known cell type fractions, allowing users to run UDAPT out-of-the-box:

- A training dataset with the sample size of 5000
  
  - Source of the dataset: Marrow scRNA-seq data by Droplet-seq

  - Format: h5

  - Location: 
  ```
  data/training_data/Marrow_droplet.h5
  ```
  - Read dataset:
  ```
  import pandas as pd
  
  train = pd.HDFStore('./data/training_data/Marrow_droplet.h5')
  train_X = train['X_src']  # rows: pseudo-bulk samples, columns: genes
  train_y = train['y_src']  # rows: pseudo-bulk samples, columns: cell types
  ``` 

- A test dataset with the sample size of 500

  - Source of the dataset: Marrow scRNA-seq data by Smart-seq

  - Format: h5

  - Location: 
  ```
  data/test_data/Marrow_smart.h5
  ```
  - Read dataset:
  ```
  import pandas as pd
  
  test = pd.HDFStore('./data/test_data/Marrow_smart.h5')
  test_X = test['X_tgt']  # rows: pseudo-bulk samples, columns: genes
  test_y = test['y_tgt']  # rows: pseudo-bulk samples, columns: cell types
  ``` 

## 4. Input/Output Format
### 4.1 Model Inputs
#### 4.1.1 scRNA-seq Format (csv / tsv)
Required fields:

- Rows: Cells

- Columns: Genes

- Elements: Gene expression values

Example:

C\G | Gene1 | Gene2 | Gene3 | Gene4
---|---|---|---|---
Cell1 | 2 | 10 | 1 | 14
Cell2 | 5 | 9 | 0 | 16
Cell3 | 4 | 12 | 0 | 7
Cell4 | 0 | 8 | 2 | 10

#### 4.1.2  Cell type Annotation Format (csv / tsv)
Required fields:

- Rows: Cells

- Columns: Genes

- Elements: Gene expression values

Example:

C\CT | CellType
---|---
Cell1 | CT1
Cell2 | CT3 
Cell3 | CT2
Cell4 | CT4

#### 4.1.3 Bulk RNA-seq Format (csv / tsv)
Description:

- Rows: Bulk RNA-seq samples

- Columns: Genes

- Elements: Gene expression values

Example:

S\G | Gene1 | Gene2 | Gene3 | Gene4
---|---|---|---|---
Sample1 | 120 | 560 | 30 | 240
Sample2 | 98 | 610 | 25 | 220
Sample3 | 135 | 590 | 41 | 260

### 4.3 Model Outputs

UDAPT outputs:

- props: Cell-type proportion matrix (predicted fractions for each bulk sample)

- signature: Signature matrix (gene expression profile per cell type)

Output file example of the main result props:

sample | CT1 | CT2 | CT3 | CT4
---|---|---|---|---
Sample1 | 0.21 | 0.54 | 0.12 | 0.13
Sample2 | 0.19 | 0.56 | 0.10 | 0.15

## 5. Quick Start: An end-to-end demo

This demo shows how to run UDAPT using the example pseudo-bulk datasets from Section 3.

```
import pandas as pd
import numpy as np
from udapt import train_model, predict

# --- Load example data ---
train = pd.HDFStore('./data/training_data/Marrow_droplet.h5')
train_X = train['X_src'].values      # source pseudo-bulk (5000 samples)
train_y = train['y_src'].values      # source cell-type proportions

test = pd.HDFStore('./data/test_data/Marrow_smart.h5')
test_X = test['X_tgt'].values        # target pseudo-bulk (500 samples)
test_y = test['y_tgt'].values        # target cell-type proportions (for evaluation)

# --- Process the data ---
train_X, test_X, inter_genes = ProcessInputData(train_X, test_X, sep=None, datatype='counts', variance_threshold=0.9, scaler="mms", genelenfile=None, scaler_axis='sample')

# --- Train the model ---
autoencoder, discriminator = train_model(
    train_X, train_y,
    test_X, test_y,
    n=train_X.shape[1],              # number of genes
    k=train_y.shape[1],              # number of cell types
    shape=128,                       # hidden dimension
    batch_size=128,
    seed=42,
    epoch_pre=150,                   # pretraining epochs
    epoch_fine=100,                  # domain adaptation epochs
    lr_pre=1e-4,                     # pretraining learning rate
    lr_train=5e-6,                   # fine-tuning learning rate
    lambda_grl=0.01,                 # gradient reversal weight
    patience_pre=25,                 # early stopping patience (pretrain)
    patience_fine=20,                # early stopping patience (fine-tune)
    min_epochs=10,                   # minimum epochs before early stop
    val_ratio=0.15,                  # validation split ratio
    force_fixed_pre=False,           # set True to disable early stopping
    force_fixed_fine=False,
    dropout_p=0.3
)

# --- Predict cell-type proportions ---
props, signature = predict(
    train_X, train_y,
    test_X, test_y,
    inter_genes=None,                # pass gene list if available
    n=train_X.shape[1],
    k=train_y.shape[1],
    shape=128,
    batch_size=128,
    seed=42,
    epoch_pre=150,
    epoch_fine=100,
    lr_pre=1e-4,
    lr_train=5e-6,
    lambda_grl=0.01,
    patience=30,
    min_epochs=10,
    val_ratio=0.15,
    force_fixed_pre=False,
    force_fixed_fine=False,
    dropout_p=0.3,
    transductive=True               # True: all test samples used for training+prediction
                                    # False: inductive mode (requires inductive_ratio)
)

print("Predicted proportions:")
print(props.head())
print("Signature matrix:")
print(signature.head())
```

## 6. Detailed Usage Guidance
### 6.1 Simulate pseudo-bulk RNA-seq data using scRNA-seq data
```
from udapt.simulation import generate_simulated_data

trainX, trainy = generate_simulated_data(
    sc_data,                    # scRNA-seq expression matrix (cells × genes)
    outname=None,
    d_prior=None,               # prior distribution over cell types
    n=500,                      # number of genes to select
    samplenum=5000,             # number of pseudo-bulk samples to generate
    random_state=42,
    sparse=True,                # apply sparsity
    sparse_prob=0.5,
    rare=False,                 # include rare cell types
    rare_percentage=0.4
)
```

### 6.2 Data preprocessing
```
from udapt.utils import ProcessInputData

trainX, testX, inter_genes = ProcessInputData(
    trainX, testX,
    sep=None,
    datatype='counts',          # 'counts' or 'tpm'
    variance_threshold=0.98,    # keep top 98% most variable genes
    scaler="mms",              # "mms" (MinMaxScaler) or None
    genelenfile=None
)
```

### 6.3 Training with custom parameters
```
from udapt import train_model

autoencoder, discriminator = train_model(
    train_X, train_y,          # source domain (simulated pseudo-bulk)
    test_X, test_y,            # target domain (real bulk)
    n, k, shape=128, batch_size=128,
    seed=42,
    epoch_pre=150, epoch_fine=100,
    lr_pre=1e-4, lr_train=5e-6,
    lambda_grl=0.01,
    patience_pre=25, patience_fine=20,
    min_epochs=10, val_ratio=0.15,
    force_fixed_pre=False,     # True = run all epochs, ignore early stopping
    force_fixed_fine=False,
    dropout_p=0.3
)
```

### 6.4 Advanced: Dynamic λ_GRL and Early Stopping

UDAPT's train_adda_stable() supports dynamic gradient reversal weight:

```
# λ_current = λ_max × min(1, MMD_t/MMD_0) × min(1, epoch/warmup)
autoencoder, discriminator = train_adda_stable(
    num_epochs=100, lr=5e-6, save_step=10,
    autoencoder=autoencoder, discriminator=discriminator,
    src_data_loader=src_loader, tgt_data_loader=tgt_loader,
    lambda_grl=0.01,              # λ_max
    dynamic_lambda=True,          # enable dynamic λ
    warmup_epochs=20,             # warmup period
    patience=20, min_epochs=10,
    val_loader=val_loader,
    force_fixed_epochs=False
)
```

Early stopping is available for both pretraining (EarlyStopping_pre) and fine-tuning. Set force_fixed_pre=True or force_fixed_fine=True to disable early stopping and run for the full number of epochs.

### 6.5 Prediction modes
```
# Transductive mode (default): all target samples participate in adaptation
props, signature = predict(..., transductive=True)

# Inductive mode: split target into adaptation set and evaluation set
props, signature = predict(..., transductive=False, inductive_ratio=0.7)
# 70% of target used for adaptation, 30% held out for evaluation
```

## 7. Runtime Requirements
UDAPT runs efficiently on the GPU.

The GPU runtime of end-to-end Marrow demo:

Task | GPU Runtime
---|---
Pretraining	| 112.33 s
Domain adaptation	| 27.11 s
Predict 500 bulk samples	| 0.002 s
Total time | 139.442 s

## 8. Licence and Attribution
This project is based on [TAPE-main](https://github.com/poseidonchan/TAPE), specifically using the following components:
- Data simulation module (`simulation.py`)
- Data preprocessing functions (`utils.py`)
- Core neural network architecture (`model.py`)

### 8.1 Original License
The original project is licensed under the [GNU General Public License v3.0](https://github.com/poseidonchan/TAPE/blob/main/LICENSE).

### 8.2 Derivative Works License
This derivative work is also licensed under the GNU General Public License v3.0. For details, see the [LICENSE](https://github.com/ttren-sc/UDAPT/blob/master/LICENSE) file.

### 8.3 Main change Notes
We have made the following major improvements to the original code:
1. Expanded the architecture to support further domain adaptation 
2. Optimized the model training process
3. Add two performance evaluation metrics: Root Mean Square Error (RMSE) and Pearson Correlation Coefficient (Pearson)

## 9. Contact

For inquiries or issues:

📧 ttren@stu.hit.edu.cn