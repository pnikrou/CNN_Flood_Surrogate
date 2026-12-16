# CNN flood-inundation surrogate

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25255238.svg)](https://doi.org/10.5281/zenodo.25255238)

Training code and trained model for the convolutional neural network (CNN)
described in:

> Nikrou, P., Cohen, S. and Seyvani, S. A CNN Surrogate for Rapid Flood Inundation
> Mapping: Transferability, Flood Dynamics, and Computational Efficiency
> (manuscript submitted).

The CNN is a U-Net with feature-wise linear modulation (FiLM). It predicts
hourly flood extent along a river reach from terrain, land cover, distance to
the river and the upstream discharge hydrograph. It was trained on hourly
LISFLOOD-FP simulations for 20 river reaches in the United States.

## Data

All data for this work are on Zenodo:
**https://doi.org/10.5281/zenodo.25255238**

The Zenodo record holds:

* 20 training reaches: model inputs, 10 synthetic hydrographs per reach and the
  hourly LISFLOOD-FP depth maps for each hydrograph
* 10 test reaches: model inputs and the hourly LISFLOOD-FP depth maps
* `case_list.csv`: river, location, grid size and forcing of every reach
* a README that describes every file and format

The data are not stored in this repository because of their size (about
23 GB).

## Repository contents

| File | Description |
|---|---|
| `cnn_model.py` | Data loading, input preparation, network definition and training loop |
| `target_utils.py` | Reads the depth maps and builds the wet/dry training target (depth > 0.1 m) |
| `custom_layers.py` | The three custom Keras layers needed to load the saved model |
| `train.py` | Starts or resumes training |
| `requirements.txt` | Package versions used |
| `model/best_falling_model.h5` | The final trained model used in the manuscript |
| `model/global_stats.json` | Means and standard deviations used to standardise the inputs |
| `model/training_history.csv` | Training and validation metrics for every training chunk |

## Using the trained model

```python
import tensorflow as tf
from custom_layers import CUSTOM_OBJECTS

model = tf.keras.models.load_model("model/best_falling_model.h5", compile=False,
                                   custom_objects=CUSTOM_OBJECTS)
```

The model has three inputs:

* `spatial_input`: a 9 x 128 x 128 patch of terrain, land cover and distance layers
* `hydrograph_input`: a 48-hour window of upstream discharge
* `scalar_input`: 10 event-history features

The input preparation is in `cnn_model.py` (class `CaseData`). The terrain
input is Height Above Nearest Drainage (HAND), stored as `dem.tif` in each
reach folder. Inputs are standardised with the values in
`model/global_stats.json`. A cell is wet when the predicted probability is
0.25 or higher.

## Training

1. Download `training_case01.zip` to `training_case20.zip` from Zenodo and
   unzip them into one folder, for example `data/training/`, so that it holds
   `case01/` to `case20/`.
2. Install the packages (Python 3.10):

   ```
   pip install -r requirements.txt
   ```

3. Run:

   ```
   TRAIN_ROOT=data/training CNN_OUTPUT_DIR=runs python train.py
   ```

Training makes five full passes over the training patches. The state is saved
after every chunk, so a stopped run continues from where it stopped. The run
writes `best_model.h5` (best validation F1 over the whole hydrograph),
`best_falling_model.h5` (best validation F1 on the falling limb), the training
history and the patch lists to `CNN_OUTPUT_DIR`. The model in the manuscript
was trained on four NVIDIA A100 GPUs.

The validation reaches are case01, case09 and case11. They are set in
`VAL_CASE_LIST` in `cnn_model.py`.

## How to cite

If you use this code, the trained model or the data, please cite the Zenodo
record:

> Nikrou, P., Cohen, S. and Seyvani, S. (2026). Training and test data and
> trained model for: A CNN Surrogate for Rapid Flood Inundation Mapping:
> Transferability, Flood Dynamics, and Computational Efficiency. Zenodo.
> https://doi.org/10.5281/zenodo.25255238

Please also cite the paper once it is published. The "Cite this repository"
button on this page gives the same reference.

## License

The code is released under the MIT License (see `LICENSE`). The data on
Zenodo are released under CC BY 4.0.
