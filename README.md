# Identifying and extracting bark key features of 42 tree species using convolutional neural networks and class activation mapping

Code accompanying Kim *et al.*, *Scientific Reports* 12, 4772 (2022).
[doi:10.1038/s41598-022-08571-9](https://doi.org/10.1038/s41598-022-08571-9)

![Figure3](images/Figure%203.png)
Fig. 3. Representative CAM outputs from two CNN models. Also refer to the extended figures hosted on [Figshare](https://doi.org/10.6084/m9.figshare.14727834).

## Data availability
- Bark images of 53 tree species collected in this study: [Zenodo](https://doi.org/10.5281/zenodo.4749062)
- BarkNet 1.0 dataset: [ulaval-damas/tree-bark-classification](https://github.com/ulaval-damas/tree-bark-classification)
- Extended CAM figures: [Figshare](https://doi.org/10.6084/m9.figshare.14727834)

## What is in this repository

| Path | Contents |
| --- | --- |
| `codes/4 CAM aggregation/CAM Aggregation.ipynb` | CAM aggregation (paper Fig. 7): pads a whole bark image, slides a window with a stride of half the window size, computes a Grad-CAM++ map for each window and sums the maps into one heat map. `sample.jpg` is an example output. |
| `codes/5 Untrained species analysis/1 Crop and pre-process additional images.ipynb` | Crops images of the 20 untrained species into square tiles. |
| `codes/5 Untrained species analysis/2 Calculate confusion matrix and save to npy.ipynb` | Predicts the tiles with a trained 42-species model and saves the prediction counts as a `.npy` confusion matrix. |
| `codes/5 Untrained species analysis/3 Load npy, calc acc, plotting.ipynb` | Computes genus- and family-level accuracy and plots the confusion matrices (paper Fig. 5). |

**Not included:** the code for sections 1–3 (data pre-processing and augmentation, model training) and the trained model weights are not in this repository.

## Environment
The notebooks were run with Python 3.8.5 and TensorFlow 2.x on Windows; exact package versions were not recorded.
The CAM notebook computes gradients with `tf.keras.backend.gradients` after `tf.compat.v1.disable_eager_execution()`. That API is not available in Keras 3, so it needs TensorFlow < 2.16 (Keras 2).
Other packages used: numpy, scipy, opencv-python, Pillow, imageio, matplotlib, plotly (+ kaleido or orca for `write_image`).

## Known issues
The notebooks are kept as they were run for the paper. Check the following before reusing them (`5/1` = `codes/5 Untrained species analysis/1 ...`, and so on):

- They were run interactively, and some cells rely on state from cells that were later removed. For example, the accuracy cells in `5/3` use `CM` before it is defined. Running them top to bottom will not reproduce the saved outputs without edits.
- In `5/3`, `VGG16_cm` is loaded from an `EfficientNetB0_...npy` file and `EfficientNet_cm` from a `VGG-16_...npy` file, and the "VGG-16" plotting cell loads an EfficientNet-B0 file. Confirm which model produced each file before reusing these cells.
- `5/2` always saves to `VGG-16_65epochs_CM_20spc_additional_analysis.npy`, whichever model is loaded.
- Paths are Windows-style (`'\\'`) and some are placeholders (`path/to/model.h5`). In `5/2`, `glob.glob(data_path)` needs a wildcard (e.g. `data_path + '\\*'`) to list the species folders.
- In `5/1`, the `MASKED_THRESHOLD` check only prints a message (`continue` is commented out), so tiles above the threshold are still saved. The loop also skips the first folder (`folders[0]`).

## License
MIT, see [LICENSE](LICENSE).

The Grad-CAM++ lines in `CAM Aggregation.ipynb` (the `first`/`second`/`third` derivative terms and `global_sum` through `deep_linearization_weights`) are adapted from [adityac94/Grad_CAM_plus_plus](https://github.com/adityac94/Grad_CAM_plus_plus), which has no license. Those lines are not covered by the MIT license. Grad-CAM++: Chattopadhay *et al.*, WACV 2018, [doi:10.1109/WACV.2018.00097](https://doi.org/10.1109/WACV.2018.00097).

## Citation
```bibtex
@article{kim2022bark,
  title   = {Identifying and extracting bark key features of 42 tree species using convolutional neural networks and class activation mapping},
  author  = {Kim, Tae Kyung and Hong, Jeonghyun and Ryu, Daun and Kim, Sukyung and Byeon, Si Yeon and Huh, Woojin and Kim, Kunhyo and Baek, Gyu Heon and Kim, Hyun Seok},
  journal = {Scientific Reports},
  volume  = {12},
  pages   = {4772},
  year    = {2022},
  doi     = {10.1038/s41598-022-08571-9}
}
```
