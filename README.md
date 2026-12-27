# Avenue Video Anomaly Detection

A 3D convolutional autoencoder (140,995 parameters) trained on normal clips from CUHK Avenue.
Frames with higher reconstruction error are treated as more unusual.

## Run

    pip install -r requirements.txt
    python evaluate.py --data "PATH/TO/Avenue Dataset" --checkpoint "PATH/TO/avenue_3d_autoencoder.pth"

This evaluates an existing checkpoint (not included here). It does not train.

## Earlier audited results (frame level, stride 4)

| Method | ROC-AUC | AP |
| --- | --- | --- |
| Autoencoder | 0.866 | 0.676 |
| Training mean frame | 0.825 | 0.674 |
| Frame difference | 0.815 | 0.619 |

## Limitations

- Stride 4 was chosen after comparing methods on the test set.
- The threshold is calibrated on videos the model trained on, so it may be too low.
- Weak on test videos 20, 16 and 10.
- Research project only; not ready for real surveillance use.
