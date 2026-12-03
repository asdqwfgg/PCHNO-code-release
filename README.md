# PCHNO

PCHNO estimates transmissivity from periodic pumping observations. It calibrates
frequencies by bounded variable projection, fits head harmonics by generalized
least squares, and propagates uncertainty into a fixed residual covariance.
Three independently qualified frequency-conditioned neural operators support
joint KL-MAP inversion and finite-volume replay. The numerical MAP comparison
uses the same covariance, prior and optimizer.

## Install and run the synthetic example

Use Python 3.11. Choose the official CPU build of PyTorch 2.7.1 for the
synthetic example, then install the package in a virtual environment.

    python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install .
    pchno-smoke --output runs/synthetic

The example generates numerical labels on a small grid, trains three channels,
evaluates a separate DEV split, runs MAP, and checks the physical replay. Its
inputs and outputs carry an implementation-only marker. Its synthetic training
fits every grid cell, including the source cell. To run the tests from
the checkout, use python -m unittest discover -s tests -v.

## External formal inputs

Use pchno-train --help and pchno-invert --help for the training, separate DEV
qualification, and inversion interfaces. Both commands take an explicit
--config and --config-sha256 for a trusted external version-2 configuration.
The packaged public JSON Schema and synthetic example are in pchno/configs.
Supply the trusted configuration digest independently of the run artifacts.

Training and qualification use external TRAIN, VAL and DEV label directories,
a split declaration, and a frequency domain declaration. Label directories carry
dataset.json and per-field NPZ files with log-transmissivity, angular frequencies,
complex full-field and well responses, and acquisition geometry. The DEV
receipt binds dataset headers, per-field label hashes, node errors and checkpoint
hashes. A formal model is published locally only after all channels qualify.

Inversion takes the admitted model and bound DEV receipt, measured observations,
the frozen authority document, and both the child and parent KL artifacts with
their metadata. The external configuration pins the two KL hashes and identities.
Observation records declare their protocol version, condition provenance,
timestamps, masks and measurement covariance. The loader checks observable
consistency without using hidden execution truth. The fixed-covariance method
has no confirmed forcing-adequacy rejection threshold in the current protocol.

Formal data, pretrained checkpoints, frozen basis arrays and private
experiment configurations are external inputs.

## Version and citation

Cite the PCHNO software repository and tag v1.0.0 when referring to this
implementation. A separate software license has not been granted.
