# CTT Analog Recorder

Phase-domain audio recording via Riemann zeros. True analog recording on your laptop.

## Installation
pip install ctt-analog-recorder

## Quick Start
from ctt_analog_recorder import CTTRecorder
recorder = CTTRecorder()
recorder.record(10)

## Install from source / release tarball

Download the source tarball attached to a release on the
[Releases page](../../releases), unpack it, and install with
`pip install .` from the unpacked directory (Python 3.10+; dependencies
numpy, scipy, sounddevice and soundfile are declared in `pyproject.toml`),
or clone this repository and run `pip install .` in the checkout.
