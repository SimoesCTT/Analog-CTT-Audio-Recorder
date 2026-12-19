# CTT Analog Recorder


<!-- payhip-funnel -->
> **▶ Get CTT Audio Recorder ready to use:** [Buy on Payhip — instant download](https://payhip.com/b/RvwW0?utm_source=github&utm_medium=readme&utm_campaign=Analog-CTT-Audio-Recorder) · Support: amexsimoes@gmail.com
> Prefer building from source? This repo has you covered — see the install/build docs below.
<!-- /payhip-funnel -->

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
