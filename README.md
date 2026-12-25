# Embedded Isolated-Word Speech Recognition

A team engineering project implementing recognition of eight spoken numbers (ONE–EIGHT) on an ATmega32A microcontroller. It combines lightweight digital signal processing, embedded C firmware and an offline Python template-generation pipeline.

## System overview

1. A button press or the UART command `start` triggers recording.
2. The ADC captures 8,000 samples at approximately 8 kHz; external SRAM stores the samples.
3. Firmware extracts mean absolute-deviation (energy) and zero-crossing-rate features, with an adaptive DC centre and noise gate.
4. A weighted squared Euclidean distance compares the two features against eight stored word templates.
5. The predicted word is reported over LCD and UART, and a shift register drives the corresponding output.

## Repository layout

- `firmware/`: AVR C source, LCD/UART/SRAM drivers and the supplied flash-resident word templates.
- `training/train_pipeline.py`: offline audio loading, preprocessing, feature extraction and template generation.

## Running the training pipeline

Use Python 3.10+ and install the dependencies:

```sh
python -m pip install -r requirements.txt
mkdir -p generated
python training/train_pipeline.py --dataset dataset --output generated/templates.h
```

The expected dataset is organized into per-word folders (ONE through EIGHT, uppercase). For a synthetic smoke test, use:

```sh
python training/train_pipeline.py --synth --dataset synthetic_dataset --output generated/templates.h
```

Synthetic template self-classification is not a measurement of recognition accuracy on unseen speakers or recordings. Firmware is intended for the ATmega32A with the 11.0592 MHz clock configured in `firmware/config.h`; use AVR-GCC or the original AVR development environment and the team's hardware wiring.

## Reproducibility note

The supplied training code uses fixed DC bias (125), ungated absolute deviation and adjacent-sample zero crossings. The supplied firmware instead computes the mean DC centre, applies a 35-unit noise gate and multiplies the ZCR difference by 100 before calculating distance. These versions are archived as supplied. Before regenerating firmware templates or claiming measured accuracy, align the offline feature extraction and classifier with the target firmware, then evaluate on independent audio recordings.

## Team and privacy

This is a collaborative student project. Source files are preserved from the shared project folder; individual task attribution is not yet confirmed. Private recordings, demonstration videos and student contact details are not included. Obtain teammates' approval before making the repository public or assigning a license.
