# Thesis Experiment Code

## Overview
This repository contains the experiment recording and processing code for my thesis
'Gaze behaviour in closed loop myoelectric prosthesis control'

## Scripts

| Script | Description |
|---|---|
| `Experiment_Control.py` | Main experiment controller. Manages trials and records data |
| `RecordingCode.py` | Records scene video and gaze data from Tobii eye tracker |
| `Dynamixel_test_NF.py` | EMG control of prosthesis |
| `graphics.py` | GUI calibration widget used by `Dynamixel_test_NF.py` |
| `ProcessingCode.py` | Processes raw video and gaze data — detects AprilTags and computes gaze metrics |
| `ProcessingCode_p2.py` | Aggregates metrics across blocks into a single CSV per subject|
| `MergeData.py` | Merges per subject csv into population csv |
| `ProcessingCode_p4.py` | Statistical analysis and plot generation (extensive) |

## Recording Order
1. `Dynamixel_test_NF.py` - calibrate EMG
2. `Experiment_Control.py` - run block
3. `RecordingCode.py` - start eye tracker recording
4. `Dynamixel_test_NF.py` - run EMG arm control

## Processing Order
1. `ProcessingCode.py` - process recorded video and gaze data
2. `ProcessingCode_p2.py` - aggregate trial data per subject
3. `MergeData.py` - Merge for population
4. `ProcessingCode_p4.py` - run analysis and generate plots

## Hardware
- Tobii eye tracker (default IP: `192.168.71.50`)
- Bypass Prosthesis
- Delsys Trigno EMG system

## Configuration
Experiment parameters are set in `config.ini`