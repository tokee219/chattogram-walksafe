# Chattogram WalkSafe
AI-Based Footpath Accessibility & Obstruction Detection System

Course: CSE 466 - Python-Based Project
Instructor: Sourav Adhikary

## Project Overview
Many footpaths in Chattogram are blocked by parked vehicles, shop goods,
garbage, construction materials, and temporary stalls. This forces people
to walk on busy roads. Chattogram WalkSafe uses Computer Vision to find
blocked footpaths and show how blocked they are. The goal is to help
authorities decide which locations need attention first.

## Features
- Check an uploaded footpath photo with a YOLO model
- Show the result as Clear, Partially Blocked, or Heavily Blocked
- Save the place and location of each report
- Show saved reports in a table and on a map

## Technologies
- Python
- Ultralytics YOLO
- Streamlit
- Pandas
- Pillow
- scikit-learn and Matplotlib (evaluation)

## System Workflow
![Flowchart](docs/Flowchart.png)

## Live App
https://chattogram-walksafe.streamlit.app/
## Results
Model: YOLOv8n classification (Encroached vs Unencroached)
Dataset: about 1300 photos (Encroached 779, Unencroached 519)
Split: 70% train, 15% validation, 15% test (copies of the same photo stay together)
Test images: 193

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Encroached | 0.94 | 0.93 | 0.94 |
| Unencroached | 0.90 | 0.91 | 0.90 |

Test accuracy: 92%

## Limitations
- The model says only "encroached or not". The three levels (Clear, Partially, Heavily Blocked) are estimated from the model's confidence.
- Some photos look alike (taken one after another). This can make the test score a little higher than real life.
- New places, lighting, or rain can lower the accuracy.
- Saved reports are cleared when the online app restarts.


## Repository Structure
- `app/` Streamlit app
- `src/` dataset split, training, and evaluation scripts
- `notebooks/` Colab notebooks
- `models/` trained model (`best.pt`)
- `docs/` proposal and flowchart

## Team
| Name | ID |
|------|----|
| Arfanul Hoque Chowdhury | 233015512 |
| Saifa Anan | 233017012 |

## Proposal
See [Project Proposal](docs/Project_Proposal.pdf)
