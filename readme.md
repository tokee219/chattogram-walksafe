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
- Check an uploaded photo with a YOLO model
- Say "No footpath detected" if the photo is not a footpath (flower, laptop, room, and so on)
- Show the result as Clear, Partially Blocked, or Heavily Blocked
- Mark obstacles on the photo with red boxes (vehicles, garbage, stalls, and more)
- People are never counted as a blockage
- Save the place and location of each report
- Show saved reports in a table and on a map

## Technologies
- Python
- Ultralytics YOLO (YOLOv8n classification, YOLO-World for obstacle boxes)
- Streamlit
- Pandas
- Pillow
- scikit-learn and Matplotlib (evaluation)

## System Workflow
![Flowchart](docs/flowchart.png)

1. The user uploads a photo.
2. The classifier decides: Encroached, Unencroached, or NotFootpath.
3. If it is NotFootpath, the app says "No footpath detected".
4. Otherwise the app shows the level (Clear, Partially Blocked, Heavily Blocked) from the chance of obstruction.
5. For blocked footpaths, the obstacle finder draws red boxes. People are removed from the boxes.
6. The user can save the report with a place name and location.

## Live App
https://YOUR-APP-NAME.streamlit.app

## Dataset
- Encroached: 779 photos
- Unencroached: 519 photos
- NotFootpath: XX photos (flowers, indoor objects, roads, buildings)
- Split: 70% train, 15% validation, 15% test (copies of the same photo stay together)

## Results
Model: YOLOv8n classification, 3 classes, 10 epochs, image size 224.
Test images: XX (never used in training)

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Encroached | XX | XX | XX |
| NotFootpath | XX | XX | XX |
| Unencroached | XX | XX | XX |

Test accuracy: XX%

"No footpath detected" check on the test set:
- NotFootpath photos rejected: XX of XX
- Real footpath photos wrongly rejected: XX of XX

(Fill every XX from the output of the evaluation cell. Delete this line when done.)

## Limitations
- The three levels are estimated from the model's confidence. They are not a measured blocked area.
- The red boxes come from an open-vocabulary detector. It can miss unusual shops or objects, and it can box a vehicle on the road next to the footpath.
- The model learns from our photos only. New places, lighting, or rain can lower the accuracy.
- Some photos look alike (taken one after another), so the test score may be a little higher than real life.
- Saved reports are cleared when the online app restarts.

## How to Run
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Repository Structure
- `app/` Streamlit app and obstacle helper
- `src/` dataset split, training, evaluation, and model-making scripts
- `notebooks/` Colab notebooks
- `models/` trained models (`best.pt`, `obstacles.pt`)
- `docs/` proposal and flowchart

## Team
| Name | ID |
|------|----|
| Arfanul Hoque Chowdhury | 233015512 |
| Saifa Anan | 233017012 |

## Proposal
See [Project Proposal](docs/Project_Proposal.pdf)
